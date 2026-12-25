use super::{
    encoding::Code,
    operand::{Selector, Slot},
    system::Bank,
};
use crate::{
    model::{Form, Span},
    output::Arms,
    requirements::{Config, Field, Requirement as R, Term},
    system::Registers,
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};
#[derive(Default)]
struct Rules(Vec<R>);
impl Rules {
    fn id(&mut self, r: R) -> usize {
        let r = r.assume(|a| matches!(a,Term::Feature(n,true)if n=="AA64"));
        self.0.iter().position(|x| x == &r).unwrap_or_else(|| {
            self.0.push(r);
            self.0.len() - 1
        })
    }
    fn emit(self, regs: &Registers) -> String {
        let (mut groups, mut offsets) = (vec![0], vec![0]);
        let mut config = Config::default();
        let mut tests = vec![];
        let (mut features, mut register_count) = (0, 3);
        for r in self.0 {
            let mut keys = BTreeSet::new();
            let mut reads = BTreeSet::new();
            for group in r.0 {
                let mut raw = BTreeMap::new();
                let mut resource = false;
                let mut terms = group.into_iter().collect::<Vec<_>>();
                terms.sort_by_key(|t| !matches!(t, Term::Feature(_, false)));
                for t in terms {
                    match t {
                        Term::Feature(n, value) => {
                            tests.push(format!("Test::Feature(Feature::{n},{value})"));
                            keys.insert(n);
                        }
                        Term::Resource => resource = true,
                        Term::Test(t) => {
                            reads.insert(t.reg.clone());
                            raw.entry(t.reg.clone()).or_insert_with(Vec::new).push(t);
                        }
                    }
                }
                if resource {
                    tests.push("Test::Resource".into())
                } else {
                    for v in raw.into_values() {
                        tests.push(format!("Test::Config({})", config.id(v)))
                    }
                }
                offsets.push(tests.len())
            }
            groups.push(offsets.len() - 1);
            features = features.max(keys.len());
            register_count = register_count.max(reads.len())
        }
        let vis = "pub(in crate::aarch64)";
        format!(
            "{vis}const INPUTS:usize={features};{vis}const REGISTERS:usize={register_count};{vis}static TESTS:&[Test]=&[{}];{vis}static GROUPS:&[u16]=&{groups:?};{vis}static OFFSETS:&[u16]=&{offsets:?};{}",
            tests.join(","),
            config.emit(regs, vis)
        )
    }
}
fn base(f: &Form, x: &Value, extra: &mut Vec<(Span, R)>) -> R {
    let l = &x["left"];
    let r = &x["right"];
    match x["op"].as_str() {
        Some("&&") => base(f, l, extra).and(base(f, r, extra)),
        Some("||") if l["op"] == "==" => {
            let k = l["left"]["value"].as_str().unwrap();
            let mask = f.mask(k);
            assert_eq!(mask.count_ones(), 1);
            let skip = crate::json::digits(&l["right"]);
            extra.push((
                (mask, if skip == "0" { mask } else { 0 }),
                base(f, r, &mut vec![]),
            ));
            R::yes()
        }
        Some("||") => base(f, l, extra).or(base(f, r, extra)),
        _ if x["name"] == "IsFeatureImplemented" => {
            R::feature(x["arguments"][0]["value"].as_str().unwrap())
        }
        _ => R::yes(),
    }
}
pub fn requirements(r: &Code) -> (R, Vec<(Span, R)>) {
    let f = r.form;
    let mut extra = vec![];
    let mut b = base(f, f.condition, &mut extra);
    if f.group.starts_with("float") && f.mnemonic != "FJCVTZS"
        || b.0
            .iter()
            .any(|g| g.contains(&Term::Feature("LSFE".into(), true)))
    {
        b = b.and(R::feature("FP"))
    } else if f.group.starts_with("asim")
        || f.group.starts_with("asis")
        || f.group.starts_with("crypto")
        || f.mnemonic == "FJCVTZS"
    {
        b = b.and(R::feature("ADVSIMD"))
    }
    if matches!(f.group, "asimdelem" | "asimdsame2") && matches!(f.mnemonic, "FCADD" | "FCMLA") {
        extra.push(((f.mask("size"), 1 << f.pos("size")), R::feature("FP16")))
    }
    if matches!(f.group, "asimdshf" | "asisdshf") && f.bindings.contains_key("fbits") {
        let p = f.pos("immh");
        extra.push(((14 << p, 2 << p), R::feature("FP16")))
    }
    if f.group == "asimddiff" && f.mnemonic == "PMULL" {
        let mask = f.mask("size");
        extra.push(((mask, mask), R::feature("PMULL")))
    }
    if let Some(Slot::Selector(Selector::Prefetch(names), _)) = r.slots.first() {
        for ty in 0..3 {
            extra.push(((30, 6 + ty * 8), R::feature("PRFMSLC")))
        }
        if names & (1 << 24) != 0 {
            extra.push(((31, 24), R::feature("PCDPHINT")))
        }
    }
    (b, extra)
}
fn ete(t: &Term) -> bool {
    let Term::Test(x) = t else { return false };
    let Field::Named(field) = &x.field else {
        return false;
    };
    matches!(
        (x.reg.as_str(), field.as_str(), x.op, x.value),
        ("TRCIDR0", "TRCBB" | "TRCCCI", "==", 1)
            | ("TRCIDR0", "TSSIZE", "!=", 0)
            | ("TRCIDR2", "CIDSIZE" | "VMIDSIZE", ">", 0)
    )
}
pub fn generate(rows: &[Code], bank: &Bank, regs: &Registers) -> String {
    let mut rules = Rules(vec![R::yes(), R::default(), R::resource()]);
    let mut out = String::from(
        "use super::super::{Code,Feature,Instruction,SysReg,SysOp,PstateField,cpu::{Test,Requirements}};pub(in crate::aarch64)fn requirements(inst:&Instruction)->Requirements{let word=inst.fields;let code=inst.code();let mut reg=None;let id=match code{",
    );
    let mut tables = String::new();
    let mut table = |name: &str, ids: Vec<usize>| {
        write!(tables, "static {name}:[u16;{}]={ids:?};", ids.len()).unwrap()
    };
    let mut special = Arms::default();
    let mut normal = vec![];
    for r in rows {
        let (b, extra) = requirements(r);
        let id = rules.id(b.clone());
        normal.push(id);
        if !extra.is_empty() {
            let mut body = String::new();
            for group in extra.chunk_by(|a, b| a.0.0 == b.0.0 && a.1 == b.1) {
                let ((mask, _), test) = &group[0];
                let n = rules.id(b.clone().and(test.clone()));
                let cases = group
                    .iter()
                    .map(|((_, v), _)| v.to_string())
                    .collect::<Vec<_>>()
                    .join("|");
                write!(body, "if matches!(word&{mask:#x},{cases}){{{n}}}else ").unwrap()
            }
            write!(body, "{{{id}}}").unwrap();
            special.add(&r.name, body)
        }
    }
    for (mode, name) in ["MRS", "MSR", "MRRS", "MSRR"].iter().enumerate() {
        let write = mode % 2 == 1;
        let code = rows
            .iter()
            .find(|r| {
                r.mnemonic == *name
                    && matches!(r.slots.first(), Some(Slot::System(_) | Slot::Reg(..)))
                    && r.slots.iter().any(|s| matches!(s, Slot::System(_)))
            })
            .unwrap();
        let base = requirements(code).0;
        let mut ids = vec![];
        write!(out,"Code::{}=>{{let r=SysReg::decode((word>>5)as u16|0x8000,{write});reg=Some(r);if SysReg::trace_selector(r.0){{1}}else{{",code.name).unwrap();
        if mode >= 2 {
            out.push_str("match r{")
        }
        for v in &bank.regs {
            let mut req = R::default();
            for a in v.access.iter().filter(|a| a.mode == mode) {
                let mut b = R::access(a.reg, a.accessor, a.index);
                if b.0
                    .iter()
                    .all(|g| g.contains(&Term::Feature("ETE".into(), true)))
                {
                    b = b.assume(ete)
                }
                req = req.or(b)
            }
            if mode < 2
                && let Some(t) = &v.etm
            {
                req = req.or(t.requirement(write))
            }
            let id = rules.id(base.clone().and(req));
            if mode >= 2 && id != 1 {
                write!(out, "SysReg::{}=>{id},", v.name.to_ascii_uppercase()).unwrap()
            }
            ids.push(id)
        }
        let unknown = rules.id(base.and(R::resource()));
        if mode >= 2 {
            write!(out, "_ if r.0&0x8000!=0=>{unknown},_=>1,}}").unwrap()
        } else {
            table(name, ids);
            write!(
                out,
                "{name}.get(r.0 as usize).copied().unwrap_or({unknown})"
            )
            .unwrap()
        }
        out.push_str("}},")
    }
    out.push_str("Code::MSR_SI_PSTATE=>match PstateField::read(word).unwrap(){");
    for p in &bank.fields {
        write!(
            out,
            "PstateField::{}=>{},",
            p.variant,
            rules.id(p.required.clone())
        )
        .unwrap()
    }
    out.push_str("},");
    let mut ops = BTreeMap::new();
    for r in rows.iter().filter(|r| r.slots.contains(&Slot::SysOp)) {
        let base = requirements(r).0;
        ops.insert(r.value as usize >> 21 & 3, base.clone());
        write!(
            out,
            "Code::{}=>OPS.get(SysOp::read(word).0 as usize).copied().unwrap_or({}),",
            r.name,
            rules.id(base.and(R::resource()))
        )
        .unwrap()
    }
    table(
        "OPS",
        bank.operations
            .iter()
            .map(|o| rules.id(ops[&(o.raw >> 14)].clone().and(o.required.clone())))
            .collect(),
    );
    table("CODES", normal);
    out += &special.emit("Code");
    out.push_str("_=>CODES[code.0 as usize]};Requirements{code,register:reg,id}}");
    out + &tables + &rules.emit(regs)
}
