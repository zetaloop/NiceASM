use super::encoding::Row;
use crate::{
    model::Kind,
    model::{Form, Isa, Wire},
    output::{intern, lookup},
    requirements::{Config, Requirement as R, Term},
    system::{self as sysreg, Registers},
    trace::{self, Width},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

#[derive(Debug, Hash, Clone, Copy, PartialEq, Eq)]
enum Role {
    Register,
    Operation,
    Translate,
    Trace(Width, bool),
}
#[derive(Debug, Hash, Clone, Copy, PartialEq, Eq)]
struct Usage {
    mask: u64,
    levels: u8,
    indirect: u8,
    optional: u8,
    role: Role,
    el3: &'static str,
}
fn levels(x: &Value) -> u8 {
    if x["op"] == "&&" {
        return levels(&x["left"]) & levels(&x["right"]);
    }
    if x["name"] == "IsHighestEL" {
        return 14;
    }
    let a = &x["left"]["values"];
    if a[0]["value"] != "PSTATE" || a[1]["value"] != "EL" {
        return 15;
    }
    let b = &x["right"];
    let mut selected = 0;
    for el in b["values"]
        .as_array()
        .map_or(std::slice::from_ref(b), Vec::as_slice)
    {
        selected |= 1 << el["value"].as_str().unwrap()[2..].parse::<u8>().unwrap()
    }
    if x["op"] == "!=" {
        selected ^ 15
    } else {
        selected
    }
}
fn usage(reg: &Value, a: &Value, write: bool) -> Usage {
    let mut u = Usage {
        mask: sysreg::defined(reg),
        levels: 0,
        indirect: 0,
        optional: 0,
        role: Role::Operation,
        el3: "Always",
    };
    for b in a["access"]["access"].as_array().unwrap() {
        let active = levels(&b["condition"]);
        let first = &b["access"][0];
        if active == 8 && first["access"]["name"] == "Undefined" {
            let test = &first["condition"];
            let src = &test["left"]["value"];
            if src["name"] == "SCR" && src["field"] == "NS" {
                u.el3 = "NonSecureBank"
            }
            if test["expr"]["name"] == "EL2Enabled" {
                u.el3 = "El2Enabled"
            }
        }
        let mut sources = BTreeSet::new();
        let mut source = |name: &str| {
            sources.insert(
                name.trim_start_matches("DirectRead")
                    .trim_end_matches("_NS")
                    .trim_end_matches("_S")
                    .to_owned(),
            );
        };
        sysreg::actions(b, &mut |act| {
            let name = act["name"].as_str().unwrap_or("");
            if matches!(
                name,
                "Undefined" | "Halt" | "ConstrainUnpredictableProcedure"
            ) || name.contains("Trap")
            {
                return;
            }
            u.levels |= active;
            if name == "ExecuteAsNOP" || act["_type"] == "AST.Return" {
                u.optional |= active
            }
            if act["_type"] == "AST.Assignment" {
                u.role = Role::Register;
                let mut x = &act[if write { "var" } else { "val" }];
                while x["_type"] == "AST.SquareOp" {
                    x = &x["var"]
                }
                if let Some(n) = x["name"].as_str() {
                    if n == "Zeros" {
                        u.optional |= active
                    } else {
                        source(n);
                    }
                }
            } else if let Some(reg) = name.strip_prefix("DirectWrite") {
                source(reg);
                u.role = Role::Register
            } else if name.starts_with("Write_") {
                u.role = Role::Register
            } else if name == "AArch32_AT" {
                u.role = Role::Translate
            }
        });
        if sources.len() > 1 {
            u.indirect |= active
        }
    }
    assert_ne!(u.levels, 0);
    u
}
#[derive(Default)]
struct Register {
    fields: [usize; 2],
    usage: [Option<Usage>; 2],
    required: [R; 4],
    access: u8,
}
#[derive(Default)]
struct Bank {
    names: Vec<String>,
    rows: Vec<Register>,
    by_selector: BTreeMap<usize, [usize; 2]>,
}
impl Bank {
    fn add(&mut self, name: String, raw: usize, write: bool, usage: Option<Usage>, req: R) {
        let i = self
            .names
            .iter()
            .position(|n| n == &name)
            .unwrap_or_else(|| {
                self.names.push(name);
                self.rows.push(Register::default());
                self.rows.len() - 1
            });
        let reg = &mut self.rows[i];
        let pair = usize::from(raw & 0xc000 == 0x4000);
        let d = usize::from(write);
        let index = pair * 2 + d;
        assert!(
            reg.fields[pair] == 0 || reg.fields[pair] == raw,
            "{}: {raw:x} {:?}",
            self.names[i],
            reg.fields
        );
        reg.fields[pair] = raw;
        reg.access |= 1 << index;
        reg.required[index] = std::mem::take(&mut reg.required[index]).or(req);
        if let Some(mut u) = usage {
            if let Some(prev) = reg.usage[d] {
                assert_eq!((prev.role, prev.el3), (u.role, u.el3));
                u.mask |= prev.mask;
                u.levels |= prev.levels;
                u.indirect |= prev.indirect;
                u.optional |= prev.optional
            }
            reg.usage[d] = Some(u)
        }
        let id = &mut self.by_selector.entry(raw).or_insert([raw; 2])[d];
        assert!(*id == raw || *id == i);
        *id = i
    }
}
fn requirements(row: &Row) -> R {
    fn gate(x: &Value) -> R {
        if x["op"] == "&&" {
            gate(&x["left"]).and(gate(&x["right"]))
        } else if x["name"] == "IsFeatureImplemented" {
            R::condition(x)
        } else {
            R::yes()
        }
    }
    let f = row.form;
    let mut r = gate(f.condition);
    let g = f.group;
    let m = f.mnemonic;
    let need = if matches!(g, "movsimdgp" | "simd_dup_el") {
        if m == "VMOV" && row.types[0].bits == 32 {
            "FP"
        } else {
            "ADVSIMD"
        }
    } else if g.starts_with("fp")
        || matches!(
            g,
            "simdfp_ldst"
                | "ldstsimdfp"
                | "movfpgp16"
                | "movfpgp32"
                | "movfpsr"
                | "movsimdfpgp64"
                | "simdfp_mov64"
        )
    {
        "FP"
    } else if g.starts_with("simd")
        || g.starts_with("asim")
        || g.starts_with("ldstv")
        || matches!(
            g,
            "ldv_ssall" | "floatdpmac" | "tfloatdpmac" | "tsimd_dotprod"
        )
    {
        "ADVSIMD"
    } else if matches!(m, "HVC" | "DCPS2") {
        "EL2"
    } else if matches!(m, "SMC" | "DCPS3") {
        "EL3"
    } else {
        return r;
    };
    r = r.and(R::feature(need));
    if row.half() {
        r = r.and(R::feature("FP16"))
    }
    if row
        .types
        .iter()
        .any(|t| t.kind == Kind::Poly && t.bits == 64)
    {
        r = r.and(R::feature("PMULL"))
    }
    r
}
fn hardware(rows: &[Row], sys: &[Register], regs: &Registers) -> String {
    let mut rules = vec![R::yes(), R::default(), R::resource()];
    let mut id = |r: R| {
        let r = r.assume(|t| matches!(t,Term::Feature(k,true)if k=="AA32"));
        rules.iter().position(|q| *q == r).unwrap_or_else(|| {
            rules.push(r);
            rules.len() - 1
        })
    };
    let codes: Vec<_> = rows.iter().map(|r| id(requirements(r))).collect();
    let resources: Vec<_> = sys
        .iter()
        .map(|r| r.required.clone().map(&mut id))
        .collect();
    let mut out = format!(
        "pub(super)const UNALLOCATED:u8=1;pub(super)const IMPLEMENTATION:u8=2;pub(super)static REQUIREMENTS:[u8;{}]={codes:?};pub(super)static RESOURCES:[[u8;4];{}]={resources:?};pub(super)static CONDITIONS:[&[cpu::Group];{}]=[",
        codes.len(),
        resources.len(),
        rules.len()
    );
    let mut tests = Config::default();
    let (mut inputs, mut count) = (0, 0);
    for r in rules {
        let mut feats = BTreeSet::new();
        let mut regs = BTreeSet::new();
        out.push_str("&[");
        for path in r.0 {
            let mut raw = vec![];
            let mut custom = false;
            out.push_str("cpu::Group{features:&[");
            for t in path {
                match t {
                    Term::Resource => custom = true,
                    Term::Feature(n, v) => {
                        assert!(v, "negative {n}");
                        write!(out, "Feature::{n},").unwrap();
                        feats.insert(n);
                    }
                    Term::Test(t) => {
                        regs.insert(t.reg.clone());
                        raw.push(t)
                    }
                }
            }
            let config = (custom || !raw.is_empty()).then(|| tests.id(raw));
            write!(out, "],config:{config:?}}},").unwrap()
        }
        out.push_str("],");
        inputs = inputs.max(feats.len() + 1);
        count = count.max(regs.len());
    }
    write!(
        out,
        "];pub(super) const INPUTS:usize={inputs};pub(super)const REGISTERS:usize={count};"
    )
    .unwrap();
    out + &tests.emit(regs, "pub(super)")
}
pub fn generate(rows: &[Row], regs: &Registers, rules: &Value) -> String {
    let mut bank = Bank::default();
    let mut fp = BTreeMap::new();
    for (&(state, _), reg) in &regs.entries {
        if state != "AArch32" {
            continue;
        }
        for a in reg["accessors"].as_array().unwrap() {
            let Some(op) = a["name"].as_str() else {
                continue;
            };
            if matches!(op, "A32.VMRS" | "A32.VMSR") {
                sysreg::selectors(a, &["reg"], &[4], |name, n, _| {
                    fp.insert((op == "A32.VMSR", n), name);
                });
                continue;
            }
            let pair = match op {
                "A32.MRC" | "A32.MCR" => false,
                "A32.MRRC" | "A32.MCRR" => true,
                _ => continue,
            };
            let write = op.starts_with("A32.MC");
            let usage = usage(reg, a, write);
            let (fields, widths, tag): (&[_], &[_], usize) = if pair {
                (&PAIR, &[4, 4, 4], 0x4000)
            } else {
                (&SINGLE, &[4, 3, 4, 4, 3], 0x8000)
            };
            sysreg::selectors(a, fields, widths, |name, bits, i| {
                let keep = if pair { 9 } else { 15 };
                assert_eq!(bits >> keep, 7);
                bank.add(
                    name,
                    tag | (bits & ((1 << keep) - 1)),
                    write,
                    Some(usage),
                    R::access(reg, a, i),
                )
            })
        }
    }
    for t in trace::registers() {
        for high in [false, true] {
            if high && !(256..416).contains(&t.number) {
                continue;
            }
            for write in [false, true] {
                if !t.allows(write) {
                    continue;
                }
                let width = match t.width(write) {
                    Width::Address | Width::Data => t.width(write),
                    _ if high => Width::Mask(0),
                    w => w,
                };
                let (mask, role) = match width {
                    Width::Mask(m) => (m, Role::Register),
                    _ => (
                        0xffffffffu64 << (32 * usize::from(high)),
                        Role::Trace(width, high),
                    ),
                };
                let levels = if t.required.0.is_empty() { 0 } else { 14 };
                let optional = if t.optional(write) { levels } else { 0 };
                bank.add(
                    t.name.clone() + if high { "_HI" } else { "" },
                    t.selector() + (usize::from(high) << 3),
                    write,
                    Some(Usage {
                        mask,
                        levels,
                        indirect: 0,
                        optional,
                        role,
                        el3: "Always",
                    }),
                    t.requirement(write),
                );
            }
        }
    }
    let mut out = String::from("impl SysReg{");
    let n = bank.rows.len();
    let mut valid = [0; 2];
    for ((write, bits), name) in fp {
        valid[usize::from(write)] |= 1 << bits;
        bank.add(name, 0x2000 | bits, write, None, R::yes())
    }
    for (i, name) in bank.names.iter().enumerate() {
        writeln!(
            out,
            "pub const {}:Self=Self({i});",
            name.to_ascii_uppercase().replace('-', "_")
        )
        .unwrap()
    }
    let lower = bank
        .names
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect::<Vec<_>>();
    out += &lookup(&lower, "Self(i)");
    write!(out,"pub fn name(self)->Option<&'static str>{{(self.0<Self::FP).then(||Self::spelling_at(self.0 as usize))}}}} pub(super)const FP_ACCESS:[u16;2]={valid:?};").unwrap();
    out += &sysreg::sync(regs, true);
    out += &hardware(rows, &bank.rows[..n], regs);
    let (profiles, ids) = intern(bank.rows[..n].iter().flat_map(|r| r.usage).flatten());
    let mut ids = ids.into_iter();
    let usage = bank.rows[..n]
        .iter()
        .map(|r| r.usage.map(|v| v.map_or(0, |_| ids.next().unwrap())))
        .collect::<Vec<_>>();
    write!(out,"pub(super)static SYSTEM_USAGE:[[u8;2];{n}]={usage:?};pub(super)static SYSTEM_RULES:[effects::SystemAccess;{}]=[",profiles.len()).unwrap();
    for u in profiles {
        let role = match u.role {
            Role::Trace(w, h) => format!("Trace(crate::arm::trace::Width::{w:?},{h})"),
            r => format!("{r:?}"),
        };
        writeln!(out,"effects::SystemAccess{{mask:{:#x},levels:{},indirect:{},optional:{},role:effects::SystemRole::{role},el3:effects::El3Access::{}}},",u.mask,u.levels,u.indirect,u.optional,u.el3).unwrap()
    }
    let fields = bank.rows.iter().map(|r| r.fields).collect::<Vec<_>>();
    let access = bank.rows.iter().map(|r| r.access).collect::<Vec<_>>();
    let selectors = bank
        .by_selector
        .iter()
        .map(|(&k, &[a, b])| [k, a, b])
        .collect::<Vec<_>>();
    write!(out,"];pub(super)static SYSTEM_FIELDS:[[u16;2];{}]={fields:?};pub(super)static SYSTEM_ACCESS:[u8;{}]={access:?};pub(super)static SYSTEM_NAMES:[[u16;3];{}]={selectors:?};",fields.len(),access.len(),selectors.len()).unwrap();
    let s = regs.fields("AArch32", "FPSCR");
    write!(
        out,
        "pub(super) const FP_VECTOR_MODE:u32={};pub(super)mod fpscr{{pub const ENABLE:u32={};",
        s["Len"] | s["Stride"],
        s["IOE"].trailing_zeros() - s["IOC"].trailing_zeros()
    )
    .unwrap();
    for k in "QC AHP DN FZ FZ16 RMode IOC DZC OFC UFC IXC IDC".split_whitespace() {
        write!(out, "pub const {}:u32={};", k.to_ascii_uppercase(), s[k]).unwrap()
    }
    out.push('}');
    out + &names(rules)
}
fn names(rules: &Value) -> String {
    let mut out = String::new();
    let mut options = crate::model::barriers();
    for ty in ["Barrier", "BankedReg"] {
        write!(out, "impl {ty}{{").unwrap();
        if ty == "BankedReg" {
            options.clear();
            let mut allocated = 0u64;
            for item in rules["banked_reg_option"]["choices"].as_array().unwrap() {
                let id = item["symbols"][0]["rule_id"].as_str().unwrap();
                let Some(rest) = id.strip_prefix("banked_reg_") else {
                    continue;
                };
                let name = rules[id]["symbols"]["symbols"][0]["value"]
                    .as_str()
                    .unwrap();
                if name == "UNPREDICTABLE" {
                    continue;
                }
                let bits = rest.split('_').take(3).collect::<String>();
                let n = usize::from_str_radix(&bits, 2).unwrap();
                allocated |= 1 << n;
                options.push((n, name.to_ascii_uppercase()))
            }
            write!(out, "pub(super)const ALLOCATED:u64={allocated:#x};").unwrap()
        }
        let mut keys = vec![];
        let mut labels = vec![];
        for (n, k) in &options {
            write!(out, "pub const {k}:Self=Self({n});").unwrap();
            keys.push(*n);
            labels.push(k.to_ascii_lowercase())
        }
        out += &lookup(&labels, &format!("Self({keys:?}[i as usize])"));
        out.push_str("pub fn name(self)->Option<&'static str>{match self.0{");
        for (n, k) in &options {
            write!(out, "{n}=>Some({:?}),", k.to_ascii_lowercase()).unwrap()
        }
        out.push_str("_=>None,}}}");
    }
    out.push_str("impl Psr{");
    for n in 1..16 {
        let fields = "FSXC"
            .chars()
            .enumerate()
            .filter(|(i, _)| n & (8 >> i) != 0)
            .map(|(_, c)| c)
            .collect::<String>();
        for reg in ["CPSR", "SPSR"] {
            write!(
                out,
                "pub const {reg}_{fields}:Self=Self::{reg}.fields({n});"
            )
            .unwrap()
        }
    }
    out + "}"
}

fn writes_flags(action: &Value) -> bool {
    let var = &action["var"];
    action["_type"] == "AST.Assignment"
        && var["_type"] == "AST.Concat"
        && var["values"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v["_type"] == "AST.DotAtom" && v["values"][0]["value"] == "PSTATE")
        && var["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["values"][1]["value"].as_str().unwrap())
            .eq(["N", "Z", "C", "V"])
}
const SINGLE: [&str; 5] = ["coproc", "opc1", "CRn", "CRm", "opc2"];
const PAIR: [&str; 3] = ["coproc", "opc1", "CRm"];
pub fn coprocessors(regs: &Registers, forms: &[Form]) -> String {
    let mut wires = Vec::new();
    for (op, names) in [("MRC", &SINGLE[..]), ("MRRC", &PAIR[..])] {
        let mut selections = forms
            .iter()
            .filter(|f| f.isa != Isa::A64 && f.mnemonic == op)
            .map(|f| names.iter().flat_map(|n| f.bound(n)).collect::<Wire>());
        let first = selections.next().unwrap();
        assert!(selections.all(|x| x == first));
        wires.push(first);
    }
    let mut tests = Vec::new();
    for (&(state, _), reg) in &regs.entries {
        if state != "AArch32" {
            continue;
        }
        for a in reg["accessors"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|a| a["name"] == "A32.MRC")
        {
            let mut writes = false;
            sysreg::actions(&a["access"], &mut |x| writes |= writes_flags(x));
            if !writes {
                continue;
            }
            for entry in a["encoding"].as_array().unwrap() {
                let mut mask = 0;
                let mut value = 0;
                for (name, &(pos, width)) in SINGLE.iter().zip(&wires[0]) {
                    let b = crate::json::digits(&entry["encodings"][name]);
                    let bits = u32::from_str_radix(b, 2).unwrap();
                    let w = if *name == "coproc" {
                        b.len() as u32
                    } else {
                        width
                    };
                    assert_eq!(w, b.len() as u32);
                    mask |= ((1 << w) - 1) << pos;
                    value |= bits << pos;
                }
                tests.push(format!("word&{mask:#x}=={value:#x}"));
            }
        }
    }
    assert!(!tests.is_empty());
    format!(
        "pub(super) const CP_FIELDS:[operand::Wire;2]=[&{:?},&{:?}];pub(super)fn apsr_source(word:u32)->bool{{{}}}",
        wires[0],
        wires[1],
        tests.join("||")
    )
}
