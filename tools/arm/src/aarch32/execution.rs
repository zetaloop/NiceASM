use super::flags::{self, FlagRule, Update};
use super::{
    encoding::Row,
    operand::{Address, Direction, Slot},
};
use crate::{
    model::{Element, Isa, Kind},
    output::Arms,
};
use std::fmt::Write;

impl Row<'_> {
    pub fn half(&self) -> bool {
        let f = self.form;
        (matches!(f.group, "ldstsimdfp" | "simdfp_ldst")
            && self.types.first().is_some_and(|t| t.bits == 16))
            || self.types.contains(&Element {
                kind: Kind::Float,
                bits: 16,
            }) && !matches!(
                f.operation,
                "VCVTB" | "VCVTT" | "VCVT_hs" | "VFMAL" | "VFMAL_s" | "VFMSL" | "VFMSL_s"
            )
    }
    pub fn crypto(&self) -> bool {
        let m = self.form.mnemonic;
        m.starts_with("AES") || m.starts_with("SHA1") || m.starts_with("SHA256")
    }
    fn execution(&self) -> Option<String> {
        let f = self.form;
        let m = f.mnemonic;
        let uncond =
            m.starts_with("CRC32") || matches!(m, "HVC" | "ESB" | "TSB" | "CSDB" | "VJCVT");
        if f.isa == Isa::A32 {
            return (self.mask >> 28 == 0
                && (uncond || matches!(m, "BKPT" | "HLT") || self.half()))
            .then(|| "inst.fields >> 28 != 14".into());
        }
        let outside = "inst.slot != ItSlot::Outside";
        let last = "matches!(inst.slot,ItSlot::Inside(_))";
        if matches!(f.group, "bcond" | "bcond16")
            || uncond
            || !matches!(m, "HLT" | "BKPT" | "DCPS1" | "DCPS2" | "DCPS3")
                && matches!(
                    super::encoding::predicate(self),
                    super::encoding::Predicate::Always
                )
            || self.crypto()
            || m == "SB"
            || self.half() && f.operation != "VCVT_xs"
            || self.types.contains(&Element {
                kind: Kind::Poly,
                bits: 64,
            })
        {
            return Some(outside.into());
        }
        Some(match f.group {
            "shift16_imm" => format!("inst.fields&0x1fc0==0&&{outside}"),
            "pushpop16" if m == "POP" => format!("inst.fields&256!=0&&{last}"),
            "addsub16_2h" if m != "CMP" && matches!(self.slots.first(), Some(Slot::Reg(_))) => {
                format!("inst.fields&0x87==0x87&&{last}")
            }
            "ldstm" if m.starts_with("LDM") => format!("inst.fields&32768!=0&&{last}"),
            "b" | "b16" | "bl" | "blx" | "bx16" | "bx_jaz" | "eret" | "tblbr" => last.into(),
            _ if m == "SMC" || m.starts_with("RFE") => last.into(),
            _ if m == "LDR" && f.width == 32 => format!("inst.fields>>12&15==15&&{last}"),
            _ => return None,
        })
    }
    fn transfer(&self) -> Option<String> {
        let f = self.form;
        if matches!(
            flags::rule(f),
            FlagRule::Data {
                update: Update::RestoreOnPc,
                ..
            }
        ) {
            return Some(
                "(inst.fields&0xf000==0xf000).then_some(effects::Transfer::Saved{optional:false})"
                    .into(),
            );
        }
        let kind = match f.operation {
            "ERET_a32" => "Eret",
            "HVC_a32" => "Hypervisor",
            "SMC_a32" => "Monitor",
            "RFE" => "Memory",
            "LDM_e" => "Saved{optional:inst.writeback_listed()}",
            "SUB_i" if f.group == "eret" => "Saved{optional:inst.fields>>16&15!=14}",
            _ => return None,
        };
        Some(format!("Some(effects::Transfer::{kind})"))
    }
    fn saturation(&self) -> Option<&'static str> {
        Some(match self.form.mnemonic {
            "VQSUB" => "inst.operand(1)!=inst.operand(2)",
            "VQDMULH" | "VQMOVN" | "VQRDMLSH" | "VQDMLSL" | "VQRDMULH" | "VQADD" | "VQNEG"
            | "VQMOVUN" | "VQRDMLAH" | "VQDMULL" | "VQDMLAL" | "VQABS" => "true",
            _ => return None,
        })
    }
    fn copied(&self) -> bool {
        self.form.group == "dpint_2r"
            && matches!(
                self.form.mnemonic,
                "REV" | "REV16" | "RBIT" | "REVSH" | "CLZ"
            )
    }
    fn sign(&self) -> Option<String> {
        let Slot::Memory(Address::Immediate(w, _, Direction::Bit(bit)), _) = self.slots.last()?
        else {
            return None;
        };
        let mask = w.iter().fold(0u32, |m, &(p, n)| m | (((1 << n) - 1) << p));
        Some(format!("u32::from(word & {mask:#x}==0)<<{bit}"))
    }
}

pub fn generate(rows: &[Row]) -> String {
    use super::encoding::{binding, expansion, predicate, relative};
    let mut methods = std::collections::BTreeMap::new();
    let mut entries = String::new();
    let mut transforms = vec![(String::new(), None)];
    let mut transforms_by_code = vec![0; rows.len()];
    for relative_only in [true, false] {
        for (i, r) in rows.iter().enumerate() {
            let rel = relative(r);
            if rel.is_some() != relative_only {
                continue;
            }
            let mut body = String::new();
            if r.should != 0 {
                write!(body, "inst.fields=word & !{:#x}", r.should).unwrap();
                if r.default != 0 {
                    write!(body, "|{:#x}", r.default).unwrap()
                }
                body.push(';')
            }
            if r.copied() {
                body.push_str("inst.fields=inst.code.canonical(word);")
            }
            if let Some(sign) = r.sign() {
                write!(body, "inst.fields|={sign};").unwrap()
            }
            if let Some(expansion) = expansion(r) {
                write!(body, "{expansion}.normalize(inst);").unwrap()
            }
            let step = (body, rel);
            let index = transforms
                .iter()
                .position(|x| x == &step)
                .unwrap_or_else(|| {
                    transforms.push(step);
                    transforms.len() - 1
                });
            transforms_by_code[i] = index;
        }
    }
    for (r, id) in rows.iter().zip(transforms_by_code) {
        let f = r.form;
        let flags = flags::generate(f);
        let condition = r.execution();
        let encoding = match (f.isa, f.width) {
            (Isa::A32, _) => "Arm",
            (_, 16) => "Narrow",
            _ => "Wide",
        };
        writeln!(entries,"Form{{encoding:Encoding::{encoding},transform:{id},value:{:#x},mnemonic:Mnemonic::{},predicate:Predicate::{},has_flags:{},constrained_condition:{}}},",r.value|r.default,r.mnemonic,predicate(r),flags.effect.is_some(),condition.is_some()).unwrap();
        let mut method = |sig: &'static str, default: &'static str, body: Option<String>| {
            let arms = methods.entry((sig, default)).or_insert_with(Arms::default);
            if let Some(v) = body {
                arms.add(&r.name, v)
            }
        };
        method(
            "reserved(self)->u32",
            "0",
            (r.should != 0).then(|| format!("{:#x}", r.should)),
        );
        method("zero_sign(self,word:u32)->u32", "0", r.sign());
        let b = binding(r);
        method(
            "binding(self)->Binding",
            "Binding::Direct",
            (b != super::encoding::Binding::Direct).then(|| format!("Binding::{b:?}")),
        );
        method(
            "expansion(self)->Option<Expansion>",
            "None",
            expansion(r).map(|e| format!("Some({e})")),
        );
        method(
            "cumulative_saturation(self,inst:&Instruction)->bool",
            "false",
            r.saturation().map(str::to_string),
        );
        method(
            "transfer(self,inst:&Instruction)->Option<effects::Transfer>",
            "None",
            r.transfer(),
        );
        method(
            "flag_effects(self,inst:&Instruction)->FlagEffects",
            "FlagEffects::default()",
            flags.effect,
        );
        method(
            "shift_count(self,word:u32)->Option<Register>",
            "None",
            flags.count,
        );
        method(
            "uses_carry(self,inst:&Instruction)->bool",
            "false",
            flags.carry,
        );
        method(
            "constrained(self,inst:&Instruction)->bool",
            "false",
            super::constraints::check(r),
        );
        method(
            "execution_constraint(self,inst:&Instruction)->bool",
            "false",
            condition,
        );
    }
    let rel: Vec<_> = transforms.iter().filter_map(|x| x.1.as_deref()).collect();
    let mut out = format!(
        "static RELATIVES:[Relative;{}]=[{}];pub(super)static FORMS:[Form;{}]=[{entries}];pub(super)fn transform(inst:&mut Instruction,pc:u32,id:u8){{let word=inst.fields;match id{{",
        rel.len(),
        rel.join(","),
        rows.len()
    );
    for (i, (body, target)) in transforms.into_iter().enumerate().skip(1) {
        write!(out, "{i}=>{{{body}").unwrap();
        if target.is_some() {
            write!(
                out,
                "(inst.fields,inst.target)=RELATIVES[{}].extract(inst.fields,pc);",
                i - 1
            )
            .unwrap()
        }
        out.push('}')
    }
    out.push_str("_=>unreachable!(),}}impl Code{pub(super)fn relative(self)->Option<&'static Relative>{RELATIVES.get(usize::from(self.form().transform.wrapping_sub(1)))}");
    for (name, selected) in [
        (
            "copied_source",
            rows.iter().filter(|r| r.copied()).collect::<Vec<_>>(),
        ),
        (
            "wide_suffix",
            rows.iter()
                .filter(|r| matches!(r.form.group, "cps" | "hints") && r.form.suffix.contains(&"W"))
                .collect(),
        ),
    ] {
        let cases = crate::output::variants(selected.iter().map(|r| r.name.as_str()));
        write!(
            out,
            "pub(super)fn {name}(self)->bool{{matches!(self,{cases})}}"
        )
        .unwrap()
    }
    for ((sig, default), arms) in methods {
        writeln!(
            out,
            "pub(super) fn {sig}{{match self{{{}_=>{default}}}}}",
            arms.emit("Self")
        )
        .unwrap()
    }
    out + "}"
}
