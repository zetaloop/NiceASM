use super::flags::{self, FlagRule, Update};
use super::{
    encoding::{Predicate, Row, predicate},
    operand::{Address, Direction, Slot},
};
use crate::{
    model::{Element, FlowKind, Isa, Kind, Span},
    output::Arms,
};
use std::fmt::Write;

const NEXT: &str = "Flow{kind:FlowKind::Next,conditional:false}";

fn mask(wire: &[Span]) -> u32 {
    wire.iter().fold(0, |m, &(p, n)| m | (((1 << n) - 1) << p))
}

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
    // These encodings transfer control only when all selected destination bits are set.
    fn pc_mask(&self) -> Option<u32> {
        let f = self.form;
        match f.group {
            "intdp2reg_imm" | "intdp3reg_immsh" | "log2reg_imm" | "logic3reg_immsh" => {
                Some(f.mask("Rd"))
            }
            "addsub16_2h"
                if f.mnemonic != "CMP"
                    && let Slot::Reg(wire) = &self.slots[0] =>
            {
                Some(mask(wire))
            }
            "pushpop16" if self.slots[0] == Slot::StackList(15) => Some(f.mask("P")),
            "ldstm"
                if matches!(self.slots.last(), Some(Slot::Registers(_))) && f.fixed("L") == 1 =>
            {
                Some(1 << 15)
            }
            _ if f.mnemonic == "LDR" && f.fields["Rt"].width == 4 => Some(f.mask("Rt")),
            _ => None,
        }
    }
    fn restore_on_pc(&self) -> bool {
        matches!(
            flags::rule(self.form),
            FlagRule::Data {
                update: Update::RestoreOnPc,
                ..
            }
        )
    }
    fn control(&self) -> Option<String> {
        use FlowKind::*;
        let f = self.form;
        let mask = self.pc_mask();
        let kind = if let Some(branch) = self.branch() {
            branch
        } else if mask.is_some() {
            if self.restore_on_pc() {
                ExceptionReturn
            } else {
                IndirectJump
            }
        } else {
            match f.operation {
                "CBNZ_a32" => DirectJump,
                "TBB" => IndirectJump,
                "SVC_a32" | "HVC_a32" | "SMC_a32" => SystemCall,
                "BKPT" | "UDF" => Exception,
                "DCPS1_a32" | "DCPS2_a32" | "DCPS3_a32" => DebugStateChange,
                "HLT_a32" => Halt,
                _ if matches!(flags::rule(f), FlagRule::Restore) => ExceptionReturn,
                _ => return None,
            }
        };
        let conditional = match predicate(self) {
            Predicate::Always if f.operation == "CBNZ_a32" => "true",
            Predicate::Always => "false",
            _ => "inst.condition().is_some_and(|c|c.flags_read()!=0)",
        };
        let flow = format!("Flow{{kind:FlowKind::{kind:?},conditional:{conditional}}}");
        Some(match mask {
            Some(m) => format!("if inst.fields&{m:#x}=={m:#x}{{{flow}}}else{{{NEXT}}}"),
            None => flow,
        })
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
                && matches!(predicate(self), Predicate::Always)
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
            "eret" | "tblbr" => last.into(),
            _ if self.branch().is_some() => last.into(),
            _ if m == "SMC" || m.starts_with("RFE") => last.into(),
            _ if let Some(mask) = self.pc_mask() => {
                format!("inst.fields&{mask:#x}=={mask:#x}&&{last}")
            }
            _ => return None,
        })
    }
    fn transfer(&self) -> Option<String> {
        let f = self.form;
        if self.restore_on_pc() {
            let mask = self.pc_mask().unwrap();
            return Some(format!(
                "(inst.fields&{mask:#x}=={mask:#x}).then_some(effects::Transfer::Saved{{optional:false}})"
            ));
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
        let mask = mask(w);
        Some(format!("u32::from(word & {mask:#x}==0)<<{bit}"))
    }
}

pub fn generate(rows: &[Row]) -> String {
    use super::encoding::{binding, expansion, relative};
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
        method("control(self,inst:&Instruction)->Flow", NEXT, r.control());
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
