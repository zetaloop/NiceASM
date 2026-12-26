use crate::model::{FlowKind, Form, Isa};
pub type Code<'a> = crate::model::Row<'a, super::operand::Slot>;
pub fn codes<'a>(forms: &'a [Form], rules: &serde_json::Value) -> Vec<Code<'a>> {
    let mut result = vec![];
    for form in forms.iter().filter(|f| f.isa == Isa::A64) {
        let name = form.name.to_ascii_uppercase();
        let mut add = |name, mut encoding| {
            let shapes = super::shapes::arrangements(form, &encoding, rules);
            for a in shapes.values() {
                encoding.allow(&a.wire, |i| a.values[i as usize].is_some());
            }
            super::allocation::constrain(form, &mut encoding);
            let (slots, tied) = super::operand::parse(form, &encoding, &shapes);
            result.push(Code {
                form,
                name,
                encoding,
                slots,
                tied,
            })
        };
        if form.suffix.contains(&"bt_option") {
            let field = form.bindings["bt"][0].name();
            for (bit, suffix) in ["B", "T"].into_iter().enumerate() {
                let mut e = form.encoding.clone();
                form.set(&mut e, field, bit as u32);
                e.mnemonic.push_str(suffix);
                add(name.replacen(form.mnemonic, &e.mnemonic, 1), e)
            }
        } else {
            add(name, form.encoding.clone())
        }
    }
    result.sort_by(|a, b| a.name.cmp(&b.name));
    result
}

impl Code<'_> {
    pub fn conditional_jump(&self) -> bool {
        matches!(
            self.form.group,
            "condbranch"
                | "testbranch"
                | "compbranch"
                | "compbranch_imm"
                | "compbranch_regs"
                | "compbranch_regs2"
        )
    }
    pub fn fault(&self) -> bool {
        matches!(
            self.form.group,
            "compfault_regs" | "compfault_imm" | "testfault"
        ) || self.form.operation == "FLT"
    }
    pub fn flow_kind(&self) -> FlowKind {
        use FlowKind::*;
        match self.form.operation {
            "B_uncond" => DirectJump,
            "BL" => DirectCall,
            "BR" | "BRA" => IndirectJump,
            "BLR" | "BLRA" => IndirectCall,
            "RET" | "RETA" | "RETASPPC_imm" | "RETASPPCR_reg" => Return,
            "ERET" | "ERETA" | "TEXIT" => ExceptionReturn,
            "SVC" | "HVC" | "SMC" => SystemCall,
            "BRK" | "UDF_perm_undef" | "TENTER" => Exception,
            "DRPS" | "DCPS1" | "DCPS2" | "DCPS3" => DebugStateChange,
            "HLT" => Halt,
            _ if self.fault() => Exception,
            _ if self.conditional_jump() => DirectJump,
            _ => Next,
        }
    }
    pub fn relative(&self) -> Option<Relative> {
        let f = self.form;
        if !f.bindings.contains_key("label") {
            return None;
        }
        let page = f.mnemonic == "ADRP";
        let back = matches!(f.group, "dp_1src_imm" | "miscbranch");
        let shift = if page {
            12
        } else if f.group == "pcreladdr" {
            0
        } else {
            2
        };
        Some(Relative {
            wire: f.bound("label"),
            shift,
            back,
            page,
        })
    }
}
#[derive(PartialEq, Eq, Hash, Clone)]
pub struct Relative {
    wire: crate::model::Wire,
    shift: u8,
    back: bool,
    pub page: bool,
}
impl std::fmt::Display for Relative {
    fn fmt(&self, o: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let width: u32 = self.wire.iter().map(|v| v.1).sum();
        write!(
            o,
            "Relative{{wire:&{:?},width:{width},shift:{},signed:{},subtract:{},base_mask:{}}}",
            self.wire,
            self.shift,
            !self.back,
            self.back,
            if self.page { 4095 } else { 0 }
        )
    }
}
pub fn generate(rows: &[Code]) -> String {
    use crate::output::{enumeration, intern};
    use std::fmt::Write;
    let mut out = String::from(
        "use super::{Flow,FlowKind,Form,Code,Mnemonic,Relative,Slot,Register,RegisterClass,RegisterForm,ModifierKind,AddressForm,Writeback,memory};",
    );
    out += &enumeration(
        "Code",
        &rows.iter().map(|r| r.name.clone()).collect::<Vec<_>>(),
        false,
    );
    let (rel, index) = intern(rows.iter().filter_map(Code::relative));
    let (flows, flow_ids) = intern(
        rows.iter()
            .map(|r| (r.flow_kind(), r.conditional_jump() || r.fault())),
    );
    write!(out, "const FLOWS:[Flow;{}]=[", flows.len()).unwrap();
    for (kind, conditional) in flows {
        write!(
            out,
            "Flow{{kind:FlowKind::{kind:?},conditional:{conditional}}},"
        )
        .unwrap();
    }
    let mut ids = index.into_iter();
    let mut positions = vec![];
    write!(out, "];pub(super) static FORMS:[Form;{}]=[", rows.len()).unwrap();
    for (r, flow) in rows.iter().zip(flow_ids) {
        let f = r.form;
        let e = &r.encoding;
        positions.push(if f.bindings.contains_key("label") {
            ids.next().unwrap()
        } else {
            rel.len()
        });
        let upper = f.suffix.contains(&"s_2_option");
        let first = if matches!(f.mnemonic, "LASTA" | "LASTB" | "CLASTA" | "CLASTB")
            && f.args[0].split("__").next() == Some("R")
        {
            2
        } else {
            0
        };
        writeln!(
            out,
            "Form{{mask:{:#x},value:{:#x},flow:FLOWS[{flow}],upper:{upper},first:{first}}},",
            e.mask | e.should,
            e.value | e.default
        )
        .unwrap()
    }
    write!(out,"];pub(super)static RELATIVE:[Relative;{}]=[{}];impl Code{{pub(super)const fn relative(self)->Option<&'static Relative>{{const INDEX:[u8;{}]={positions:?};let i=INDEX[self.0 as usize]as usize;if i<RELATIVE.len(){{Some(&RELATIVE[i])}}else{{None}}}}}}",rel.len(),rel.iter().map(|r|r.to_string()).collect::<Vec<_>>().join(","),rows.len()).unwrap();
    out
}
