use crate::model::{Field, Form, Isa};
pub enum Update {
    Never,
    OutsideIt,
    Compare,
    Always,
    RestoreOnPc,
}

pub enum ResultFlags {
    Nz,
    Nzc,
    Nzcv,
    Expanded,
}

pub enum FlagRule {
    Unchanged,
    Data {
        result: ResultFlags,
        read_carry: bool,
        immediate_carry: bool,
        shift: Option<Field>,
        count: Option<Field>,
        update: Update,
    },
    ReadStatus,
    WriteStatus,
    FpStatus,
    Coprocessor,
    Save,
    Restore,
    Saturate,
    SaturatingDifference,
    SignedSaturate,
    WriteGe,
    ReadGe,
    Select(u32),
    Index,
    Rrx,
}

pub fn rule(f: &Form) -> FlagRule {
    use FlagRule::*;
    use ResultFlags::*;
    match f.operation {
        "ERET_a32" | "RFE" | "LDM_e" => Restore,
        "SUB_i" if f.group == "eret" => Restore,
        "SVC_a32" | "HVC_a32" | "SMC_a32" | "BKPT" | "HLT_a32" => Save,
        "MRS_a32" => ReadStatus,
        "MSR_i" | "MSR_r" => WriteStatus,
        "MRC" => Coprocessor,
        "VMRS" => FpStatus,
        "VSEL" => Select([0, 6, 10, 12][f.fixed("cc") as usize]),
        "SEL" => ReadGe,
        "SADD16" | "SADD8" | "SASX" | "SSAX" | "SSUB16" | "SSUB8" | "UADD16" | "UADD8" | "UASX"
        | "USAX" | "USUB16" | "USUB8" => WriteGe,
        "QSUB" => SaturatingDifference,
        // Exchanging the halves makes the two products equal for identical inputs.
        "SMLSD" if f.fixed("M") == 1 => SaturatingDifference,
        "QADD" | "QDADD" | "QDSUB" | "SMLABB" | "SMLAWB" | "SMLAD" | "SMLSD" | "SMUAD" | "USAT"
        | "USAT16" => Saturate,
        "SSAT" | "SSAT16" => SignedSaturate,
        _ if matches!(f.group, "ldstreg" | "preload_reg") => {
            match (f.fields["stype"].value, f.fields["imm5"].value) {
                (Some(3), Some(0)) => Rrx,
                _ => Index,
            }
        }
        _ => {
            let op = f.operation.split('_').next().unwrap();
            let result = match op {
                "ADD" | "ADC" | "SUB" | "SBC" | "RSB" | "RSC" | "CMP" | "CMN" => Nzcv,
                "MOV" | "MVN" | "AND" | "BIC" | "EOR" | "ORN" | "ORR" | "TEQ" | "TST" => Nzc,
                "MUL" | "MLA" | "UMULL" | "UMLAL" | "SMULL" | "SMLAL" => Nz,
                _ => return Unchanged,
            };
            let count = f.fields.get("Rs").copied();
            let update = if f.outside.is_some() {
                Update::OutsideIt
            } else if matches!(op, "TST" | "TEQ" | "CMP" | "CMN") {
                Update::Compare
            } else if f.width != 16 && f.fields.get("S").is_some_and(|s| s.value == Some(1)) {
                if f.isa == Isa::A32 && !matches!(result, Nz) && count.is_none() {
                    Update::RestoreOnPc
                } else {
                    Update::Always
                }
            } else {
                Update::Never
            };
            let shift = match (f.group, count) {
                ("shift16_imm", _) => Some(f.fields["op"]),
                (_, None) => f.fields.get("stype").copied(),
                _ => None,
            };
            let logical = matches!(result, Nzc);
            let immediate = logical && f.operation.ends_with("_i");
            let result = if immediate && f.width != 16 {
                Expanded
            } else if logical && shift.is_none() && count.is_none() {
                Nz
            } else {
                result
            };
            Data {
                result,
                read_carry: matches!(op, "ADC" | "SBC" | "RSC"),
                immediate_carry: immediate,
                shift,
                count: count.filter(|_| logical),
                update,
            }
        }
    }
}

#[derive(Default)]
pub struct Flags {
    pub effect: Option<String>,
    pub carry: Option<String>,
    pub count: Option<String>,
}

impl Field {
    pub fn span(self) -> String {
        format!("({}, {})", self.start, self.width)
    }
}

fn amount(f: &Form) -> String {
    if let Some(field) = f.fields.get("imm5") {
        format!("&[{}]", field.span())
    } else {
        format!(
            "&[{}, {}]",
            f.fields["imm3"].span(),
            f.fields["imm2"].span()
        )
    }
}

pub fn generate(f: &Form) -> Flags {
    use FlagRule::*;
    let mut row = Flags::default();
    row.effect = Some(match rule(f) {
        Unchanged => return row,
        Save => "FlagEffects::access(FlagEffects::APSR,0)".into(),
        Restore => "FlagEffects::access(0,FlagEffects::APSR)".into(),
        ReadStatus => format!(
            "if inst.fields & {:#x}==0 {{FlagEffects::access(FlagEffects::APSR,0)}} else {{FlagEffects::default()}}",
            f.fields["R"].mask()
        ),
        WriteStatus => format!(
            "FlagEffects::status_write(Slot::Psr({},Some({})).read(inst))",
            f.fields["R"].start, f.fields["mask"].start
        ),
        FpStatus => "inst.fp_status_flags()".into(),
        Coprocessor => {
            let rt = f.fields["Rt"].mask();
            format!(
                "if inst.fields & {rt:#x}=={rt:#x} && !self.constrained(inst) {{FlagEffects::access(0,FlagEffects::NZCV)}} else {{FlagEffects::default()}}"
            )
        }
        Saturate => "FlagEffects::saturation(true)".into(),
        SaturatingDifference => format!(
            "FlagEffects::saturation(operand::read(&[{}],inst.fields)!=operand::read(&[{}],inst.fields))",
            f.fields["Rn"].span(),
            f.fields["Rm"].span()
        ),
        SignedSaturate => {
            let width = f.fields["sat_imm"];
            if f.fields.get("sh").is_some_and(|s| s.value == Some(1)) {
                format!(
                    "FlagEffects::signed_saturation(Slot::FixedShift(ShiftKind::Asr,{}).read(inst),operand::read(&[{}],inst.fields)+1)",
                    amount(f),
                    width.span()
                )
            } else {
                let mask = width.mask();
                format!("FlagEffects::saturation(inst.fields & {mask:#x} != {mask:#x})")
            }
        }
        WriteGe => "FlagEffects::access(0,FlagEffects::GE)".into(),
        ReadGe => "FlagEffects::access(FlagEffects::GE,0)".into(),
        Select(cc) => {
            let condition = format!("Condition::ALL[{cc}]");
            format!("FlagEffects::access({condition}.flags_read(),0)")
        }
        Index => "FlagEffects::shift(IndexShift::Arm.read(inst.fields).into(),0)".into(),
        Rrx => "FlagEffects::shift(IndexShift::Rrx.read(inst.fields).into(),0)".into(),
        Data {
            result,
            read_carry,
            immediate_carry,
            shift,
            count,
            update,
        } => {
            let writes = !matches!(update, Update::Never);
            if writes && let Some(rs) = count {
                row.count = Some(format!(
                    "Some(Register::ALL[operand::read(&[{}],word) as usize])",
                    rs.span()
                ));
            }
            let written = match result {
                ResultFlags::Nz => "FlagEffects::NZ",
                ResultFlags::Nzc => "FlagEffects::NZC",
                ResultFlags::Nzcv => "FlagEffects::NZCV",
                ResultFlags::Expanded => {
                    "if self.expansion().unwrap().rotates(inst.fields) {FlagEffects::NZC}else{FlagEffects::NZ}"
                }
            };
            let written = match update {
                Update::Never => "0".into(),
                Update::OutsideIt => {
                    if immediate_carry {
                        row.carry = Some("inst.slot == ItSlot::Outside".into());
                    }
                    format!("if inst.slot==ItSlot::Outside {{{written}}} else {{0}}")
                }
                Update::RestoreOnPc => {
                    let rd = f.fields["Rd"].mask();
                    if immediate_carry {
                        row.carry = Some(format!("inst.fields & {rd:#x} != {rd:#x}"));
                    }
                    let other = if matches!(result, ResultFlags::Expanded) {
                        written.into()
                    } else {
                        format!("{{{written}}}")
                    };
                    format!("if inst.fields & {rd:#x}=={rd:#x} {{FlagEffects::APSR}}else {other}")
                }
                Update::Always | Update::Compare => {
                    row.carry = immediate_carry.then(|| "true".into());
                    written.into()
                }
            };
            if read_carry {
                format!("FlagEffects::access(Flag::C.mask(),{written})")
            } else if let Some(kind) = shift {
                format!(
                    "FlagEffects::shift(Slot::Shift({},{}).read(inst),{written})",
                    kind.start,
                    amount(f)
                )
            } else if writes {
                format!("FlagEffects::access(0,{written})")
            } else {
                return row;
            }
        }
    });
    row
}
