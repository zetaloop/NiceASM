use crate::model::{FlagRule, Form, Isa, ResultFlags, Update};

pub fn flags(f: &Form) -> FlagRule {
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
