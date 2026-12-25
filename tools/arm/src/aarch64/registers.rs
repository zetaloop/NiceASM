use super::{
    encoding::Code,
    general::General,
    operand::{Class, Slot},
    simd,
};
use crate::output::{Arms, intern};
use std::fmt::Write;
pub enum Float {
    Matrix,
    Vector,
    Merge {
        shift: u8,
        accumulator: bool,
        sign: super::float::Sign,
    },
}
#[derive(Default)]
pub struct Facts {
    pub control: bool,
    pub choice: bool,
    pub fp: Option<Float>,
}
fn predicate(r: &Code) -> Option<String> {
    let f = r.form;
    let g = f.group;
    let m = f.mnemonic;
    if g.starts_with("sve_int_index_") {
        return Some("Index".into());
    }
    if g.starts_with("sve_int_while") {
        return Some("While".into());
    }
    if g.starts_with("sve_int_reduce_") {
        return Some("Reduction".into());
    }
    if g.starts_with("sve_int_count") && g != "sve_int_count"
        || g.starts_with("sve_int_pred_pattern")
    {
        let n = if matches!(r.slots[0], Slot::Vector(_)) {
            None
        } else if f.args.iter().any(|x| x.starts_with("Wdn")) {
            Some(32)
        } else {
            Some(64)
        };
        return Some(format!("Update({n:?})"));
    }
    Some(
        match g {
            "sve_intx_arith_binary_pairs" => "Pairs",
            "sve_int_pred_log" => "Logic",
            "sve_int_perm_compact" => "Reduction",
            "sve_int_perm_expand" => "Expand",
            "sve_intx_perm_bit" => match m {
                "BDEP" => "BitDeposit",
                "BEXT" => "BitExtract",
                _ => "BitGroup",
            },
            "sve_int_break" | "sve_int_brkp" => {
                return Some(format!(
                    "Break{{after:{}}}",
                    m.trim_end_matches('S').ends_with('A')
                ));
            }
            "sve_int_brkn" => "Propagate",
            "sve_int_scmp_vi" | "sve_int_ucmp_vi" | "sve_intx_histcnt" => "Compare(0)",
            "sve_int_cmp_0" | "sve_int_cmp_1" => {
                if f.args.last() == Some(&".D") {
                    "Compare(8)"
                } else {
                    "Compare(0)"
                }
            }
            "sve_intx_match" => "Compare(16)",
            "sve_int_count"
            | "sve_int_dup_mask_imm"
            | "sve_int_dup_imm"
            | "sve_int_dup_fpimm"
            | "sve_int_pfalse"
            | "sve_int_ptrue"
            | "sve_int_pn_ptrue" => "Write",
            "sve_int_pcount_pn" | "sve_int_ctr_to_mask" => "Counter",
            "sve_int_pcount_pred" => match m {
                "FIRSTP" => "Search(false)",
                "LASTP" => "Search(true)",
                _ => "Count",
            },
            "sve_int_perm_dup_r" => "Scalar{insert:false}",
            "sve_int_perm_insrs" | "sve_int_perm_insrv" => "Scalar{insert:true}",
            "sve_int_perm_extq" => "Extract{segmented:true}",
            "sve_intx_perm_extract_i" | "sve_int_perm_extract_i" => "Extract{segmented:false}",
            "sve_int_bin_cons_misc_0_c" => "Exponent([10,14,17])",
            "sve_int_bin_cons_misc_0_b" => "Trig",
            "sve_int_mladdsub_vvv_pred"
            | "sve_int_mlas_vvv_pred"
            | "sve_intx_accumulate_long_pairs" => "Accumulate",
            "sve_int_mov_v2p" | "sve_int_mov_p2v" => "Move",
            "sve_int_un_pred_arit_0" => match m.as_bytes().last() {
                Some(b'B') => "Field(0,8)",
                Some(b'H') => "Field(0,16)",
                Some(b'W') => "Field(0,32)",
                _ => return None,
            },
            "sve_intx_pred_arith_unary" => "Field(23,9)",
            _ if m.starts_with("LAST") || m.starts_with("CLAST") => {
                return Some(format!(
                    "Last{{after:{},conditional:{}}}",
                    m.ends_with('A'),
                    m.starts_with('C')
                ));
            }
            _ if m == "PFIRST" => "First",
            _ if m == "PNEXT" => "Next",
            _ if m == "PTEST" => "Test",
            _ if m == "SPLICE" => "Splice",
            _ => return None,
        }
        .into(),
    )
}
fn matrix(r: &Code) -> String {
    let m = r.form.mnemonic;
    let g = r.form.group;
    if matches!(m, "ADDHA" | "ADDVA") {
        return format!("Add{{horizontal:{}}}", m == "ADDHA");
    }
    if matches!(m, "ZERO" | "MOVT") || g.ends_with("_prod") || g.ends_with("_prod4") {
        return "Transfer".into();
    }
    let write = matches!(r.slots[0], Slot::Matrix(_)) || m == "MOVAZ";
    let read = !write
        || r.slots
            .iter()
            .any(|s| matches!(s, Slot::Predicate { merge: true, .. }))
        || m != "MOVA" && !g.contains("_zz_za_int_");
    let half = match m {
        "FVDOTB" => Some(0),
        "FVDOTT" => Some(1),
        _ => None,
    };
    format!("Slice{{read:{read},write:{write},half:{half:?}}}")
}
fn extension(r: &Code, info: &Facts, shifts: &mut Arms, regions: &mut Arms) -> Option<String> {
    let m = r.form.mnemonic;
    let g = r.form.group;
    match info.fp {
        Some(Float::Merge {
            shift,
            accumulator,
            sign,
        }) => {
            return Some(format!(
                "Float(Some(Merge{{shift:{shift},accumulator:{accumulator},sign:Sign::{sign:?}}}))"
            ));
        }
        Some(Float::Vector) => return Some("Float(None)".into()),
        Some(Float::Matrix) | None => (),
    }
    if info.choice {
        return Some("Choice".into());
    }
    if r.lanes() {
        return Some(
            if r.slots.len() == 2 {
                "Address"
            } else {
                "Lanes"
            }
            .into(),
        );
    }
    if matches!(g, "systemmove" | "systemmovepr") {
        return Some("System".into());
    }
    if matches!(m, "TBL" | "TBLQ" | "TBX" | "TBXQ") {
        return Some(format!(
            "Lookup(Lookup::Elements{{preserve:{},segmented:{}}})",
            m.starts_with("TBX"),
            m.ends_with('Q')
        ));
    }
    if let Some(bits) = m.strip_prefix("LUTI") {
        return Some(format!(
            "Lookup(Lookup::Packed{{bits:{bits},word_stride:{}}})",
            g.starts_with("mortlach_expand") && bits != "6"
        ));
    }
    if g.starts_with("mortlach_") && r.slots.iter().any(|s| matches!(s, Slot::Matrix(_))) {
        return Some(format!("Matrix(Matrix::{})", matrix(r)));
    }
    if matches!(g, "asimdins" | "asisdone") || m == "FMOV" && g.starts_with("float") {
        return Some("Copy".into());
    }
    if matches!(g, "asimdshf" | "asisdshf") {
        shifts.add(&r.name, simd::shift(r));
        return Some("Shift".into());
    }
    if g.starts_with("asim")
        || g.starts_with("asis") && !g.starts_with("asisdls")
        || g.starts_with("crypto")
    {
        return Some(format!("Simd(Operation::{})", simd::fixed(r)));
    }
    if !g.starts_with("sve_") && !g.starts_with("mortlach_") {
        return None;
    }
    if g == "sve_int_pred_dup" {
        return Some("PredicateSlice".into());
    }
    if matches!(m, "WRFFR" | "RDFFR" | "RDFFRS" | "SETFFR") {
        return Some("Ffr".into());
    }
    if let Some(region) = simd::region(r) {
        regions.add(&r.name, format!("Selection::{region}"));
        return Some("Region".into());
    }
    if let Some(action) = predicate(r) {
        return Some(format!("Predicate(Action::{action})"));
    }
    if r.slots
        .iter()
        .any(|s| matches!(s,Slot::Vector(v)if v.class==Class::Z) || matches!(s, Slot::List(_)))
    {
        return Some(format!("Simd(Operation::{})", simd::segment(r)));
    }
    None
}
pub fn generate(rows: &[Code], general: &[General], facts: &[Facts]) -> String {
    let mut shifts = Arms::default();
    let mut regions = Arms::default();
    let (plans, index) = intern(rows.iter().zip(general).zip(facts).map(|((r, g), info)| {
        let ext = extension(r, info, &mut shifts, &mut regions);
        (
            info.control,
            g.active(),
            r.transfer().is_some_and(|t| t.vector),
            ext,
        )
    }));
    let mut out = format!(
        "use crate::aarch64::{{RegOperand,effects::{{ranges::{{Selection,Extension,Plan}},predicate::Action,lookup::Lookup,matrix::Matrix,simd::{{Operation,Input,Segment,Shift}}}}}};pub(in crate::aarch64)fn shift(inst:&Instruction)->Option<(Coverage,Coverage,bool)>{{let word=inst.fields;Some(match inst.code(){{{}_=>return None}})}}pub(in crate::aarch64)fn region(code:Code,source:RegOperand)->Option<Selection>{{Some(match code{{{}_=>return None}})}}pub(in crate::aarch64)fn plan(code:Code)->&'static Plan{{static INDEX:[u8;{}]={index:?};static PLANS:[Plan;{}]=[",
        shifts.emit("Code"),
        regions.emit("Code"),
        index.len(),
        plans.len()
    );
    for (control, general, vector, ext) in plans {
        let extended = ext.map_or_else(|| "None".into(), |e| format!("Some(Extension::{e})"));
        writeln!(
            out,
            "Plan{{control:{control},general:{general},vector:{vector},extended:{extended}}},"
        )
        .unwrap()
    }
    out + "];&PLANS[INDEX[code.0 as usize]as usize]}"
}
