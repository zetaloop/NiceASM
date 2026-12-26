use super::{
    encoding::Row,
    operand::{Slot, Writeback},
};
use crate::{
    model::{Element, Isa, Kind},
    output::intern,
};
use std::fmt::Write;

fn scalar(r: &Row) -> bool {
    matches!(
        r.form.group,
        "fpdp2reg"
            | "fpdp3reg"
            | "fpcvtrnd"
            | "fpminmaxnm"
            | "fp_2r"
            | "fp_3r"
            | "fp_toint"
            | "fp_minmax"
    )
}
fn control(r: &Row) -> Option<String> {
    use Kind::*;
    let f = r.form;
    let m = f.mnemonic;
    let op = f.operation;
    let mut half = r.types.contains(&Element {
        kind: Float,
        bits: 16,
    });
    let standard = !scalar(r);
    let rule = match r.types.as_slice() {
        [a, b] if a.kind == Bfloat && b.kind == Float => "ToBfloat".into(),
        [a, b] if a.kind == Float && b.kind == Float => {
            half = false;
            match (a.bits, b.bits) {
                (16, _) => "ToHalf",
                (_, 16) => "FromHalf",
                (32, 64) => "Narrow",
                (64, 32) => "Widen",
                _ => unreachable!(),
            }
            .into()
        }
        [a, b] if a.kind == Float && matches!(b.kind, Signed | Unsigned) => {
            let significant = b.bits - u32::from(b.kind == Signed);
            if significant
                <= match a.bits {
                    16 => 11,
                    32 => 24,
                    64 => 53,
                    _ => unreachable!(),
                }
            {
                return None;
            }
            format!(
                "FromFixed{{significant:{significant},rounding:{}}}",
                op == "VCVT_vi"
            )
        }
        [_, b] if b.kind == Float && m.starts_with("VCVT") || m == "VJCVT" => {
            format!("ToFixed{{rounding:{}}}", m == "VCVTR")
        }
        [a] if a.kind == Float && m.starts_with("VRINT") => format!(
            "Round{{exact:{},rounding:{}}}",
            m == "VRINTX",
            !standard && matches!(m, "VRINTR" | "VRINTX")
        ),
        [a] if a.kind == Float || a.kind == Bfloat && m == "VFMA" => match m {
            "VCMP" | "VCMPE" | "VCEQ" | "VCGE" | "VCGT" | "VCLE" | "VCLT" | "VACGE" | "VACGT" => {
                "Compare"
            }
            "VSQRT" => "Sqrt",
            "VRECPE" => "Reciprocal",
            "VRSQRTE" => "ReciprocalSqrt",
            "VFMAL" | "VFMSL" => "LongProduct",
            "VDIV" => "Divide",
            "VFMA" | "VFMS" | "VFNMA" | "VFNMS" | "VMLA" | "VMLS" | "VMUL" | "VNMLA" | "VNMLS"
            | "VNMUL" | "VCMLA" | "VRECPS" | "VRSQRTS" => "Product",
            "VADD" | "VSUB" | "VABD" | "VPADD" | "VCADD" => "Add",
            "VMAX" | "VMIN" | "VMAXNM" | "VMINNM" | "VPMAX" | "VPMIN" => "Extremum",
            _ => return None,
        }
        .into(),
        _ => return None,
    };
    Some(format!(
        "Some(effects::Control{{op:effects::Float::{rule},standard:{standard},half:{half}}})"
    ))
}
fn vector(r: &Row) -> String {
    use Slot::*;
    let f = r.form;
    let op = f.operation;
    let m = f.mnemonic;
    let g = f.group;
    let width = r.types.last().map_or(0, |t| t.bits);
    let float = r.types.last().is_some_and(|t| t.kind == Kind::Float);
    let copy = |dst: &str, src: &str| format!("Copy(effects::Part::{dst},effects::Part::{src})");
    let full = || copy("Full", "Full");
    let packed = |kind: &str, width| format!("Packed(effects::Inputs::{kind},{width})");
    match op {
        "VMOV_i" | "VMVN_i" => return "Constant(false)".into(),
        "VBIC_i" | "VORR_i" => return "Constant(true)".into(),
        "VMOV_h" => return copy("Full", "Low(16)"),
        "VMOVX" => return copy("Full", "Top"),
        "VINS" => return copy("Top", "Low(16)"),
        "VCVTB" | "VCVTT" | "VCVTB_bfs" | "VCVTT_bfs" => {
            let half = if m == "VCVTB" { "Low(16)" } else { "Top" };
            return if r.types[0].bits == 16 {
                copy(half, "Full")
            } else {
                copy("Full", half)
            };
        }
        "VMOV_sr" | "VMOV_rs" | "VDUP_s" | "VDUP_r" => {
            let low = format!("Low({width})");
            return copy(if op == "VMOV_rs" { &low } else { "Full" }, &low);
        }
        _ => (),
    }
    if m == "VMOV" {
        return if f.has("Rt2") { "Pair".into() } else { full() };
    }
    if scalar(r) {
        let compare = matches!(m, "VCMP" | "VCMPE");
        let mut inputs = if compare
            || matches!(
                m,
                "VFMA" | "VFMS" | "VFNMA" | "VFNMS" | "VMLA" | "VMLS" | "VNMLA" | "VNMLS"
            ) {
            1
        } else {
            0
        };
        for (i, slot) in r.slots.iter().enumerate().skip(1) {
            if matches!(slot, Vector(..)) {
                inputs |= 1 << i
            }
        }
        let result = if op == "VCVT_xv" {
            inputs = 1;
            "Fixed"
        } else if compare {
            "Compare"
        } else if m == "VJCVT" {
            "Convert"
        } else {
            "Value"
        };
        let width = width - u32::from(m == "VABS");
        return format!(
            "Scalar{{inputs:{inputs},width:{width},result:effects::ResultKind::{result}}}"
        );
    }
    if op == "VSEL" {
        let cc = f.fixed("cc");
        return format!(
            "Select(Condition::ALL[{}],{width})",
            cc * 4 + (cc.count_ones() % 2) * 2
        );
    }
    if m.starts_with("VCVT")
        || m.starts_with("VRINT")
        || matches!(m, "AESMC" | "AESIMC" | "VMOVL")
        || m == "VNEG" && float
    {
        return full();
    }
    match m {
        "SHA1H" => return copy("Full", "Low(32)"),
        "SHA1C" | "SHA1M" | "SHA1P" => return packed("Words([15,1,15])", 32),
        "SHA1SU0" => return packed("Words([15,3,15])", 32),
        "SHA1SU1" => return packed("Words([15,14,0])", 32),
        "SHA256SU0" => return packed("Words([15,1,0])", 32),
        "SHA256SU1" => return packed("Words([15,14,13])", 32),
        "VTRN" => return format!("Exchange({width})"),
        "VSWP" | "VZIP" | "VUZP" => return "Exchange(0)".into(),
        "VEXT" => return packed("Extract", 8),
        "VRECPE" | "VRSQRTE" if !float => return packed("Estimate", 32),
        "VMOVN" => return packed("Narrow", width / 2),
        "VABS" | "VACGE" | "VACGT" if float => return packed("Magnitude", width),
        "VCMLA" => return packed(&format!("Complex({})", f.pos("rot")), width),
        "VTBL" | "VTBX" => return format!("Lookup{{extend:{}}}", m == "VTBX"),
        "VFMA" if r.types[0].kind == Kind::Bfloat => {
            return packed(&format!("Interleaved({})", f.read(r, "Q") != 0), 16);
        }
        _ => (),
    }
    if matches!(g, "simd2reg_shift" | "simd_2r_shift") && m == "VSHLL" {
        return full();
    }
    if matches!(g, "simd2reg_shift" | "simd_2r_shift")
        || matches!(m, "VQRSHL" | "VQSHL" | "VRSHL" | "VSHL")
    {
        let motion = if !f.has("imm6") {
            "Variable"
        } else if m.ends_with('N') {
            "Narrow"
        } else {
            match m {
                "VSLI" => "InsertLeft",
                "VSRI" => "InsertRight",
                "VSHR" | "VRSHR" => "Right",
                "VRSRA" | "VSRA" => "Accumulate",
                _ => "Left",
            }
        };
        let signed = r.types[0].kind == Kind::Signed;
        let rounded = m.starts_with("VR") || m.starts_with("VQR");
        let saturate = m.starts_with("VQ");
        let convert = signed && (m.ends_with('U') || m.ends_with("UN"));
        return format!(
            "Shift(effects::ShiftRule{{kind:effects::Motion::{motion},width:{width},signed:{signed},rounded:{rounded},saturate:{saturate},convert:{convert}}})"
        );
    }
    let accumulate = matches!(
        m,
        "AESD"
            | "AESE"
            | "SHA256H"
            | "SHA256H2"
            | "VABA"
            | "VABAL"
            | "VBIF"
            | "VBIT"
            | "VBSL"
            | "VDOT"
            | "VFMA"
            | "VFMAL"
            | "VFMS"
            | "VFMSL"
            | "VMLA"
            | "VMLAL"
            | "VMLS"
            | "VMLSL"
            | "VMMLA"
            | "VPADAL"
            | "VQDMLAL"
            | "VQDMLSL"
            | "VQRDMLAH"
            | "VQRDMLSH"
            | "VSDOT"
            | "VSMMLA"
            | "VSUDOT"
            | "VUDOT"
            | "VUMMLA"
            | "VUSDOT"
            | "VUSMMLA"
    );
    let bits = if m.ends_with("DOT") && matches!(r.slots.last(), Some(Lane(..)))
        || r.types.last().is_some_and(|t| t.kind == Kind::Bfloat)
    {
        32
    } else if float || matches!(r.slots.last(), Some(Lane(..))) {
        width
    } else {
        0
    };
    packed(if accumulate { "Accumulate" } else { "Whole" }, bits)
}
fn integer(r: &Row, reads: &mut Vec<Vec<u32>>) -> String {
    use Slot::*;
    let f = r.form;
    let m = f.mnemonic;
    let pair = f.bindings.contains_key("RdLo");
    let count = r
        .slots
        .iter()
        .filter(|s| matches!(s, Reg(_) | Fixed(_)))
        .count();
    let written = if pair {
        2
    } else {
        usize::from(!matches!(m, "CMP" | "CMN" | "TST" | "TEQ"))
    };
    let tied = f.has("Rdn")
        || f.has("Rdm")
        || matches!(r.slots[0], Fixed("SP"))
        || pair && !matches!(m, "SMULL" | "SMULLS" | "UMULL" | "UMULLS");
    let mut masks = vec![u32::MAX; count];
    if !tied {
        masks[..written].fill(0)
    }
    let last = masks.last_mut().unwrap();
    if m.starts_with("CRC32") {
        *last = u32::MAX >> (32 - (8 << f.fixed("sz")))
    } else if matches!(m, "SXTB16" | "UXTB16" | "SXTAB16" | "UXTAB16") {
        *last = 0xff00ff
    } else if matches!(m, "SXTB" | "UXTB" | "SXTAB" | "UXTAB") {
        *last = 255
    } else if matches!(m, "SXTH" | "UXTH" | "SXTAH" | "UXTAH" | "REVSH") {
        *last = 65535
    }
    if matches!(m, "PKHTB" | "PKHBT") {
        masks[1..].copy_from_slice(if m == "PKHTB" {
            &[0xffff0000, 65535]
        } else {
            &[65535, 0xffff0000]
        })
    }
    if matches!(
        f.operation,
        "SMLABB" | "SMULBB" | "SMLALBB" | "SMLAWB" | "SMULWB"
    ) {
        for (i, k) in ["N", "M"].iter().enumerate() {
            if f.has(k) && (i == 1 || !matches!(f.operation, "SMLAWB" | "SMULWB")) {
                masks[written + i] = 65535 << (16 * f.fixed(k))
            }
        }
    }
    let id = reads
        .iter()
        .position(|prev| prev == &masks)
        .unwrap_or_else(|| {
            reads.push(masks);
            reads.len() - 1
        });
    format!("Integer({written},{id})")
}
fn rule(r: &Row, reads: &mut Vec<Vec<u32>>) -> String {
    use crate::model::FlowKind::{DirectCall, DirectJump, IndirectCall};
    use Slot::*;
    let f = r.form;
    let m = f.mnemonic;
    let g = f.group;
    if let Some(kind) = r.branch() {
        return format!(
            "Branch{{link:{},relative:{}}}",
            matches!(kind, DirectCall | IndirectCall),
            matches!(kind, DirectJump | DirectCall)
        );
    }
    let load = m.starts_with("LD") || m.starts_with("VL") || m.starts_with("FL") || m == "POP";
    let index = || {
        if f.isa == Isa::A32 {
            ["Da", "Ia", "Db", "Ib"][(r.value >> 23 & 3) as usize]
        } else if m == "PUSH" || m.ends_with("DB") || f.selected(r, "U") == Some(0) {
            "Db"
        } else {
            "Ia"
        }
    };
    let rule = match m {
        "ADR" => "Adr",
        "MOVT" => "Upper",
        "IT" => "It",
        "ESB" => "SynchronizeErrors",
        "MRS" | "MSR" => {
            if f.has("M1") {
                "Banked"
            } else {
                "Status"
            }
        }
        "VMRS" | "VMSR" => "FloatStatus",
        "MCR" | "MRC" | "MCRR" | "MRRC" => "Coprocessor",
        "SETEND" => "Endian",
        "SET PAN" | "SETPAN" => "Pan",
        "CPS" | "CPSIE" | "CPSID" => "ChangeMode",
        "SEL" => "SelectBytes",
        "ERET" => "Eret",
        "HLT" => "Halt",
        "HVC" => "Entry(effects::Entry::Hypervisor)",
        "SMC" => "Entry(effects::Entry::Monitor)",
        "BKPT" => "Entry(effects::Entry::Breakpoint)",
        "SVC" => "Entry(effects::Entry::Supervisor)",
        "DCPS1" | "DCPS2" | "DCPS3" => return format!("Entry(effects::Entry::Debug({}))", &m[4..]),
        "CBZ" | "CBNZ" => return format!("CompareBranch({})", m == "CBNZ"),
        "BFC" | "BFI" => "BitField(true)",
        "SBFX" | "UBFX" => "BitField(false)",
        "LDC" | "STC" => return format!("Address(effects::Data::Debug({load}))"),
        "PLD" | "PLDW" | "PLI" => "Address(effects::Data::Preload)",
        "TBB" => "Address(effects::Data::Table(1))",
        "TBH" => "Address(effects::Data::Table(2))",
        _ if m.starts_with("RFE") => return format!("Rfe(effects::Index::{})", index()),
        _ if m.starts_with("SRS") => return format!("Srs(effects::Index::{})", index()),
        _ if matches!(g, "ldstm" | "ldstexcept" | "pushpop16" | "ldstm16") => {
            return format!(
                "List{{load:{load},pair:{},index:effects::Index::{}}}",
                f.isa == Isa::T32 && f.width == 32,
                index()
            );
        }
        _ if matches!(r.slots.first(), Some(Structure(..))) => {
            return format!(
                "VectorMemory{{load:{load},width:{},elements:{}}}",
                r.types[0].bits,
                &m[3..]
            );
        }
        _ if matches!(g, "ldstsimdfp" | "simdfp_ldst") => {
            return if matches!(r.slots.last(), Some(Vectors(..))) {
                format!(
                    "Vectors{{load:{load},limit:{},index:effects::Index::{}}}",
                    if m.starts_with('F') { 16 } else { 32 },
                    if f.read(r, "U") == 1 { "Ia" } else { "Db" }
                )
            } else {
                format!(
                    "VectorMemory{{load:{load},width:{},elements:1}}",
                    8 << f.read(r, "size")
                )
            };
        }
        _ if r.slots.iter().any(|s| matches!(s, Memory(..) | Target)) => {
            let unprivileged = m.ends_with('T');
            let width = m.trim_end_matches('T');
            let bytes = if width.ends_with('B') {
                1
            } else if width.ends_with('H') {
                2
            } else if width.ends_with('D') {
                8
            } else {
                4
            };
            let low = f.fields["Rt"].width == 3;
            let writeback = matches!(
                r.slots.last(),
                Some(Memory(_, Writeback::Pre | Writeback::Post))
            );
            let exclusive = m.contains("EX");
            let order = if m.starts_with("LDA") {
                "Acquire"
            } else if m.starts_with("STL") {
                "Release"
            } else {
                "Relaxed"
            };
            return format!(
                "Address(effects::Data::Core{{load:{load},bytes:{bytes},low:{low},writeback:{writeback},exclusive:{exclusive},order:MemoryOrder::{order},unprivileged:{unprivileged}}})"
            );
        }
        _ if r.slots.iter().any(|s| matches!(s, Vector(..) | Lane(..))) => return vector(r),
        _ if matches!(r.slots.first(), Some(Reg(_) | Fixed(_))) => return integer(r, reads),
        _ => "None",
    };
    rule.into()
}
pub fn generate(rows: &[Row]) -> String {
    let mut reads = vec![];
    let (plans, index) = intern(rows.iter().map(|r| {
        let f = r.form;
        let scalar = matches!(
            f.group,
            "fpdp3reg" | "fp_3r" | "fpimm" | "fp_movi" | "fpextins" | "fp_extins"
        ) || matches!(f.group, "fpdp2reg" | "fp_2r")
            && matches!(f.mnemonic, "VABS" | "VNEG" | "VSQRT" | "VMOV");
        let control = control(r).unwrap_or_else(|| "None".into());
        let action = rule(r, &mut reads);
        format!("effects::Plan{{rule:effects::Rule::{action},control:{control},scalar:{scalar}}}")
    }));
    let mut out = format!("pub(super)static INTEGER_READS:[&[u32];{}]=[", reads.len());
    for v in reads {
        write!(out, "&{v:?},").unwrap()
    }
    write!(out,"];impl Code{{pub(super)fn register_plan(self)->&'static effects::Plan{{static INDEX:[u16;{}]={index:?};static PLANS:[effects::Plan;{}]=[{}];&PLANS[INDEX[self.0 as usize]as usize]}}pub(super)fn register_rule(self)->effects::Rule{{self.register_plan().rule}}}}",rows.len(),plans.len(),plans.join(",")).unwrap();
    out
}
