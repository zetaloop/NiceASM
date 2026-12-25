mod controls;
mod emit;
pub use emit::generate;

use crate::model::{Field, Form};
pub enum Product {
    Integer,
    Half,
    Float,
    Dot,
    BfloatDot,
    Fp8,
    Scaled(u32),
    ScaledArray,
}

#[derive(Clone, Copy)]
pub enum MergeSource {
    Destination,
    First,
    Second,
    Addend,
    Accumulator,
}

#[derive(Clone, Copy)]
pub enum Precision {
    Bytes(u8),
    Scaled(u8, Field),
    Immediate(Field),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    Abs,
    AbsoluteMax,
    Add,
    Multiply,
    Divide,
    Max,
    Number,
    Compare,
    CompareTotal,
    CompareMagnitude,
    Sqrt,
    Reciprocal,
    ReciprocalStep,
    Exponent,
    Rsqrt,
    Round,
    RoundFixed,
    Convert,
    ConvertSve,
    ToBfloat,
    ToFixed,
    FromFixed,
    LogB,
    Widening,
    BfloatProduct,
    FromFp8,
    Fp8ToBfloat,
    ToFp8,
    Suppressed,
}

#[derive(Clone, Copy, Debug)]
pub enum Sign {
    Full,
    Magnitude,
    Absolute,
}

pub enum Inputs {
    Scalar,
    General,
    Simd,
    SimdAccumulate,
    Complex(bool),
    Half,
    Serial,
    Reduction,
    Pairs,
    Predicated,
    Accumulate,
    Merge,
    TopSource,
    TopDestination,
    Part(bool),
    Sources,
    Vectors,
    Matrix,
    TrigSign,
    Multiply(Multiplicands, Product),
    Fp8(Scale, Placement),
}

pub enum Multiplicands {
    Whole,
    Half(bool),
    Interleaved(u8),
    Selected { quarter: bool },
}

pub enum Scale {
    Source { second: bool, bits: u8 },
    Destination(u8),
}

pub enum Placement {
    Half,
    Whole,
    Odd,
    Expand(bool),
}

pub struct Floating {
    pub source: Option<MergeSource>,
    pub operation: Operation,
    pub inputs: Inputs,
    pub step: Precision,
    pub sign: Sign,
    pub rounding: bool,
    pub inexact: bool,
    pub odd: bool,
    pub narrow: bool,
    pub precision: Option<u8>,
    pub fixed: Option<Fixed>,
    pub nan: bool,
    pub segments: bool,
    pub bfloat: bool,
    pub atomic: bool,
}

pub struct Fixed {
    pub width: Option<u8>,
    pub half: bool,
    pub signed: bool,
}

pub fn product(f: &Form) -> Option<Product> {
    use Product::*;
    let (op, operands) = f.operation.split_once('_')?;
    if !operands.starts_with("za") {
        return None;
    }
    let bfloat = op.starts_with("bf");
    if !bfloat && !op.starts_with('f') {
        return None;
    }
    Some(match (op, f.elements.as_slice()) {
        ("fmopab" | "fmopat", _) => Scaled(f.fixed("T")),
        ("fdot" | "fvdot", _) if f.fields.contains_key("Zk") => ScaledArray,
        (_, [_, 1, ..]) => Fp8,
        ("bfmlal" | "bfmlsl", _) => Float,
        (_, [4, 2, ..]) if bfloat => BfloatDot,
        (_, [4, 2, ..]) => Dot,
        (_, [2, ..]) if !bfloat => Half,
        _ => Float,
    })
}

fn bytes(format: u32) -> u8 {
    match format {
        0 => 4,
        1 => 8,
        3 => 2,
        _ => panic!("invalid floating-point format {format}"),
    }
}

fn merge(f: &Form) -> Option<MergeSource> {
    use MergeSource::*;
    Some(match (f.group, f.mnemonic) {
        ("floatdp1" | "float2fix" | "float2int", "FMOV") => return None,
        ("floatdp1", _) => Destination,
        ("floatdp2", _) => First,
        ("floatdp3", _) => Addend,
        ("float2fix" | "float2int", _) if matches!(f.destination, Some(2 | 4 | 8)) => Destination,
        ("asisdelem", "FMLA" | "FMLS") => Accumulator,
        ("asisdelem", "FMUL" | "FMULX") => First,
        ("asisdmisc" | "asisdmiscfp16" | "asisdshf", name)
            if name.starts_with("FCVT")
                || matches!(name, "SCVTF" | "UCVTF" | "FRECPE" | "FRECPX" | "FRSQRTE") =>
        {
            Destination
        }
        ("asisdsame" | "asisdsamefp16", "FACGE" | "FACGT" | "FCMEQ" | "FCMGE" | "FCMGT") => Second,
        ("asisdsame" | "asisdsamefp16", "FABD" | "FMULX" | "FRECPS" | "FRSQRTS") => First,
        _ => return None,
    })
}

fn fp8_conversion(f: &Form) -> Option<(Operation, Inputs)> {
    use Operation::*;
    let bfloat = f.mnemonic.starts_with("BF");
    let simd = f.group.starts_with("asimd");
    let selector = match f.group {
        "asimdmisc"
            if f.source_byte
                && matches!(f.mnemonic, "F1CVTL" | "F2CVTL" | "BF1CVTL" | "BF2CVTL") =>
        {
            Some(f.fixed("size") & 1)
        }
        "sve_fp8_fcvt_wide" => Some(f.fixed("opc") & 1),
        "mortlach_multi2_wide_fp8_cvrt" => Some(f.fixed("opc") >> 1),
        _ => None,
    };
    if let Some(selector) = selector {
        let second = selector != 0;
        let bits = if bfloat { 6 } else { 4 };
        let placement = if simd {
            Placement::Half
        } else if f.group == "sve_fp8_fcvt_wide" {
            Placement::Expand(f.fixed("L") != 0)
        } else {
            Placement::Whole
        };
        return Some((
            if bfloat { Fp8ToBfloat } else { FromFp8 },
            Inputs::Fp8(Scale::Source { second, bits }, placement),
        ));
    }
    if matches!(
        f.group,
        "sve_fp8_fcvt_narrow"
            | "mortlach_multi2_narrow_fp8_cvrt"
            | "mortlach_multi4_narrow_fp8_cvrt"
    ) || f.mnemonic == "FCVTN" && f.dest_byte
    {
        let bits = if !bfloat && f.source_half { 5 } else { 8 };
        let placement = match f.mnemonic {
            "FCVTNT" => Placement::Odd,
            _ if simd && bits == 8 => Placement::Half,
            _ => Placement::Whole,
        };
        return Some((ToFp8, Inputs::Fp8(Scale::Destination(bits), placement)));
    }
    None
}

fn multiply(f: &Form) -> Option<(Operation, Inputs)> {
    use Multiplicands::*;
    use Operation::*;
    let simd = f.group.starts_with("asimd");
    let fp8 = f.source_byte;
    let (op, lanes, product) = match f.mnemonic {
        "FDOT" | "FMMLA" if fp8 => (Suppressed, Whole, Product::Fp8),
        "BFDOT" => (Suppressed, Whole, Product::BfloatDot),
        "FDOT" => (Widening, Whole, Product::Integer),
        "BFMMLA" if f.elements.starts_with(&[4, 2]) => (Suppressed, Whole, Product::BfloatDot),
        "FMMLA" if f.elements.starts_with(&[4, 2]) => (Widening, Whole, Product::Integer),
        "FMLAL" | "FMLAL2" | "FMLSL" | "FMLSL2" => {
            (Widening, Half(f.fixed("U") != 0), Product::Integer)
        }
        "BFMLAL" | "BFMLALB" | "BFMLALT" | "BFMLSLB" | "BFMLSLT" => {
            let pick = if simd {
                Selected { quarter: false }
            } else {
                Interleaved(f.fixed("T") as u8)
            };
            (BfloatProduct, pick, Product::Integer)
        }
        "FMLALB" | "FMLALT" | "FMLSLB" | "FMLSLT" | "FMLALLBB" | "FMLALLBT" | "FMLALLTB"
        | "FMLALLTT" => {
            let quarter = f.mnemonic.starts_with("FMLALL");
            let pick = if simd {
                Selected { quarter }
            } else {
                Interleaved(f.fixed(if quarter { "TT" } else { "T" }) as u8)
            };
            if fp8 {
                (Suppressed, pick, Product::Fp8)
            } else {
                (Widening, pick, Product::Integer)
            }
        }
        _ => return None,
    };
    Some((op, Inputs::Multiply(lanes, product)))
}

fn operation(f: &Form) -> Option<Operation> {
    use Operation::*;
    if f.group == "memop" {
        // Acquire and release spellings share the operation's arithmetic.
        return match f.operation.get(2..)? {
            "FADD" | "BFADD" => Some(Add),
            "FMAX" | "FMIN" | "BFMAX" | "BFMIN" => Some(Max),
            "FMAXNM" | "FMINNM" | "BFMAXNM" | "BFMINNM" => Some(Number),
            _ => None,
        };
    }
    Some(match f.mnemonic {
        "FABS" | "FNEG" => Abs,
        "FAMAX" | "FAMIN" => AbsoluteMax,
        "FADD" | "FSUB" | "FABD" | "FSUBR" | "FADDA" | "FADDP" | "FADDQV" | "FADDV" | "FCADD"
        | "BFADD" | "BFSUB" => Add,
        "FMUL" | "FNMUL" | "FMULX" | "FMLA" | "FMLS" | "FMADD" | "FMSUB" | "FNMADD" | "FNMSUB"
        | "FCMLA" | "FMAD" | "FMSB" | "FNMAD" | "FNMLA" | "FNMLS" | "FNMSB" | "FSCALE"
        | "FTMAD" | "FTSMUL" | "BFMUL" | "BFMLA" | "BFMLS" | "BFSCALE" | "BFMMLA" | "FMMLA" => {
            Multiply
        }
        "FDIV" | "FDIVR" => Divide,
        "FMAX" | "FMIN" | "FMAXP" | "FMINP" | "FMAXV" | "FMINV" | "FMAXQV" | "FMINQV" | "BFMAX"
        | "BFMIN" => Max,
        "FCLAMP" | "BFCLAMP" | "BFMAXNM" | "BFMINNM" | "FMAXNM" | "FMINNM" | "FMAXINM"
        | "FMININM" | "FMAXNMP" | "FMINNMP" | "FMAXNMV" | "FMINNMV" | "FMAXNMQV" | "FMINNMQV"
        | "FMAXINMV" | "FMININMV" | "FMAXMG" | "FMINMG" | "FMAXMGV" | "FMINMGV" | "FMAXMGINM"
        | "FMINMGINM" | "FMAXMGINMV" | "FMINMGINMV" => Number,
        "FACGE" | "FACGT" | "FCMEQ" | "FCMGE" | "FCMGT" | "FCMLE" | "FCMLT" | "FCMNE" | "FCMUO"
        | "FCCMP" | "FCCMPE" | "FCMP" | "FCMPE" => Compare,
        "FCMTLMG" if f.group == "floatcmp" => CompareMagnitude,
        "FCMTL" | "FCMTLMG" => CompareTotal,
        "FLOGB" => LogB,
        "FSQRT" => Sqrt,
        "FRECPE" => Reciprocal,
        "FRECPS" | "FRSQRTS" => ReciprocalStep,
        "FRECPX" => Exponent,
        "FRSQRTE" => Rsqrt,
        "FRINT32X" | "FRINT32Z" | "FRINT64X" | "FRINT64Z" => RoundFixed,
        "FRINTA" | "FRINTI" | "FRINTM" | "FRINTN" | "FRINTP" | "FRINTX" | "FRINTZ" => Round,
        "FCVT" | "FCVTN" | "FCVTL" | "FCVTXN"
            if matches!(f.group, "floatdp1" | "asimdmisc" | "asisdmisc") =>
        {
            Convert
        }
        "FCVT" | "FCVTN" | "FCVTNT" | "FCVTL" | "FCVTLT" | "FCVTX" | "FCVTXNT" => ConvertSve,
        "BFCVT" | "BFCVTN" | "BFCVTNT" => ToBfloat,
        "SCVTF" | "UCVTF" | "SCVTFLT" | "UCVTFLT" => FromFixed,
        "FCVTAS" | "FCVTAU" | "FCVTMS" | "FCVTMU" | "FCVTNS" | "FCVTNU" | "FCVTPS" | "FCVTPU"
        | "FCVTZS" | "FCVTZU" | "FCVTZSN" | "FCVTZUN" | "FJCVTZS" => ToFixed,
        "FMOV" | "FCSEL" => return None,
        _ if f.group.starts_with("sve_fp") || f.group.starts_with("float") => {
            panic!("unknown floating-point operation {}", f.name)
        }
        _ => return None,
    })
}

fn inputs(f: &Form, op: Operation) -> Inputs {
    use Inputs::*;
    let pg = f.fields.contains_key("Pg");
    match f.group {
        "float2fix" | "float2int" => General,
        "floatcmp" | "floatccmp" | "memop" => Scalar,
        "sve_fp_2op_p_vd" => Serial,
        "sve_fp_pairwise" => Pairs,
        "sve_fp_fast_red" | "sve_fp_fast_red_1" | "sve_fp_fast_redq" => Reduction,
        "sve_fp_3op_p_zds_a" | "sve_fp_3op_p_zds_b" => Accumulate,
        "sve_fp_2op_i_p_zds" | "sve_fp_2op_p_zds" | "sve_fp_maxmin" => Merge,
        "sve_fp_ucvtf_wide" => Part(f.mnemonic.ends_with("LT")),
        "sve_fp_fmmla" | "sve_fp_fmmla_nw" if f.mnemonic == "FMMLA" => Matrix,
        _ if f.mnemonic == "FCMLA" => Complex(true),
        _ if f.mnemonic == "FCADD" && pg => Complex(false),
        _ if f.mnemonic == "FTSMUL" => TrigSign,
        _ if pg => match f.mnemonic {
            "FCVTNT" | "BFCVTNT" | "FCVTXNT" => TopDestination,
            "FCVTLT" => TopSource,
            _ => Predicated,
        },
        group if group.starts_with("asimd") || group.starts_with("asisd") => match op {
            Operation::Convert | Operation::ToBfloat => Half,
            _ if matches!(f.mnemonic, "FMLA" | "FMLS" | "FMMLA") => SimdAccumulate,
            _ => Simd,
        },
        _ if matches!(
            f.mnemonic,
            "FMLA" | "FMLS" | "BFMLA" | "BFMLS" | "BFMMLA" | "FTMAD" | "FSCALE" | "BFSCALE"
        ) || matches!(
            op,
            Operation::AbsoluteMax | Operation::Max | Operation::Number
        ) =>
        {
            Vectors
        }
        _ => Sources,
    }
}

pub fn floating(f: &Form) -> Option<Floating> {
    use Operation::*;
    use Precision::*;
    let source = merge(f);
    let (op, inputs) = if let Some(pair) = fp8_conversion(f).or_else(|| multiply(f)) {
        pair
    } else {
        let op = operation(f)?;
        let inputs = if source.is_some() {
            Inputs::Scalar
        } else {
            inputs(f, op)
        };
        (op, inputs)
    };
    let bfloat = f.mnemonic.starts_with("BF")
        || f.operation.starts_with("LDBF")
        || f.operation.starts_with("STBF");
    let mut precision = None;
    let mut narrow = false;
    let mut width = None;
    let step = match op {
        FromFp8 | Fp8ToBfloat | ToFp8 => Bytes(1),
        Suppressed | Widening | BfloatProduct => Bytes(4),
        Convert if f.mnemonic == "FCVT" => {
            let from = bytes(f.fixed("ftype"));
            let to = bytes(f.fixed("opc"));
            precision = Some(from.min(to));
            narrow = from > to;
            Bytes(from.max(to))
        }
        Convert if f.mnemonic != "FCVTXN" => {
            narrow = f.mnemonic == "FCVTN";
            Scaled(2, f.fields["sz"])
        }
        ToBfloat | Convert => {
            narrow = true;
            Bytes(4)
        }
        ConvertSve => {
            let to = f.elements[0];
            let from = *f.elements.last().unwrap();
            narrow = from > to;
            precision = Some(from.min(to));
            Bytes(from.max(to))
        }
        FromFixed | ToFixed if f.fields.contains_key("Pg") => {
            let [to, from] = f.elements[..] else {
                panic!("{}: expected two precisions", f.name)
            };
            precision = Some(if op == FromFixed { to } else { from });
            width = Some(8 * from);
            Bytes(from.max(to))
        }
        _ if f.group == "memop" => Bytes(1 << f.fixed("size").max(1)),
        _ if f.fields.contains_key("ftype") => {
            if op == FromFixed {
                width = Some(32 << f.fixed("sf"));
            }
            Bytes(bytes(f.fixed("ftype")))
        }
        _ if bfloat => Bytes(2),
        _ if let Some(&field) = f.fields.get("immh") => Immediate(field),
        _ if let Some(&field) = f.fields.get("sz")
            && field.value.is_none() =>
        {
            Scaled(4, field)
        }
        _ if let Some(&field) = f.fields.get("size")
            && field.value.is_none() =>
        {
            Scaled(1, field)
        }
        _ if let Some(&n) = f.elements.first() => Bytes(n),
        _ if f.group.ends_with("fp16") || f.group == "asimdall" || f.destination == Some(2) => {
            Bytes(2)
        }
        _ => panic!("{}: missing floating-point precision", f.name),
    };
    let fixed = (op == FromFixed).then(|| Fixed {
        width,
        half: matches!(inputs, Inputs::Part(_)),
        signed: f.mnemonic.starts_with('S'),
    });
    let reduction = matches!(inputs, Inputs::Reduction);
    Some(Floating {
        source,
        operation: op,
        inputs,
        step,
        precision,
        narrow,
        fixed,
        bfloat,
        atomic: f.group == "memop",
        sign: match f.mnemonic {
            "FABS" => Sign::Absolute,
            "FACGE" | "FACGT" | "FLOGB" => Sign::Magnitude,
            "FCMTLMG" if op == CompareTotal => Sign::Magnitude,
            _ => Sign::Full,
        },
        rounding: op == FromFixed
            || matches!(f.mnemonic, "FRINTI" | "FRINTX" | "FRINT32X" | "FRINT64X"),
        inexact: f.mnemonic == "FRINTX",
        odd: matches!(f.mnemonic, "FCVTXN" | "FCVTX" | "FCVTXNT"),
        nan: reduction && (f.mnemonic.ends_with("NMV") || f.mnemonic.ends_with("NMQV")),
        segments: reduction && f.group == "sve_fp_fast_redq",
    })
}
