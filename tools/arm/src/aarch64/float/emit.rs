use super::{
    Floating, Inputs, MergeSource, Multiplicands, Placement, Precision, Product, Scale,
    controls::{Controls, controls},
};
use crate::model::{Field, Form};
fn product(op: Product) -> String {
    match op {
        Product::Integer => "Integer".into(),
        Product::Half => "Half".into(),
        Product::Float => "Float".into(),
        Product::Dot => "Dot".into(),
        Product::BfloatDot => "BfloatDot".into(),
        Product::Fp8 => "Fp8".into(),
        Product::Scaled(n) => format!("Scaled({n})"),
        Product::ScaledArray => "ScaledArray".into(),
    }
}

impl Field {
    fn read(self) -> String {
        format!("((word>>{})&{})", self.start, (1u32 << self.width) - 1)
    }
}

fn sources(f: &Form, inputs: Inputs, narrow: bool) -> String {
    let half = || format!("word&(1<<{})!=0", f.fields["Q"].start);
    match inputs {
        Inputs::Scalar => "None".into(),
        Inputs::General => "General".into(),
        Inputs::Simd => "Simd".into(),
        Inputs::SimdAccumulate => "SimdAccumulate".into(),
        Inputs::Complex(mul) => format!("Complex({mul})"),
        Inputs::Half => format!("Half({narrow},{})", half()),
        Inputs::Serial => "Serial".into(),
        Inputs::Reduction => "Reduction".into(),
        Inputs::Pairs => "Pairs".into(),
        Inputs::Predicated => "Predicated".into(),
        Inputs::Accumulate => "Accumulate".into(),
        Inputs::Merge => "Merge".into(),
        Inputs::TopSource => "TopSource".into(),
        Inputs::TopDestination => "TopDestination".into(),
        Inputs::Part(high) => format!("Part({})", u8::from(high)),
        Inputs::Sources => "Sources".into(),
        Inputs::Vectors => "Vectors".into(),
        Inputs::Matrix => "Matrix".into(),
        Inputs::TrigSign => "TrigSign".into(),
        Inputs::Multiply(lanes, kind) => {
            let lanes = match lanes {
                Multiplicands::Whole => "Whole".into(),
                Multiplicands::Half(high) => format!("Half({})", u8::from(high)),
                Multiplicands::Interleaved(n) => format!("Interleaved({n})"),
                Multiplicands::Selected { quarter } => {
                    let q = f.fields["Q"].start;
                    if quarter {
                        let size = f.fields["size"].start;
                        format!("Interleaved((((word>>{q})&1)<<1)|((word>>{size})&1))")
                    } else {
                        format!("Interleaved((word>>{q})&1)")
                    }
                }
            };
            format!(
                "Multiply(Multiplicands::{lanes},Product::{})",
                product(kind)
            )
        }
        Inputs::Fp8(scale, place) => {
            let (which, field, bits) = match scale {
                Scale::Source {
                    second: false,
                    bits,
                } => ("F8S1", "LSCALE", bits),
                Scale::Source { second: true, bits } => ("F8S2", "LSCALE2", bits),
                Scale::Destination(bits) => ("F8D", "NSCALE", bits),
            };
            let layout = match place {
                Placement::Whole => "Whole".into(),
                Placement::Half => format!("Half({})", half()),
                Placement::Odd => "Odd".into(),
                Placement::Expand(high) => format!("Expand({})", u8::from(high)),
            };
            format!(
                "Fp8(fp::{which},{}u64<<fp::{field}.trailing_zeros(),Placement::{layout})",
                (1u32 << bits) - 1
            )
        }
    }
}

use crate::system::{Fields, Registers};
use std::{collections::BTreeMap, fmt::Write};

struct Fp<'a> {
    control: Fields<'a>,
    status: Fields<'a>,
}
impl Fp<'_> {
    fn masks(&self, c: &Controls) -> String {
        let kind = if c.kind.is_empty() { "Fixed" } else { c.kind };
        let read = c.read.iter().fold(0, |x, k| x | self.control[k]);
        let conditional = c.conditional.iter().fold(0, |x, k| x | self.control[k]);
        let status = c.status.iter().fold(0, |x, k| x | self.status[k]);
        format!(
            "Controls{{kind:Rule::{kind},read:{read},conditional:{conditional},status:{status}}}"
        )
    }
    fn floating(&self, f: &Form, op: Floating) -> String {
        let sign = op.sign;
        let step = match op.step {
            Precision::Bytes(n) => n.to_string(),
            Precision::Scaled(base, field) => format!("{base}u32<<{}", field.read()),
            Precision::Immediate(field) => format!("1u32<<{}.ilog2()", field.read()),
        };
        let bytes = op.precision.or(match op.step {
            Precision::Bytes(n) => Some(n),
            _ => None,
        });
        let control = controls(&op, bytes == Some(2));
        let half = bytes
            .is_none()
            .then(|| controls(&op, true))
            .filter(|c| *c != control);
        let selected = if let Some(input) = op.fixed {
            let precision = match (op.precision, op.step) {
                (Some(n), Precision::Bytes(s)) if s != n => n.to_string(),
                (Some(n), Precision::Scaled(..) | Precision::Immediate(_)) => n.to_string(),
                _ => "step".into(),
            };
            let mut fixed = match (input.width, op.step) {
                (Some(bits), Precision::Bytes(n)) if bits != n * 8 => bits.to_string(),
                _ if input.half => "(step/2)*8".into(),
                _ => "step*8".into(),
            };
            if input.signed {
                fixed.push_str("-1")
            }
            format!("Controls::from_fixed(inst,{fixed},{precision})")
        } else if let Some(half) = half {
            format!(
                "if step==2{{{}}}else{{{}}}",
                self.masks(&half),
                self.masks(&control)
            )
        } else {
            self.masks(&control)
        };
        let identity = if op.nan { self.control["AH"] } else { 0 };
        let predicate = f.fields.get("Pg").map_or_else(
            || "None".to_owned(),
            |p| format!("Some({} as u8)", p.read()),
        );
        let inputs = sources(f, op.inputs, op.narrow);
        let segments = op.segments;
        format!(
            "{{let step={step};Floating{{step,control:{selected},predicate:{predicate},identity:{identity},segments:{segments},inputs:Inputs::{inputs},sign:Sign::{sign:?}}}}}"
        )
    }
}

pub fn generate(
    codes: &[crate::aarch64::encoding::Code],
    registers: &Registers,
) -> (String, Vec<crate::aarch64::registers::Facts>) {
    use crate::aarch64::registers::{Facts, Float};
    let mut uses = Vec::with_capacity(codes.len());
    let fp = Fp {
        control: registers.fields("AArch64", "FPCR"),
        status: registers.fields("AArch64", "FPSR"),
    };
    let mode = registers.fields("AArch64", "FPMR");
    let mut optional = BTreeMap::new();
    for (_, bits, condition) in registers.layout("AArch64", "FPCR") {
        if let Some(cond) = condition {
            assert_eq!(cond["name"], "IsFeatureImplemented");
            let feature = cond["arguments"][0]["value"]
                .as_str()
                .unwrap()
                .strip_prefix("FEAT_")
                .unwrap();
            *optional.entry(feature).or_insert(0) |= bits
        }
    }
    let mut out = String::from(
        "use crate::aarch64::effects::float::{Floating,Controls,Merge,Rule,Inputs,Sign,Product,Multiplicands,Placement};pub(in crate::aarch64)mod fp{",
    );
    let shift = fp.control["IOE"].trailing_zeros() - fp.status["IOC"].trailing_zeros();
    let mut traps = 0;
    for k in ["IO", "DZ", "ID", "UF", "OF", "IX"] {
        let mask = fp.control[format!("{k}E").as_str()];
        assert_eq!(mask, fp.status[format!("{k}C").as_str()] << shift);
        traps |= mask
    }
    optional.insert("TRAPFPE", traps);
    for (fields, ty, list) in [
        (&mode, "u64", "F8S1 F8S2 F8D OSM OSC NSCALE LSCALE LSCALE2"),
        (
            &fp.control,
            "u32",
            "AH EBF AHP FIZ FZ FZ16 DN UFE IXE IDE OFE",
        ),
        (&fp.status, "u32", "IDC UFC IXC OFC"),
    ] {
        for k in list.split_whitespace() {
            writeln!(out, "pub const {k}:{ty}={};", fields[k]).unwrap()
        }
    }
    writeln!(out,"pub const ROUNDING:u32={};pub const ENABLE:u32={shift};pub const TRAPS:u32={traps};pub const OPTIONAL:&[(crate::aarch64::Feature,u32)]=&[",fp.control["RMode"]).unwrap();
    let mut fields = optional.into_iter().collect::<Vec<_>>();
    fields.sort_by_key(|(name, bits)| (*name == "TRAPFPE", std::cmp::Reverse(*bits)));
    for (name, bits) in fields {
        writeln!(out, "(crate::aarch64::Feature::{name},{bits}),").unwrap()
    }
    write!(
        out,
        "];}}pub(in crate::aarch64)const QC:u32={};",
        fp.status["QC"].trailing_zeros()
    )
    .unwrap();
    let mut products = crate::output::Arms::default();
    let mut cases = crate::output::Arms::default();
    let mut merges = 0;
    for r in codes {
        let f = r.form;
        let mut facts = Facts::default();
        if let Some(p) = super::product(f) {
            facts.fp = Some(Float::Matrix);
            products.add(&r.name, format!("Product::{}", product(p)))
        } else if let Some(op) = super::floating(f) {
            facts.fp = Some(if let Some(source) = op.source {
                let key = match source {
                    MergeSource::Destination | MergeSource::Accumulator => "Rd",
                    MergeSource::First => "Rn",
                    MergeSource::Second => "Rm",
                    MergeSource::Addend => "Ra",
                };
                let field = f.fields[key];
                assert_eq!(field.width, 5);
                assert!(
                    f.bindings
                        .values()
                        .any(|path| path.len() == 1 && path[0].name() == key),
                    "{} missing {key}",
                    f.name
                );
                merges += 1;
                Float::Merge {
                    shift: field.start,
                    accumulator: matches!(source, MergeSource::Accumulator),
                    sign: op.sign,
                }
            } else {
                Float::Vector
            });
            cases.add(&r.name, fp.floating(f, op))
        }
        uses.push(facts)
    }
    println!("A64: {merges} scalar merges");
    write!(out,"pub(in crate::aarch64)fn product(code:Code)->Product{{match code{{{}_=>Product::Integer,}}}}pub(in crate::aarch64)fn floating(inst:&Instruction)->Option<Floating>{{let word=inst.fields;Some(match inst.code(){{{}_=>return None,}})}}",products.emit("Code"),cases.emit("Code")).unwrap();
    (out, uses)
}
