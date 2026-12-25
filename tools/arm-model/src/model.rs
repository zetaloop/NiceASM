use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Isa {
    A32,
    T32,
    A64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Field {
    pub start: u8,
    pub width: u8,
    pub value: Option<u32>,
}
pub type Span = (u32, u32);
pub type Wire = Vec<Span>;
impl Field {
    pub fn range(self) -> Span {
        (self.start.into(), self.width.into())
    }
    pub fn mask(self) -> u32 {
        (u32::MAX >> (32 - self.width)) << self.start
    }
}
#[derive(Clone, Debug)]
pub struct Encoding {
    pub types: Vec<Element>,
    pub mask: u32,
    pub value: u32,
    pub should: u32,
    pub default: u32,
    pub excluded: Vec<Span>,
    pub mnemonic: String,
}
#[derive(Clone, Copy, Debug)]
pub enum Part<'a> {
    Field(&'a str),
    InvertedXor(&'a str, &'a str),
}
impl<'a> Part<'a> {
    pub fn name(&self) -> &'a str {
        match *self {
            Self::Field(n) | Self::InvertedXor(n, _) => n,
        }
    }
}
#[derive(Debug)]
pub struct Form<'a> {
    pub isa: Isa,
    pub group: &'a str,
    pub name: &'a str,
    pub operation: &'a str,
    pub width: u8,
    pub mnemonic: &'a str,
    pub syntax: Vec<&'a str>,
    pub suffix: Vec<&'a str>,
    pub args: Vec<&'a str>,
    pub outside: Option<&'a str>,
    pub fields: BTreeMap<&'a str, Field>,
    pub ordered: Vec<&'a str>,
    pub bindings: BTreeMap<&'a str, Vec<Part<'a>>>,
    pub encoding: Encoding,
    pub destination: Option<u8>,
    pub source_byte: bool,
    pub source_half: bool,
    pub dest_byte: bool,
    pub elements: Vec<u8>,
    pub aliases: &'a [Value],
    pub condition: &'a Value,
}
impl Form<'_> {
    pub fn has(&self, k: &str) -> bool {
        self.fields.contains_key(k)
    }
    pub fn pos(&self, k: &str) -> u32 {
        self.fields
            .get(k)
            .unwrap_or_else(|| panic!("{}: no {k}", self.name))
            .start
            .into()
    }
    pub fn mask(&self, k: &str) -> u32 {
        self.fields[k].mask()
    }
    pub fn read(&self, e: &Encoding, key: &str) -> u32 {
        (e.value & self.mask(key)) >> self.pos(key)
    }
    pub fn set(&self, e: &mut Encoding, k: &str, v: u32) {
        e.fix(self.mask(k), v << self.pos(k))
    }
    pub fn wire(&self, keys: &[&str]) -> Wire {
        keys.iter().map(|k| self.fields[k].range()).collect()
    }
    pub fn bound(&self, k: &str) -> Wire {
        self.bindings[k]
            .iter()
            .map(|p| self.fields[p.name()].range())
            .collect()
    }
    pub fn imm(&self) -> Vec<&str> {
        self.ordered
            .iter()
            .copied()
            .filter(|k| k.starts_with("imm") && self.mask(k) & self.encoding.should == 0)
            .collect()
    }
    pub fn selected(&self, e: &Encoding, k: &str) -> Option<u32> {
        let field = self.fields.get(k)?;
        let m = field.mask();
        (m & e.mask == m).then(|| self.read(e, k))
    }
}
#[derive(Clone)]
pub struct Row<'a, S> {
    pub form: &'a Form<'a>,
    pub name: String,
    pub encoding: Encoding,
    pub slots: Vec<S>,
    pub tied: Option<usize>,
}
impl<S> std::ops::Deref for Row<'_, S> {
    type Target = Encoding;
    fn deref(&self) -> &Encoding {
        &self.encoding
    }
}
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

impl Form<'_> {
    pub fn fixed(&self, field: &str) -> u32 {
        self.fields[field]
            .value
            .unwrap_or_else(|| panic!("{}: variable {field}", self.name))
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Signed,
    Unsigned,
    Int,
    Float,
    Bfloat,
    Poly,
    Bits,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Element {
    pub kind: Kind,
    pub bits: u32,
}
impl Encoding {
    pub fn element(&mut self, label: &str) {
        let offset = label.find(|c: char| c.is_ascii_digit()).unwrap();
        let kind = match &label[..offset] {
            "S" => Kind::Signed,
            "U" => Kind::Unsigned,
            "I" => Kind::Int,
            "F" => Kind::Float,
            "BF" => Kind::Bfloat,
            "P" => Kind::Poly,
            "" => Kind::Bits,
            _ => panic!("element {label}"),
        };
        self.types.push(Element {
            kind,
            bits: label[offset..].parse().unwrap(),
        });
        self.mnemonic.push('_');
        self.mnemonic.push_str(label);
    }
}
