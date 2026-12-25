use super::{
    operand::{Shapes, Slot, key},
    vector::{self, Vector},
};
use crate::model::{Encoding, Form, Span, Wire};
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Address {
    pub base: Base,
    pub offset: Offset,
    pub writeback: Writeback,
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Base {
    Stack(u32),
    Vector(Vector),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Writeback {
    None,
    Pre,
    Post,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Modifier {
    Lsl,
    Uxtw,
    Sxtw,
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Offset {
    Fixed(i32),
    Unsigned(Wire, u32),
    VectorLength(Wire, u32, bool),
    Multiple(Span, u32),
    Register(u32, u32, bool),
    Indexed(u32, u32, u32, u32),
    Immediate(u32, u32, u32, Option<u32>),
    Vector(Vector, Modifier, u32, u32, Span),
}
impl Address {
    pub fn parse(f: &Form, e: &Encoding, t: &[&str], shapes: &Shapes, count: u32) -> Self {
        let vector = |i: usize| {
            let end = t[i..]
                .iter()
                .position(|s| matches!(*s, "COMMA" | "]"))
                .unwrap()
                + i;
            let Slot::Vector(v) = vector::parse(f, e, &t[i..end], shapes) else {
                unreachable!()
            };
            v
        };
        let base = if key(t[1]) == "Zn" {
            Base::Vector(vector(1))
        } else {
            Base::Stack(f.position("Xn|SP"))
        };
        let writeback = if t.last() == Some(&"!") {
            Writeback::Pre
        } else if t.windows(2).any(|s| s == ["]", "COMMA"]) {
            Writeback::Post
        } else {
            Writeback::None
        };
        let g = f.group;
        let m = f.mnemonic;
        let scale = || match m.as_bytes().last().unwrap() {
            b'B' => 0,
            b'H' => 1,
            b'W' => 2,
            b'D' => 3,
            b'Q' => 4,
            _ => panic!("{}: missing element size", f.name),
        };
        let shift = || {
            if f.args[0] == "Qt" {
                4
            } else {
                f.read(e, "size")
            }
        };
        let amount = t
            .iter()
            .position(|s| *s == "hash")
            .and_then(|i| t[i + 1].trim_end_matches(']').parse::<i32>().ok());
        let offset = if g == "ldst_regoff" && m != "RPRFM" {
            Offset::Indexed(f.pos("Rm"), f.pos("option"), f.pos("S"), shift())
        } else if let Some(i) = t.iter().position(|s| key(s) == "Zm") {
            let sign = if f.has("xs") { f.mask("xs") } else { 0 };
            let kind = if t.contains(&"SXTW") {
                Modifier::Sxtw
            } else if sign != 0 || t.contains(&"UXTW") {
                Modifier::Uxtw
            } else {
                Modifier::Lsl
            };
            Offset::Vector(
                vector(i),
                kind,
                sign,
                amount.unwrap_or(0) as u32,
                if f.bindings.contains_key("amount") {
                    f.area_of("amount")
                } else {
                    (0, 0)
                },
            )
        } else if t.iter().any(|s| matches!(key(s), "Xm" | "optional_Xm")) {
            let optional = t.iter().any(|s| key(s) == "optional_Xm");
            let n = if optional
                && t.iter()
                    .any(|s| s.starts_with("optional_Xm") && *s != "optional_Xm__2")
            {
                scale()
            } else {
                amount.unwrap_or(0) as u32
            };
            Offset::Register(f.position("Xm"), n, optional)
        } else if let Some(n) = amount {
            Offset::Fixed(n)
        } else if g == "mortlach_ctxt_ldst" {
            Offset::VectorLength(f.bound("offs"), 1, false)
        } else if let Some(key) = ["pimm", "simm", "imm"]
            .into_iter()
            .find(|k| f.bindings.contains_key(k))
        {
            let w = f.bound(key);
            let (p, n) = *w.last().unwrap();
            let field = f.bindings[key][0].name();
            match g {
                "asisdlsep" | "asisdlsop" => {
                    Offset::Multiple(f.area(field), if field == "Q" { count * 8 } else { count })
                }
                "sve_mem_32b_acqfill" | "sve_mem_relspill" => Offset::Unsigned(w, 5),
                "sve_mem_ld_dup" => Offset::Immediate(p, n, scale(), None),
                "sve_mem_ldqr_si" => Offset::Immediate(
                    p,
                    n - 1,
                    if m.starts_with("LD1RO") { 5 } else { 4 },
                    Some(p + n - 1),
                ),
                _ if matches!(base, Base::Vector(_)) => Offset::Immediate(p, n, scale(), None),
                _ if g.starts_with("sve_") || g.starts_with("mortlach_") => {
                    Offset::VectorLength(w, count, true)
                }
                "ldst_pos" => Offset::Immediate(p, n, shift(), None),
                "ldst_pac" => Offset::Immediate(p, n, 3, Some(f.pos("S"))),
                _ => {
                    let shift = if g == "ldsttags" || m == "STGP" || f.args[0] == "Qt1" {
                        4
                    } else if n == 7 {
                        if m == "LDPSW" || f.args[0].starts_with(['W', 'S']) {
                            2
                        } else {
                            3
                        }
                    } else {
                        0
                    };
                    Offset::Immediate(p, n - 1, shift, Some(p + n - 1))
                }
            }
        } else {
            Offset::Fixed(0)
        };
        Self {
            base,
            offset,
            writeback,
        }
    }
}
