use super::operand::key;
use crate::{
    model::Arrangement,
    model::{Form, Span},
};
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Matrix {
    Mask(u32),
    Table,
    Bytes(u32),
    Lengths(u32),
    Tile(Arrangement, Span),
    Slice(Arrangement, Span, u32, Index),
    Array(Option<Arrangement>, Option<u32>, Index, u32),
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Index {
    pub field: Span,
    pub base: u32,
    pub offset: Span,
    pub count: u32,
}
impl Matrix {
    pub fn parse(f: &Form, ts: &[&str]) -> Self {
        let ts = ts.strip_prefix(&["{"]).unwrap_or(ts);
        let head = key(ts[0]);
        if head == "mask_imm8" {
            return Self::Mask(f.position("mask"));
        }
        if head.starts_with("ZT0") {
            return if head == "ZT0[" {
                Self::Bytes(f.position("offs"))
            } else if ts.get(1).is_some_and(|s| key(s) == "optional_offs") {
                Self::Lengths(f.position("offs"))
            } else {
                Self::Table
            };
        }
        let element = ts
            .iter()
            .find_map(|s| Arrangement::parse(s.strip_prefix('.')?));
        let field = |name| {
            if f.bindings.contains_key(name) {
                f.area_of(name)
            } else {
                (0, 0)
            }
        };
        let index = |name, base| {
            let count = if ts.iter().any(|s| key(s) == "offs4") {
                4
            } else if ts.iter().any(|s| key(s) == "offs2") {
                2
            } else {
                1
            };
            Index {
                field: f.area_of(name),
                base,
                offset: field(if count > 1 { "offs1" } else { "offs" }),
                count,
            }
        };
        if head == "ZA" {
            let groups = ts
                .iter()
                .find_map(|s| {
                    s.split_once("VGx")
                        .map(|(_, n)| n.trim_end_matches(']').parse().unwrap())
                })
                .unwrap_or(1);
            let size = ts.iter().any(|s| key(s) == "T").then(|| f.position("T"));
            return Self::Array(
                element,
                size,
                index(
                    "Wv",
                    if f.group == "mortlach_ctxt_ldst" {
                        12
                    } else {
                        8
                    },
                ),
                groups,
            );
        }
        let tile = field(head);
        let arr = element.unwrap_or_else(|| panic!("{} {ts:?}", f.name));
        assert_eq!(tile.1 + 1, u32::from(arr.bytes), "{}", f.name);
        if f.bindings.contains_key("HV") {
            Self::Slice(arr, tile, f.position("HV"), index("Ws", 12))
        } else {
            Self::Tile(arr, tile)
        }
    }
}
