use super::operand::{Class, Shapes, Slot, join, key};
use crate::{
    model::Arrangement,
    model::{Encoding, Form, Wire},
};
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Vector {
    pub class: Class,
    pub register: u32,
    pub shape: Wire,
    pub elements: Vec<Element>,
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct List {
    pub vector: Vector,
    pub count: u32,
    pub stride: u32,
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Element {
    pub arrangement: Option<Arrangement>,
    pub mask: u32,
    pub fixed: u32,
    pub lane: Lane,
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Lane {
    None,
    Constant(u32),
    Field(Wire),
}
fn skip(mut w: Wire, mut low: u32) -> Wire {
    while low != 0 {
        let (p, n) = w.pop().unwrap();
        if n > low {
            w.push((p + low, n - low))
        }
        low = low.saturating_sub(n)
    }
    join(w)
}
fn lane(f: &Form, id: &str, ts: &[&str], size: u32, mask: &mut u32) -> Lane {
    if !ts
        .iter()
        .any(|t| t.ends_with('[') || f.mnemonic == "PMOV" && key(t) == "optional_imm")
    {
        return Lane::None;
    }
    if ts.contains(&"1") {
        return Lane::Constant(1);
    }
    let w = match f.group {
        "asimdins" | "asisdone"
            if id == "Vn" && f.has("imm4") && f.bindings.contains_key("index2") =>
        {
            skip(f.wire(&["imm4"]), size)
        }
        "asimdins" | "asisdone" => skip(f.wire(&["imm5"]), size + 1),
        "asimdtbl" => {
            let mut fields = f.bound("index");
            for (p, n) in &mut fields {
                let free = (((1u32 << *n) - 1) << *p) & !f.encoding.mask;
                *p = free.trailing_zeros();
                *n = free.count_ones()
            }
            join(fields)
        }
        "asimdelem" | "asisdelem" => {
            let width = if f.mnemonic == "FCMLA" {
                3 - size
            } else if id == "m" {
                *mask = if size == 1 { 15 } else { 31 };
                4 - size
            } else if f.has("sz") && f.bindings["index"][0].name() == "sz" {
                4 - size
            } else if f.bindings["index"].len() == 4 {
                *mask = 7;
                4
            } else {
                f.bindings["index"].len() as u32
            };
            let mut w = f.wire(&["H"]);
            if width > 1 {
                w.push((f.pos("L") + 2 - width, width - 1))
            }
            w
        }
        "asisdlso" | "asisdlsop" => {
            let mut w = f.wire(&["Q"]);
            if size < 3 {
                w.push((f.pos("size") + size, 3 - size))
            }
            w
        }
        "sve_int_perm_dup_i" | "sve_int_perm_dupq_i" | "sve_int_pred_dup" => {
            skip(f.bound("imm"), size + 1)
        }
        _ => {
            let key = ["index", "imm", "imm2"]
                .into_iter()
                .find(|k| f.bindings.contains_key(k))
                .unwrap_or_else(|| panic!("{} lane {ts:?}", f.name));
            join(f.bound(key))
        }
    };
    Lane::Field(w)
}
pub fn parse(f: &Form, e: &Encoding, ts: &[&str], shapes: &Shapes) -> Slot {
    let list = ts[0] == "{";
    let ts = if list { &ts[1..] } else { ts };
    let t = key(ts[0]);
    let id = match t {
        "V" => "m",
        "M_Rm" => "Vm",
        _ => t.trim_end_matches("_mortlach"),
    };
    let class = if id.starts_with("PN") {
        Class::PN
    } else if id.starts_with('P') {
        Class::P
    } else if id.starts_with('Z') {
        Class::Z
    } else {
        Class::V
    };
    let parts = f
        .bindings
        .get(id)
        .unwrap_or_else(|| panic!("{} vector {id} {ts:?}", f.name));
    let field = parts.last().unwrap().name();
    let (mut register, mut mask) = f.area(field);
    let mut fixed = if class == Class::PN && mask == 7 {
        8
    } else {
        0
    };
    if ts.iter().any(|s| s.starts_with('/')) {
        return Slot::Predicate {
            class,
            register,
            mask,
            fixed,
            merge: ts.contains(&"/M"),
            select: if ts.contains(&"ZM") {
                f.mask(f.bindings["ZM"][0].name())
            } else {
                0
            },
        };
    }
    let count = if list {
        let mut n = 1;
        for t in &ts[1..] {
            if *t == "}" {
                break;
            }
            if *t == "COMMA" {
                n += 1
            }
            let next = key(t).trim_end_matches("_mortlach");
            if next.starts_with(id.trim_end_matches('1'))
                && let Some(x) = next.chars().last().unwrap().to_digit(10)
            {
                n = n.max(x)
            }
        }
        n
    } else {
        1
    };
    let mut stride = 1;
    let mut extra = None;
    if t.ends_with("_mortlach") {
        fixed = u32::from(id.starts_with("Zm")) * 16;
        register -= 1;
        mask <<= 1
    } else if parts.len() == 2 && matches!(parts[0].name(), "K" | "T" | "D") {
        extra = Some(f.pos(parts[0].name()));
        if field == "Zk" {
            fixed = 20
        } else {
            stride = 16 / count
        }
    } else if list && ((class == Class::Z && mask != 31) || (class == Class::P && mask != 15)) {
        let shift = count.trailing_zeros();
        register -= shift;
        mask <<= shift
    } else if t == "M_Rm" {
        mask = 31
    }
    let mut shape = vec![];
    let mut arrangements = vec![None];
    for &s in ts {
        if matches!(s, "COMMA" | "}" | "-") {
            break;
        }
        if let Some(a) = shapes.get(s) {
            shape = a.wire.clone();
            arrangements = a.values.clone();
            break;
        }
        if let Some(a) = Arrangement::parse(s)
            && s != "V"
        {
            arrangements[0] = Some(a);
            break;
        }
        if s.starts_with('T') && f.bindings.contains_key(s.split('_').next().unwrap()) {
            panic!("{} missing arrangement {s}", f.name)
        }
    }
    // Fields fixed by the encoding need no entry in the vector selector.
    let mut bits = vec![];
    for &(p, n) in shape.iter().rev() {
        bits.extend(p..p + n)
    }
    for (i, &p) in bits.iter().enumerate().rev() {
        if e.mask >> p & 1 != 0 {
            arrangements = arrangements
                .into_iter()
                .enumerate()
                .filter_map(|(j, a)| ((j >> i) & 1 == ((e.value >> p) & 1) as usize).then_some(a))
                .collect()
        }
    }
    shape = join(
        bits.into_iter()
            .rev()
            .filter(|p| e.mask >> p & 1 == 0)
            .map(|p| (p, 1))
            .collect(),
    );
    if let Some(pos) = extra {
        shape.push((pos, 1));
        arrangements = arrangements.into_iter().flat_map(|a| [a, a]).collect()
    }
    let elements = arrangements
        .into_iter()
        .enumerate()
        .map(|(i, a)| {
            let mut mask = mask;
            let mut fixed = fixed;
            if extra.is_some() {
                fixed |= (i as u32 & 1) << if field == "Zk" { 3 } else { 4 }
            }
            let lane = if a.is_none() && !shape.is_empty() && extra.is_none() {
                mask = 0;
                Lane::None
            } else {
                lane(f, id, ts, a.map_or(0, |a| a.bytes.ilog2()), &mut mask)
            };
            Element {
                arrangement: a,
                mask,
                fixed,
                lane,
            }
        })
        .collect();
    let vector = Vector {
        class,
        register,
        shape,
        elements,
    };
    if list {
        Slot::List(List {
            vector,
            count,
            stride,
        })
    } else if f.group == "sve_int_pred_dup" && id == "Pm" {
        Slot::PredicateSlice(vector, f.position("Wv"))
    } else {
        Slot::Vector(vector)
    }
}
