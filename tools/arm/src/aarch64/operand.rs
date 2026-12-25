use super::shapes::Shape;
use super::{
    address::Address,
    matrix::Matrix,
    vector::{List, Vector},
};
use crate::{
    model::Arrangement,
    model::{Encoding, Form, Span, Wire},
};
use std::collections::BTreeMap;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    W,
    X,
    B,
    H,
    S,
    D,
    Q,
    V,
    Z,
    P,
    PN,
}
impl Class {
    pub fn element(bytes: u8) -> Self {
        use Class::*;
        match bytes {
            1 => B,
            2 => H,
            4 => S,
            8 => D,
            16 => Q,
            _ => unreachable!(),
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Slot {
    Reg(Class, u32),
    Stack(Class, u32),
    Next(Class, u32),
    BitRegister(u32, u32),
    Scalar(u32, u32, Vec<(Option<Class>, u32)>),
    Modified {
        class: Class,
        register: u32,
        modifier: Span,
        amount: Span,
        extended: bool,
    },
    Predicate {
        class: Class,
        register: u32,
        mask: u32,
        fixed: u32,
        merge: bool,
        select: u32,
    },
    Vector(Vector),
    PredicateSlice(Vector, u32),
    List(List),
    Matrix(Matrix),
    Immediate(Wire),
    Signed(Wire),
    Biased(Wire),
    Scaled(Wire, u8),
    Fraction(Wire, u32),
    Float(Wire),
    ByteMask(Wire),
    ElementShift(Wire, bool),
    Shifted {
        wire: Wire,
        select: u32,
        count: u32,
        step: u32,
        msl: bool,
        infer: bool,
        signed: bool,
    },
    Logical(u32, u32),
    VectorLogical(u32),
    Numbers(u32, u32, &'static [u16]),
    Values(u32, [u8; 2]),
    Fixed(Fixed),
    Condition(Wire),
    Selector(Selector, Wire),
    Hint(u32, &'static [&'static str]),
    System(bool),
    Pstate,
    PstateImmediate,
    SysOp,
    Target,
    Memory(Address),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fixed {
    Zero,
    FloatZero,
    X16,
    Csync,
    Dsync,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Selector {
    Pattern,
    Barrier,
    BarrierNxs,
    VectorCount,
    Prefetch(u32),
    RangePrefetch,
    ScalablePrefetch,
}
pub type Shapes<'a> = BTreeMap<&'a str, Shape>;
pub fn key(s: &str) -> &str {
    s.split("__").next().unwrap()
}
impl Form<'_> {
    pub fn position(&self, s: &str) -> u32 {
        let [v] = self
            .bindings
            .get(s)
            .unwrap_or_else(|| panic!("{} missing binding {s}", self.name))
            .as_slice()
        else {
            panic!("{} composite {s}", self.name)
        };
        self.pos(v.name())
    }
    pub fn area(&self, k: &str) -> Span {
        let field = self.fields[k];
        (field.start.into(), (1 << field.width) - 1)
    }
    pub fn area_of(&self, k: &str) -> Span {
        self.area(self.bindings[k][0].name())
    }
}
pub fn width(w: &Wire) -> u32 {
    w.iter().map(|s| s.1).sum()
}
pub fn join(w: Wire) -> Wire {
    let mut wire = Wire::new();
    for (p, n) in w {
        if let Some((pos, bits)) = wire.last_mut()
            && *pos == p + n
        {
            *bits += n;
            *pos = p
        } else {
            wire.push((p, n))
        }
    }
    wire
}
fn immediate(f: &Form, e: &Encoding, t: &str) -> Slot {
    use Slot::*;
    let m = f.mnemonic;
    let g = f.group;
    match t {
        "0" => return Fixed(self::Fixed::Zero),
        "0.0" => return Fixed(self::Fixed::FloatZero),
        _ => (),
    }
    match g {
        "pstate" => return PstateImmediate,
        "log_imm" => return Logical(f.pos("imms"), 32 << f.fixed("sf")),
        "sve_int_log_imm" | "sve_int_dup_mask_imm" => return VectorLogical(f.pos("imm13")),
        "sve_fp_2op_i_p_zds" => {
            return Values(
                f.pos("i1"),
                match m {
                    "FMUL" => [1, 4],
                    "FADD" | "FSUB" | "FSUBR" => [1, 2],
                    _ => [0, 2],
                },
            );
        }
        "asimdext" => return Immediate(f.wire(&["imm4"])),
        "asimdimm" => {
            let w = join(f.bound(if f.bindings.contains_key("imm8") {
                "imm8"
            } else {
                "imm"
            }));
            if m == "FMOV" {
                return Float(w);
            }
            if !f.bindings.contains_key("imm8") {
                return ByteMask(w);
            }
            let varying = f.mask("cmode") & !e.mask;
            if varying == 0 {
                return Immediate(w);
            }
            let select = varying.trailing_zeros();
            return Shifted {
                wire: w,
                select,
                count: varying.count_ones(),
                step: 8,
                msl: f.args.contains(&"MSL"),
                infer: false,
                signed: false,
            };
        }
        "floatimm" | "sve_int_dup_fpimm" | "sve_int_dup_fpimm_pred" => {
            return Float(f.wire(&["imm8"]));
        }
        "addsub_imm"
        | "movewide"
        | "sve_int_arith_imm0"
        | "sve_int_dup_imm"
        | "sve_int_dup_imm_pred" => {
            let w = f.bound("imm");
            let select = f.bindings["shift"][0].name();
            return Shifted {
                step: width(&w),
                wire: w,
                select: f.pos(select),
                count: f.fields[select].width.into(),
                msl: false,
                infer: g != "movewide",
                signed: matches!(g, "sve_int_dup_imm" | "sve_int_dup_imm_pred"),
            };
        }
        _ => (),
    }
    if f.has("immh") || f.has("tszh") || f.has("tsize") && f.bindings.contains_key("const") {
        let w = join(f.bound(if f.bindings.contains_key("shift") {
            "shift"
        } else if f.bindings.contains_key("fbits") {
            "fbits"
        } else {
            "const"
        }));
        return ElementShift(
            w,
            !matches!(
                m,
                "LSL"
                    | "SLI"
                    | "SHL"
                    | "SQSHL"
                    | "SQSHLU"
                    | "UQSHL"
                    | "SSHLL"
                    | "USHLL"
                    | "SSHLLB"
                    | "SSHLLT"
                    | "USHLLB"
                    | "USHLLT"
            ),
        );
    }
    if f.has("rot") && matches!(key(t), "const" | "rotate_option") {
        let (pos, mask) = f.area("rot");
        return Numbers(
            pos,
            mask,
            if mask == 1 {
                &[90, 270]
            } else {
                &[0, 90, 180, 270]
            },
        );
    }
    if m == "SHLL" {
        return Numbers(f.pos("size"), 3, &[8, 16, 32]);
    }
    let k = match key(t) {
        "imm420" => "index",
        "imm_cbr" | "imm_cflt" | "simm_cflt" | "imm_tindex" | "CRm_op2" | "imm_0_63" => "imm",
        "cflt_reason" => "reason",
        "imm" if f.group == "extendedhints" => "imm16",
        n => n,
    };

    let w = f
        .bindings
        .get(k)
        .map(|_| f.bound(k))
        .unwrap_or_else(|| panic!("{} {t}: missing #{k}", f.name));
    if k == "fbits" || matches!(g, "mortlach_multi2_qrshr" | "sve_intx_multi_shift_narrow") {
        return Fraction(w.clone(), 1 << width(&w));
    }
    if k == "uimm6" && g == "addsub_immtags" {
        return Scaled(w, 4);
    }
    if t.starts_with("simm")
        || matches!(
            g,
            "sve_int_index_ii"
                | "sve_int_index_ir"
                | "sve_int_index_ri"
                | "sve_int_scmp_vi"
                | "sve_int_arith_imm2"
                | "sve_int_arith_svl"
                | "sve_int_arith_vl"
                | "sve_int_read_vl_a"
                | "sve_int_read_svl_a"
        )
        || g == "sve_int_arith_imm1" && m.starts_with('S')
    {
        return Signed(w);
    }
    Immediate(w)
}
fn scalar(f: &Form, args: &[&str], shapes: &Shapes) -> Slot {
    let id = args[0];
    let base = id.split('_').next().unwrap();
    let r = f.position(match key(args[1]) {
        "Rn_option" => "n",
        k => k,
    });
    let field = f.bindings[base][0].name();
    let (p, mask) = f.area(field);
    let choices = (0..=mask)
        .map(|i| {
            let class = if let Some(shape) = shapes.get(id) {
                shape.values[i as usize].map(|a| Class::element(a.bytes))
            } else if base == "R" {
                Some(
                    if match field {
                        "size" => i == 3,
                        "imm5" => i & 15 == 8,
                        _ => i == 1,
                    } {
                        Class::X
                    } else {
                        Class::W
                    },
                )
            } else {
                Some(Class::element(1 << i))
            };
            let low = i.isolate_lowest_one();
            let care = match field {
                "imm5" => mask & ((low << 1).wrapping_sub(1)),
                "immh" if i != 0 => mask & !((1 << i.ilog2()) - 1),
                _ => mask,
            };
            (class, care)
        })
        .collect();
    Slot::Scalar(r, p, choices)
}
fn register(f: &Form, t: &str) -> Slot {
    use Class::*;
    let id = key(t);
    if id == "Rn_option" {
        return Slot::Reg(X, f.pos("Rn"));
    }
    let token = id.strip_prefix("fpfar_").map_or(id.to_string(), |s| {
        format!("{}{}", s[..1].to_uppercase(), &s[1..])
    });
    let base = token
        .split(['_'])
        .next()
        .unwrap()
        .split("Or")
        .next()
        .unwrap();
    let next = base.ends_with("Plus1");
    let base = base.trim_end_matches("Plus1");
    let (prefix, stack) = if let Some(s) = base.strip_suffix("WSP") {
        (s, true)
    } else if let Some(s) = base.strip_suffix("SP") {
        (s, true)
    } else {
        (base, false)
    };
    let name = if stack {
        format!(
            "{prefix}|{}",
            if prefix.starts_with('W') { "WSP" } else { "SP" }
        )
    } else {
        prefix.to_owned()
    };
    let pos = f.position(&name);
    let class = match &prefix[..1] {
        "W" => W,
        "X" => X,
        "S" => S,
        "D" => D,
        "H" => H,
        "Q" => Q,
        "B" => B,
        _ => panic!("{}: register {t}", f.name),
    };
    if next {
        Slot::Next(class, pos)
    } else if stack {
        Slot::Stack(class, pos)
    } else {
        Slot::Reg(class, pos)
    }
}
fn slot(f: &Form, e: &Encoding, ts: &[&str], shapes: &Shapes) -> Slot {
    let first = key(ts[0]);
    let g = f.group;
    let name = f.mnemonic;
    if ts
        .first()
        .is_some_and(|t| key(t).starts_with("imm") && key(t).ends_with("_offset"))
    {
        return Slot::Target;
    }
    match first {
        "cond_option" => Slot::Condition(f.bound("cond")),
        "hash" if ts == ["hash", "0", ".", "0"] => Slot::Fixed(Fixed::FloatZero),
        "hash" => immediate(f, e, ts[1]),
        "const" => immediate(f, e, ts[0]),
        "imm2_option" => Slot::Selector(Selector::BarrierNxs, f.bound("option")),
        "imm16_option" => Slot::Immediate(f.bound("imm")),
        "X16" => Slot::Fixed(Fixed::X16),
        "DSYNC" => Slot::Fixed(Fixed::Dsync),
        "CSYNC" => Slot::Fixed(Fixed::Csync),
        "pstatefield_option" => Slot::Pstate,
        "MRS_choice" => Slot::System(name.starts_with("MS")),
        "CRm_option" => Slot::Immediate(f.bound("imm")),
        "optional_barrier" => Slot::Selector(Selector::Barrier, f.wire(&["CRm"])),
        "prfop_choice" if g == "barriers" => Slot::Selector(Selector::Barrier, f.bound("option")),
        "prfop_choice" if name == "RPRFM" => Slot::Selector(
            Selector::RangePrefetch,
            vec![
                (f.pos("option") + 2, 1),
                (f.pos("option"), 1),
                (f.pos("S"), 1),
                (f.pos("Rt"), 3),
            ],
        ),
        "prfop_choice" => Slot::Selector(
            Selector::Prefetch(if g == "ldst_pos" { 0x1ffffff } else { 0xffffff }),
            f.bound("prfop"),
        ),
        "prfop" => Slot::Selector(Selector::ScalablePrefetch, f.bound("prfop")),
        "vl" => Slot::Selector(Selector::VectorCount, f.bound("vl")),
        "optional_targets" => Slot::Hint(f.pos("op2") + 1, &["Return", "Call", "Jump", "JumpCall"]),
        "priority_option" => Slot::Hint(f.pos("op2"), &["NoPriority", "Priority"]),
        "stshh_policy" => Slot::Hint(f.pos("op2"), &["Keep", "Stream"]),
        "stshstrm_option" => {
            Slot::Hint(f.pos("op2"), &["NoStoreSharedStream", "StoreSharedStream"])
        }
        k if k.starts_with("nb_") => Slot::Hint(
            (f.mask("op1") & !e.mask).trailing_zeros(),
            &["Balanced", "NotBalanced"],
        ),
        "R_option" if f.has("b5") => Slot::BitRegister(f.pos("Rt"), f.pos("b5")),
        "WmOrWZR" | "XmOrXZR" | "R_option"
            if matches!(g, "addsub_ext" | "addsub_shift" | "log_shift" | "addsub_pt") =>
        {
            Slot::Modified {
                class: if f.fixed("sf") == 1 {
                    Class::X
                } else {
                    Class::W
                },
                register: f.pos("Rm"),
                modifier: match g {
                    "addsub_ext" => f.area("option"),
                    "addsub_pt" => (0, 0),
                    _ => f.area("shift"),
                },
                amount: f.area_of("amount"),
                extended: g == "addsub_ext",
            }
        }
        "R" | "R_option" | "V_option" | "Vb_option" | "Va_option" => scalar(f, ts, shapes),
        "V" if ts.get(1).is_some_and(|s| key(s) != "Vm") => scalar(f, ts, shapes),
        "H" | "V_hv" | "S" | "D" => Slot::Reg(
            if first == "V_hv" {
                Class::H
            } else {
                Class::element(Arrangement::parse(first).unwrap().bytes)
            },
            f.position(key(ts[1])),
        ),
        "[" if matches!(g, "memcms" | "memset_go") => register(f, ts[1]),

        _ if first.starts_with("ZA")
            || first.starts_with("ZT0")
            || first == "{"
                && (ts[1].starts_with("ZA") || ts[1] == "ZT0" || ts[1] == "mask_imm8") =>
        {
            Slot::Matrix(Matrix::parse(f, ts))
        }
        _ if first == "{" || first == "M_Rm" || first.starts_with(['Z', 'V', 'P']) => {
            super::vector::parse(f, e, ts, shapes)
        }
        _ => register(f, ts[0]),
    }
}
fn groups<'a>(f: &Form<'a>) -> Vec<Vec<&'a str>> {
    let mut depth = 0;
    let mut memory = false;
    let mut groups = Vec::new();
    let mut group = vec![];
    for &v in f.args.iter().chain(
        f.suffix
            .iter()
            .filter(|&&s| !matches!(s, "." | "s_2_option" | "bt_option" | "cond_option")),
    ) {
        if v.len() > 1 && v.ends_with(']') {
            group.push(&v[..v.len() - 1]);
            group.push("]");
            depth -= 1;
            continue;
        }
        if v == "OPT_SPACE" {
            continue;
        }
        if group.is_empty() && v == "[" && !matches!(f.group, "memcms" | "memset_go") {
            memory = true
        }
        if !memory && depth == 0 && v == "COMMA" {
            groups.push(std::mem::take(&mut group));
            continue;
        }
        if v.ends_with(['[', '{']) {
            depth += 1
        }
        if v.starts_with([']', '}']) {
            depth -= 1
        }
        if !memory
            && !group.is_empty()
            && (key(v) == "optional_pattern" || v.starts_with("nb_") || key(v) == "optional_Xm")
        {
            groups.push(std::mem::take(&mut group))
        }
        group.push(v)
    }
    if !group.is_empty() {
        groups.push(group)
    }
    groups
}
pub fn parse(f: &Form, e: &Encoding, shapes: &Shapes) -> (Vec<Slot>, Option<usize>) {
    if matches!(f.group, "systeminstrs" | "syspairinstrs") {
        let r = Slot::Reg(Class::X, f.pos("Rt"));
        return (
            match f.mnemonic {
                "SYS" => vec![Slot::SysOp, r],
                "SYSL" => vec![r, Slot::SysOp],
                "SYSP" => vec![Slot::SysOp, r, Slot::Next(Class::X, f.pos("Rt"))],
                _ => unreachable!(),
            },
            None,
        );
    }
    let mut tied = None;
    let mut slots = vec![];
    if f.suffix.contains(&"cond_option") {
        slots.push(Slot::Condition(f.bound("cond")))
    }
    for t in groups(f) {
        match key(t[0]) {
            "MSL" => continue,
            "optional_pattern" => {
                slots.push(Slot::Selector(Selector::Pattern, f.bound("pattern")));
                if f.has("imm4") {
                    slots.push(Slot::Biased(f.bound("imm")))
                }
            }
            "optional_Xm" => slots.push(Slot::Reg(Class::X, f.position("Xm"))),
            _ => {
                let s = if t[0] == "[" && !matches!(f.group, "memcms" | "memset_go") {
                    let count = match slots.first() {
                        Some(Slot::List(list)) => list.count,
                        _ => 1,
                    };
                    Slot::Memory(Address::parse(f, e, &t, shapes, count))
                } else {
                    slot(f, e, &t, shapes)
                };
                if !matches!(s, Slot::Vector(_) | Slot::List(_) | Slot::Scalar(..))
                    || slots.first() != Some(&s)
                {
                    slots.push(s)
                } else {
                    assert!(tied.replace(slots.len()).is_none())
                }
            }
        }
    }
    (slots, tied)
}
