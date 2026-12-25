use crate::a32_slots::{Slot, Writeback};
use crate::model::{Form, Isa, Part};
use crate::{a32_slots as slots, a32_vector as vector};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
pub type Row<'a> = crate::model::Row<'a, Slot>;
pub fn rows<'a>(forms: &'a [Form], rules: &Value) -> Vec<Row<'a>> {
    let mut rows = vec![];
    for f in forms.iter().filter(|f| f.isa != Isa::A64) {
        let mut e = f.encoding.clone();
        f.condition(f.condition, &mut e.excluded);
        let group = f.group;
        let original = f.name.to_ascii_uppercase();
        let arm = f.isa == Isa::A32;
        let mut variants = vec![];

        let pc = || f.mask("Rn");
        let cp = matches!(group, "ldstcp" | "cp_ldst");
        let fp = matches!(group, "ldstsimdfp" | "simdfp_ldst");
        if fp && f.suffix.contains(&"16") {
            e.element("16")
        }
        let literal = f.bindings.contains_key("label");
        if arm && matches!(e.mnemonic.as_str(), "BKPT" | "HLT" | "HVC" | "VJCVT") {
            e.should |= 15 << 28;
            e.default |= 14 << 28;
        }
        if group == "cps" && f.has("imod") && e.mnemonic != "SETEND" {
            if f.read(&e, "imod") == 0 {
                e.should |= 7 << f.pos("F")
            }
            if f.read(&e, "M") == 0 {
                e.should |= f.mask("mode")
            }
        }
        if group == "blx" {
            f.set(&mut e, "H", 0)
        }
        if cp && slots::writeback(f, &e) != Writeback::None {
            e.excluded.retain(|x| *x != (pc(), pc()));
        }
        if cp && literal {
            let mut option = e.clone();
            f.set(&mut option, "P", 0);
            f.set(&mut option, "U", 1);
            f.set(&mut option, "W", 0);
            f.set(&mut e, "P", 1);
            f.set(&mut e, "W", 0);
            variants.push((format!("{}_UNIND", original), option));
        } else if literal && matches!(group, "ldstximm" | "ldstimm" | "lddlit") {
            e.should |= f.mask("P") | f.mask("W");
            e.default |= f.mask("P");
        } else if arm
            && ((fp && (e.mnemonic.starts_with("VSTR") || f.mask("W") & e.mask == 0))
                || (cp && e.mnemonic == "STC" && slots::writeback(f, &e) == Writeback::None)
                || (group == "preload_imm" && e.mnemonic == "PLI"))
        {
            let mask = if fp && f.mask("W") & e.mask == 0 {
                pc() | f.mask("W")
            } else {
                pc()
            };
            let mut lit = e.clone();
            lit.fix(mask, pc());
            let name = if e.mnemonic == "PLI" {
                original.replace("_I_", "_L_")
            } else {
                original.replacen('_', "_L_", 1)
            };
            variants.push((name, lit));
            e.excluded.push((mask, pc()));
        }
        if group == "ldstm" && f.suffix.iter().any(|x| x.starts_with("amode")) {
            for (mode, suffix) in ["DA", "", "DB", "IB"].iter().enumerate() {
                let mut v = e.clone();
                v.fix(3 << 23, (mode as u32) << 23);
                v.mnemonic.push_str(suffix);
                variants.push((original.replacen(&e.mnemonic, &v.mnemonic, 1), v));
            }
        } else if !fp && (f.has("Vd") || f.has("Vm") || f.has("Vn")) {
            let projected = vector::project(rules, f, &e);
            let many = projected.len() > 1;
            assert!(!projected.is_empty(), "{}", original);
            for v in projected {
                let mut name = original.clone();
                if many {
                    name.push('_');
                    name.push_str(v.mnemonic[e.mnemonic.len()..].trim_start_matches('_'))
                }
                variants.push((name, v))
            }
        } else {
            variants.push((original.clone(), e))
        }
        for (name, mut v) in variants {
            let slots = slots::operands(f, &mut v);
            v.excluded.retain_mut(|(mask, value)| {
                if (v.value ^ *value) & v.mask & *mask != 0 {
                    return false;
                }
                *mask &= !v.mask;
                *value &= *mask;
                true
            });
            assert!(
                v.excluded.iter().all(|&(m, _)| m & !v.mask != 0),
                "excluded {name}"
            );
            rows.push(Row {
                form: f,
                name,
                encoding: v,
                slots,
            });
        }
    }
    let mut names = HashSet::new();
    for row in &rows {
        assert!(names.insert(&row.name), "duplicate {}", row.name)
    }
    rows
}

pub fn identify(rows: &[Row]) -> String {
    let mut out =
        "pub(super) fn identify(encoding:Encoding,word:u32)->Option<Code>{match encoding{"
            .to_owned();
    for (kind, isa, width) in [
        ("Arm", Isa::A32, 32),
        ("Narrow", Isa::T32, 16),
        ("Wide", Isa::T32, 32),
    ] {
        let mut selected: Vec<_> = rows
            .iter()
            .filter(|r| r.form.isa == isa && r.form.width == width)
            .collect();
        selected.sort_by_key(|r| std::cmp::Reverse(r.mask.count_ones()));
        out.push_str(&format!("Encoding::{kind}=>{{"));
        if isa == Isa::A32 {
            let (a, b): (Vec<_>, Vec<_>) = selected.into_iter().partition(|r| r.value >> 28 == 15);
            out.push_str("if word>>28==15{");
            dispatch(&a, 15 << 28, true, &mut out);
            out.push_str("}else{");
            dispatch(&b, 0, true, &mut out);
            out.push('}');
        } else {
            dispatch(&selected, 0, false, &mut out)
        }
        out.push_str("},");
    }
    out.push_str("}}");
    out
}
fn dispatch(rows: &[&Row], held: u32, arm: bool, out: &mut String) {
    let common = rows.iter().fold(!held, |m, r| m & r.mask);
    let mut groups = BTreeMap::<u32, Vec<&Row>>::new();
    for r in rows {
        groups.entry(r.value & common).or_default().push(r)
    }
    if groups.len() > 1 {
        out.push_str(&format!("match word&{common:#x}{{"));
        for (bits, g) in groups {
            out.push_str(&format!("{bits:#x}=>{{"));
            dispatch(&g, held | common, arm, out);
            out.push_str("},");
        }
        out.push_str("_=>None}");
        return;
    }
    for r in rows {
        let mask = r.mask & !held;
        let mut tests = vec![];
        if mask != 0 {
            tests.push(format!("word&{mask:#x}=={:#x}", r.value & mask))
        }
        for &(m, v) in &r.excluded {
            if !arm || (m, v) != (15 << 28, 15 << 28) {
                tests.push(format!("word&{m:#x}!={v:#x}"))
            }
        }
        let target = format!("Some(Code::{})", r.name);
        if tests.is_empty() {
            out.push_str(&target);
            return;
        }
        out.push_str(&format!("if {}{{return {target};}}", tests.join("&&")));
    }
    out.push_str("None")
}
use crate::output::{enumeration, intern};
use std::{collections::BTreeSet, fmt::Write};

#[derive(Debug, PartialEq, Eq)]
pub enum Binding {
    Pair,
    Repeated,
    Singles,
    Direct,
    First,
    OptionalPair,
    IntegerConversion,
    Commutative,
    Optional,
}
pub fn binding(r: &Row) -> Binding {
    use Binding::*;
    let m = r.mnemonic.as_str();
    let g = r.form.group;
    let has = |k: &str| r.form.fields.contains_key(k);
    let optional = r.form.syntax.iter().any(|s| {
        ["rm_choice", "rd_choice", "d_vd_choice", "vd_d_choice"]
            .contains(&s.split("__").next().unwrap())
    });
    match r.form.operation {
        "VCVT_is" => IntegerConversion,
        "VCVT_xv" => Repeated,
        _ if has("cmode") && optional => First,
        _ if r.form.bindings.contains_key("Sm1") => Singles,
        _ if matches!(g, "ldstximm" | "ldstxreg" | "ldst_excl") && m.ends_with('D') => Pair,
        _ if has("Rt2") && g.starts_with("ld") && m.ends_with('D') => OptionalPair,
        _ if has("Rdn") || r.form.syntax.contains(&"sp_choice") => {
            if has("Rm") && matches!(m, "ADD" | "AND" | "ADC" | "EOR" | "ORR") {
                Commutative
            } else {
                First
            }
        }
        _ if has("Rdm") => {
            if has("Rs") && !has("DM") {
                First
            } else {
                Commutative
            }
        }
        _ if optional || g == "addsub16_3l" => Optional,
        _ => Direct,
    }
}
fn alias(r: &Row) -> &'static str {
    match (r.form.group, r.mnemonic.as_str()) {
        ("cp_ldst" | "ldstcp", _) => "CoprocessorMemory",
        ("cp_mov32" | "cp_mov64" | "movcpgp32" | "movcpgp64", _) => "Coprocessor",
        (_, "VLDM" | "VSTMDB") if r.mask & r.form.mask("Rn") == 0 => "VectorStack",
        (_, "LDM" | "STMDB") if !r.form.syntax.contains(&"^") => "Stack",
        (_, "LDR" | "STR")
            if !r.form.bindings.contains_key("label")
                && !r.form.fields.contains_key("Rm")
                && r.form.fields.contains_key("P")
                && r.form.fields.contains_key("W")
                && (r.form.read(r, "P") == 0 && r.mnemonic == "LDR"
                    || r.form.read(r, "P") == 1
                        && r.form.read(r, "W") == 1
                        && r.mnemonic == "STR") =>
        {
            "Single"
        }
        (_, "VORR") => "Move",
        (_, "MUL") if r.form.width == 16 => "Multiply",
        _ => match binding(r) {
            Binding::Pair => "Pair",
            Binding::Repeated => "Repeated",
            Binding::Singles => "Singles",
            _ => "Direct",
        },
    }
}
fn layout(rows: &[Row], out: &mut String) {
    let (shapes, index) = intern(rows.iter().map(|r| &r.slots));
    let (slots, fields) = intern(shapes.iter().flat_map(|s| s.iter()));
    let mut offsets = vec![0];
    for shape in shapes {
        offsets.push(offsets.last().unwrap() + shape.len());
    }
    writeln!(out,"use super::operand::{{Alias,Field,Layout}};pub(super) static SLOTS:[Slot;{}]=[{}];pub(super) static FIELDS:[Field;{}]=[{}];pub(super) static LAYOUTS:[Layout;{}]=[",slots.len(),slots.iter().map(|s|s.to_string()).collect::<Vec<_>>().join(","),fields.len(),fields.iter().map(|x|format!("Field({x})")).collect::<Vec<_>>().join(","),index.len()).unwrap();
    for (r, id) in rows.iter().zip(index) {
        writeln!(
            out,
            "Layout::new({},{},Alias::{}),",
            offsets[id],
            r.slots.len(),
            alias(r)
        )
        .unwrap();
    }
    writeln!(
        out,
        "];pub(super) static READERS:[fn(&Instruction)->Operand;{}]=[{}];",
        slots.len(),
        (0..slots.len())
            .map(|i| format!("Field::extract::<{i}>"))
            .collect::<Vec<_>>()
            .join(",")
    )
    .unwrap();
}
#[derive(Debug)]
pub enum Predicate {
    It,
    Always,
    Field(u8),
}
impl std::fmt::Display for Predicate {
    fn fmt(&self, o: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Field(pos) => write!(o, "Field({pos})"),
            _ => write!(o, "{self:?}"),
        }
    }
}
pub fn predicate(r: &Row) -> Predicate {
    let m = r.form.mnemonic;
    if r.form.isa == Isa::A32 {
        return if r.mask >> 28 == 0 && r.should >> 28 == 0 {
            Predicate::Field(28)
        } else {
            Predicate::Always
        };
    }
    if matches!(r.form.group, "bcond" | "bcond16") {
        return Predicate::Field(r.form.fields["cond"].start);
    }
    if r.form
        .syntax
        .iter()
        .any(|s| s.to_ascii_lowercase().starts_with("al_option"))
        || r.crypto()
        || m.starts_with("CRC32")
        || matches!(m, "SB" | "VMOVX" | "VINS")
    {
        Predicate::It
    } else {
        Predicate::Always
    }
}
pub fn relative(r: &Row) -> Option<String> {
    if !r.slots.contains(&Slot::Target) {
        return None;
    }
    let mut keys: Vec<&str> = r
        .form
        .bindings
        .get("label")
        .into_iter()
        .flatten()
        .map(Part::name)
        .collect();
    let m = r.mnemonic.as_str();
    let arm = r.form.isa == Isa::A32;
    let mut invert = 0;
    if let Some(parts) = r.form.bindings.get("label") {
        for part in parts {
            if let Part::InvertedXor(field, sign) = part {
                assert_eq!(*sign, "S");
                invert |= r.form.mask(field);
            }
        }
    }
    let (kind, shift, align) = match m {
        "B" | "BL" | "BLX" => {
            if !arm && matches!(r.form.group, "blx" | "bl" | "b") && m == "BLX" {
                keys.extend(["imm10H", "imm10L"])
            }
            let aligned = if arm { m == "BL" } else { m == "BLX" };
            (
                "Signed".into(),
                if arm && m != "BLX" || aligned { 2 } else { 1 },
                aligned,
            )
        }
        "CBZ" | "CBNZ" => ("Unsigned".into(), 1, false),
        "ADR" if arm => (
            (if r.value & 0x400000 == 0 {
                "AddRotated"
            } else {
                "SubRotated"
            })
            .into(),
            0,
            true,
        ),
        _ if r.form.width == 16 => ("Add".into(), 2, true),
        "ADR" => (
            (if r.value & 0x800000 == 0 {
                "Add"
            } else {
                "Sub"
            })
            .into(),
            0,
            true,
        ),
        _ => {
            let align = !m.starts_with("ST")
                && !m.starts_with("VST")
                && !m.starts_with("FST")
                && !m.contains("LDM");
            if matches!(r.slots.as_slice(), [Slot::Target, Slot::Imm(..)])
                || m.contains("STM")
                || m.contains("LDM")
            {
                keys.clear();
                ("Add".into(), 0, align)
            } else {
                if keys.is_empty() {
                    keys.push(if r.form.fields.contains_key("imm12") {
                        "imm12"
                    } else {
                        "imm8"
                    })
                }
                let shift = if matches!(r.form.group, "ldstsimdfp" | "simdfp_ldst")
                    && r.form.read(r, "size") == 1
                {
                    1
                } else if r.form.fields.contains_key("imm8") {
                    2
                } else {
                    0
                };
                (
                    format!("Literal({})", r.form.fields["U"].start),
                    shift,
                    align,
                )
            }
        }
    };
    let wire = keys
        .iter()
        .map(|k| r.form.fields[*k].span())
        .collect::<Vec<_>>()
        .join(",");
    Some(format!(
        "Relative{{wire:&[{wire}],shift:{shift},kind:OffsetKind::{kind},invert:{invert},align:{align}}}"
    ))
}
pub fn expansion(r: &Row) -> Option<String> {
    if !r.slots.contains(&Slot::Modified) {
        return None;
    }
    if let Some(c) = r.form.fields.get("cmode") {
        let count = r.value >> c.start & 15;
        return Some(format!(
            "Expansion::Vector{{high:{},cmode:{}}}",
            r.form.fields["i"].start,
            if count < 8 {
                0
            } else if count < 12 {
                8
            } else {
                12
            }
        ));
    }
    Some(
        if r.form.isa == Isa::A32 {
            "Expansion::Arm"
        } else {
            "Expansion::Thumb"
        }
        .into(),
    )
}
fn braces(rows: &[Row]) -> String {
    let mut positions = [BTreeSet::from(["VPUSH", "VPOP"]), BTreeSet::new()];
    let mut structures = BTreeSet::new();
    for r in rows {
        for (i, s) in r.slots.iter().enumerate() {
            if matches!(s, Slot::Structure(..)) {
                structures.insert(r.mnemonic.as_str());
            }
            if matches!(
                s,
                Slot::Registers(_) | Slot::Vectors(..) | Slot::StackList(_) | Slot::Structure(..)
            ) {
                positions[i].insert(&r.mnemonic);
            }
        }
    }
    let mut out = String::from(
        "#[cfg(feature=\"alloc\")]#[doc(hidden)]#[macro_export]macro_rules! __aarch32_braces{",
    );
    let mut patterns = Vec::new();
    for (i, set) in positions.iter().enumerate() {
        let prefix = if i == 0 { "[]" } else { "[$first:tt]" };
        write!(out, "({prefix} (").unwrap();
        for base in set
            .iter()
            .map(|s| s.split('_').next().unwrap())
            .collect::<BTreeSet<_>>()
        {
            for suffix in " eq ne cs hs cc lo mi pl vs vc hi ls ge lt gt le al nv".split(' ') {
                let text = format!("{base}{suffix}");
                write!(
                    out,
                    "$({})?$({})?",
                    text.to_ascii_lowercase(),
                    text.to_ascii_uppercase()
                )
                .unwrap()
            }
        }
        out.push_str(") $request:expr, $args:tt)=>{$crate::aarch32!(@list $args)};");
        patterns.push(format!(
            "(Self::{},{i})",
            set.iter().copied().collect::<Vec<_>>().join("|Self::")
        ));
    }
    out.push_str("($pos:tt $op:tt $request:expr, $args:tt)=>{$crate::aarch32!(@value $request,$pos $args)};}");
    write!(out,"#[cfg(feature=\"alloc\")]impl Mnemonic{{#[doc(hidden)]pub const fn list_at(self,index:usize)->bool{{matches!((self,index),{})}} pub(super)const fn structure(self)->bool{{matches!(self,Self::{})}}}}",patterns.join("|"),structures.into_iter().collect::<Vec<_>>().join("|Self::")).unwrap();
    out
}
pub fn generate(rows: &[Row]) -> String {
    let mut out = String::from("use super::*;");
    out += &braces(rows);
    let (mnemonics, aliases) = crate::alias_gen::a32(rows);
    out += &enumeration(
        "Code",
        &rows.iter().map(|r| r.name.clone()).collect::<Vec<_>>(),
        true,
    );
    out += &enumeration("Mnemonic", &mnemonics, true);
    let regs = [("S", 32), ("D", 32), ("Q", 16)]
        .into_iter()
        .flat_map(|(class, n)| (0..n).map(move |i| format!("{class}{i}")))
        .collect::<Vec<_>>();
    out += &enumeration("VReg", &regs, true);
    layout(rows, &mut out);
    out += &aliases;
    out += &identify(rows);
    out + &crate::a32::generate(rows)
}
