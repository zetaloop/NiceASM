use crate::model::{Encoding, Form};

pub fn constrain(f: &Form, e: &mut Encoding) {
    let g = f.group;
    let m = f.mnemonic;
    f.condition(f.condition, &mut e.excluded);
    let mut allow = |field: &str, accept: fn(u32) -> bool| e.allow(&f.wire(&[field]), accept);
    match g {
        "addsub_shift" | "log_shift" if f.fixed("sf") == 0 => allow("imm6", |n| n < 32),
        "bitfield" if f.fixed("sf") == 0 => {
            allow("immr", |n| n < 32);
            allow("imms", |n| n < 32)
        }
        "float2fix" if f.fixed("sf") == 0 => allow("scale", |n| n >= 32),
        "memcms" | "memset_go" => f.set(e, "sz", 0),
        "addsub_ext" => allow("imm3", |n| n <= 4),
        "ldst_regoff" if f.bindings.contains_key("extend") => allow("option", |n| n & 2 != 0),
        "memop" if m.contains("64B") => allow("Rt", |n| n % 2 == 0 && n < 24),
        "memop_128" => {
            allow("Rt", |n| n != 31);
            allow("Rt2", |n| n != 31)
        }
        "syspairinstrs" => allow("Rt", |n| n % 2 == 0 || n == 31),
        "asisdlsep" | "asisdlsop" if f.bindings.contains_key("Xm") => allow("Rm", |n| n != 31),
        "asimdelem" | "asimdsame2" if matches!(m, "SDOT" | "UDOT") => f.set(e, "size", 2),
        "asimdext" => e.allow(&f.wire(&["Q", "imm4"]), |n| !(8..16).contains(&n)),
        _ if f.has("size")
            && f.selected(e, "size").is_none()
            && (matches!(
                g,
                "sve_intx_histseg"
                    | "sve_intx_pred_arith_unary"
                    | "sve_int_perm_rev"
                    | "sve_int_un_pred_arit_0"
            ) || g.starts_with("mortlach_expand_")) =>
        {
            if let Some(arr) = f
                .args
                .iter()
                .find_map(|s| crate::model::Arrangement::parse(s.strip_prefix('.')?))
            {
                f.set(e, "size", arr.bytes.ilog2())
            }
        }
        _ => (),
    }
    for (key, parts) in &f.bindings {
        if key.starts_with(['X', 'W']) && (key.ends_with("+1)") || key.ends_with("+1")) {
            let field = parts[0].name();
            e.fix(1 << f.pos(field), 0)
        }
    }
    if g == "addsub_shift" {
        e.excluded.push((f.mask("shift"), f.mask("shift")))
    }
    if f.has("tszh") && f.has("tszl") {
        let w = f.wire(&["tszh", "tszl"]);
        e.allow(&w, |n| {
            if g == "sve_intx_extract_narrow" {
                n.is_power_of_two()
            } else {
                n != 0
            }
        })
    } else if f.has("tsz") {
        e.allow(&f.wire(&["tsz"]), |n| n != 0)
    }
    if f.has("tsize") && f.has("imm3") || g == "mortlach_multi4_qrshr" && f.has("tsize") {
        e.allow(&f.wire(&["tsize"]), |n| n != 0)
    }
    if f.has("sh") && f.bindings.contains_key("T") && f.has("size") {
        e.allow(&f.wire(&["size", "sh"]), |n| n != 1)
    }
    if matches!(g, "asimdelem" | "asisdelem")
        && f.bindings.contains_key("Ts")
        && f.has("sz")
        && f.has("L")
    {
        e.allow(&f.wire(&["sz", "L"]), |i| i != 3)
    }
    if g == "asimdelem" && m == "FCMLA" {
        e.allow(&f.wire(&["size", "L"]), |i| i != 5);
        e.allow(&f.wire(&["Q", "size", "H"]), |i| i != 3)
    }
    if f.has("imm13") && f.bindings.contains_key("T") {
        let p = f.pos("imm13");
        e.excluded.push((0x103e << p, 0x3e << p))
    }
    e.excluded
        .retain(|&(mask, bits)| (bits ^ e.value) & mask & e.mask == 0);
    e.excluded.sort_unstable();
    e.excluded.dedup();
}

use super::encoding::Code;
use crate::output::{Arms, dispatch, groups};
use std::{borrow::Cow, fmt::Write};

fn unpredictable(f: &Form) -> Option<String> {
    let mut tests = Vec::new();
    let reg = |k: &str| {
        let p = f.pos(k);
        if p == 0 {
            "(bits&31)".to_string()
        } else {
            format!("(bits>>{p}&31)")
        }
    };
    let mut distinct = |a: &str, b: &str| tests.push(format!("{}=={}", reg(a), reg(b)));
    let load = f.mnemonic.starts_with("LD");
    match f.group {
        "systeminstrs" | "syspairinstrs" => {
            return Some("super::SysOp::unpredictable(bits)".into());
        }
        "memcms" | "memset_go" => {
            if f.bindings.contains_key("Xs") {
                distinct("Rs", "Rn");
                distinct("Rs", "Rd")
            }
            distinct("Rd", "Rn");
            for field in ["Rd", "Rn", "Rs"] {
                if field != "Rs" || f.mnemonic.starts_with("CPY") {
                    tests.push(format!("{}==31", reg(field)))
                }
            }
        }
        "memop_128" => distinct("Rt", "Rt2"),
        "ldstexclp" | "ldstexclr" | "ldstexclr_unpriv" if !load => {
            distinct("Rs", "Rt");
            if f.has("Rt2") && f.fields["Rt2"].value.is_none() {
                distinct("Rs", "Rt2")
            }
            tests.push(format!("{}=={}&&{}!=31", reg("Rs"), reg("Rn"), reg("Rn")))
        }
        "ldstexclp" | "ldstpair_off" | "ldstpair_pre" | "ldstpair_post" | "ldstnapair_offs"
        | "ldiappstilp" | "ldapstl_writeback" | "ldst_immpost" | "ldst_immpre" | "ldst_pac" => {
            let pair = f.has("Rt2");
            if pair && load {
                distinct("Rt", "Rt2")
            }
            if f.mnemonic != "STGP"
                && f.args.last() != Some(&"]")
                && f.bindings
                    .keys()
                    .any(|k| k.starts_with("Xt") || k.starts_with("Wt"))
            {
                let base = reg("Rn");
                let mut terms = vec![format!("{}=={base}", reg("Rt"))];
                if pair {
                    terms.push(format!("{}=={base}", reg("Rt2")))
                }
                tests.push(format!("({})&&{base}!=31", terms.join("||")))
            }
        }
        _ => (),
    }
    (!tests.is_empty()).then(|| tests.join("||"))
}
#[derive(Clone, Copy)]
enum Original {
    Fixed(u32),
    Rotation(u32),
    Destination(u32),
    Source(u32, u32),
}
impl Original {
    fn mask(self, word: &str, check: bool) -> String {
        match self {
            Self::Fixed(n) => format!("{n:#x}"),
            Self::Rotation(p) => format!(
                "super::immediate::unused_rotation({word},{p}){}",
                if check { "?" } else { ".unwrap()" }
            ),
            Self::Destination(p) => {
                format!("(31&!(((({word}>>{p})&15).isolate_lowest_one()<<1)-1))<<{p}")
            }
            Self::Source(p, index) => {
                format!("((({word}>>{p})&15).isolate_lowest_one()-1)<<{index}")
            }
        }
    }
}
fn original(r: &Code) -> [Option<Original>; 6] {
    let f = r.form;
    let mut parts = [None; 6];
    if f.group == "ldst_regoff"
        && f.fixed("size") == 0
        && (f.read(r, "opc") < 2 || f.mnemonic == "LDRSB")
    {
        parts[0] = Some(Original::Fixed(f.mask("S")))
    }
    parts[1] = match f.group {
        "log_imm" => Some(Original::Rotation(f.pos("imms"))),
        "sve_int_log_imm" | "sve_int_dup_mask_imm" => Some(Original::Rotation(f.pos("imm13"))),
        _ => None,
    };
    if r.should != r.default {
        parts[2] = Some(Original::Fixed(r.should & !r.default))
    }
    if r.default != 0 {
        parts[3] = Some(Original::Fixed(r.default))
    }
    if f.group == "asimdins" {
        if f.mnemonic == "INS" && f.has("imm4") && f.fields["imm4"].value.is_none() {
            parts[4] = Some(Original::Source(f.pos("imm5"), f.pos("imm4")))
        }
        if f.mnemonic == "DUP" && !f.bindings.contains_key("index") {
            parts[5] = Some(Original::Destination(f.pos("imm5")))
        }
    }
    parts
}
fn result(r: &Code) -> String {
    let mut word = if r.form.group == "pstate" && r.form.mnemonic == "MSR" {
        "{super::PstateField::read(word)?;word}"
    } else {
        "word"
    }
    .to_owned();
    for (i, part) in original(r).into_iter().enumerate() {
        if let Some(mask) = part {
            let expr = mask.mask("word", true);
            if i == 3 {
                write!(word, "|{expr}").unwrap()
            } else {
                write!(word, "&!({expr})").unwrap()
            }
        }
    }
    format!("Some((Code::{},{word}))", r.name)
}

// Split on the first differing bit so the alternatives are disjoint.
fn expand<'a>(mut row: Code<'a>, out: &mut Vec<Cow<'a, Code<'a>>>) {
    while let Some((mask, value)) = row.encoding.excluded.pop() {
        if (value ^ row.value) & row.mask & mask != 0 {
            continue;
        }
        while mask & !row.mask != 0 {
            let bit = (mask & !row.mask).isolate_highest_one();
            let mut other = row.clone();
            other.encoding.fix(bit, bit & !value);
            expand(other, out);
            row.encoding.fix(bit, bit & value);
        }
        return;
    }
    out.push(Cow::Owned(row))
}

pub fn generate(codes: &[Code]) -> String {
    let mut out = String::new();
    let mut rows: Vec<_> = codes.iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.mask.count_ones()));
    let hints: Vec<_> = rows
        .iter()
        .copied()
        .filter(|r| r.form.group == "hints")
        .collect();
    out.push_str("const fn id_hints(word:u32)->Option<(Code,u32)>{");
    dispatch(&hints, 0, false, &mut out, &result);
    out.push('}');
    let mut accepts = Arms::default();
    let mut originals = Arms::default();
    let mut deviates = Arms::default();
    let mut unpredictable_arms = Arms::default();
    for r in &rows {
        if r.form.mnemonic == "HINT" {
            accepts.add(
                &r.name,
                "matches!(id_hints(bits),Some((c,_)) if c.0==code.0)",
            )
        } else if !r.excluded.is_empty() {
            accepts.add(
                &r.name,
                r.excluded
                    .iter()
                    .map(|(m, v)| format!("bits&{m:#x}!={v:#x}"))
                    .collect::<Vec<_>>()
                    .join("&&"),
            )
        }
        let fields = original(r);
        if fields.iter().any(Option::is_some) {
            let fields = fields.map(|v| v.map_or_else(|| "0".into(), |m| m.mask("bits", false)));
            originals.add(&r.name, format!("[{}]", fields.join(",")))
        }
        if r.should != 0 {
            deviates.add(&r.name, format!("bits&{:#x}!={:#x}", r.should, r.default))
        }
        if let Some(test) = unpredictable(r.form) {
            unpredictable_arms.add(&r.name, test)
        }
    }
    for (sig, arms, default) in [
        (
            "const fn accepts(code:Code,bits:u32)->bool",
            accepts,
            "true",
        ),
        (
            "fn original_bits(code:Code,bits:u32)->[u32;6]",
            originals,
            "[0;6]",
        ),
        ("fn deviates(code:Code,bits:u32)->bool", deviates, "false"),
        (
            "fn unpredictable(code:Code,bits:u32)->bool",
            unpredictable_arms,
            "false",
        ),
    ] {
        write!(
            out,
            "pub(super) {sig}{{match code{{{}_=>{default}}}}}",
            arms.emit("Code")
        )
        .unwrap()
    }
    out.push_str("pub(super)fn identify(word:u32)->Option<(Code,u32)>{");
    // Only overlapping exclusions benefit from sharing their tests in the tree.
    let mut patterns = vec![];
    for row in rows {
        let mut seen = 0;
        if row.excluded.iter().any(|&(mask, _)| {
            let common = seen & mask;
            seen |= mask;
            common != 0
        }) {
            expand(row.clone(), &mut patterns)
        } else {
            patterns.push(Cow::Borrowed(row))
        }
    }
    let mut functions = String::new();
    // The top ten bits include the load/store addressing modes and SIMD element sizes.
    const SHIFT: u32 = 32 - 10;
    write!(out, "match word>>{SHIFT}{{").unwrap();
    let mut pending = vec![patterns.iter().map(Cow::as_ref).collect::<Vec<_>>()];
    while let Some(rows) = pending.pop() {
        let (mut mask, parts) = groups(&rows, (1 << SHIFT) - 1);
        // A pair such as B/BL can share one jump target and select the code locally.
        if rows.len() > 2 && parts.len() > 1 {
            pending.extend(parts.into_values().rev());
            continue;
        }
        if let [a, b] = rows.as_slice() {
            mask &= !(a.value ^ b.value);
        }
        let value = rows[0].value & mask;
        let name = format!("decode_{value:x}");
        // Range patterns send unrelated prefixes through a second decision tree.
        for prefix in 0..=u32::MAX >> SHIFT {
            if prefix << SHIFT & mask == value {
                write!(out, "{prefix:#x}=>{name}(word),").unwrap()
            }
        }
        write!(functions, "fn {name}(word:u32)->Option<(Code,u32)>{{").unwrap();
        dispatch(&rows, mask, false, &mut functions, &result);
        functions.push('}')
    }
    out + "_=>None}}" + &functions
}
