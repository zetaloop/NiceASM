use crate::a32_slots::Slot;
use crate::model::{Encoding, Form, Wire};
fn ones(n: u32) -> u32 {
    (1 << n) - 1
}
use serde_json::Value;

pub(super) fn project(doc: &Value, f: &Form, e: &Encoding) -> Vec<Encoding> {
    let mut v = e.clone();
    for arg in &f.args {
        if let Some(k) = arg.strip_prefix('Q') {
            v.fix(1 << f.pos(&format!("V{k}")), 0)
        }
    }
    if f.has("opc1") && f.has("opc2") && f.has("Rt") || e.mnemonic == "VDUP" {
        return elements(f, &v);
    }
    if f.has("imm6") && v.mnemonic != "VCVT" {
        return shifts(f, &v);
    }
    if f.has("Q") && f.mask("Q") & e.mask == 0 && !f.suffix.contains(&"bt_option") {
        let sha = v.mnemonic.starts_with("SHA");
        f.set(&mut v, "Q", u32::from(sha))
    }
    if v.mnemonic == "VEXT" && f.read(&v, "Q") == 0 {
        v.fix(8 << f.pos("imm4"), 0)
    }
    if matches!(f.group, "simd2reg_misc" | "simd_2r_misc") && f.mask("size") & v.mask == 0 {
        match v.mnemonic.as_str() {
            "VCVT" if !f.suffix.contains(&"dt1_option") => f.set(&mut v, "size", 1),
            "VMVN" | "VCNT" => f.set(&mut v, "size", 0),
            "SHA1H" | "SHA1SU1" | "SHA256SU0" => f.set(&mut v, "size", 2),
            _ => {}
        }
    }
    if v.mnemonic == "VSHLL" {
        return (0..3)
            .map(|size| {
                let mut x = v.clone();
                f.set(&mut x, "size", size);
                x.element(&format!("I{}", 8 << size));
                x
            })
            .collect();
    }
    let mut out = vec![v];
    let mut dotted = false;
    for &token in &f.suffix {
        if token == "DOT" {
            dotted = true;
            continue;
        }
        if token == "bt_option" {
            out = out
                .into_iter()
                .flat_map(|x| {
                    ['B', 'T'].into_iter().enumerate().map(move |(i, c)| {
                        let mut y = x.clone();
                        f.set(&mut y, f.bindings["bt"][0].name(), i as u32);
                        y.mnemonic.push(c);
                        y
                    })
                })
                .collect();
            continue;
        }
        if !std::mem::take(&mut dotted) {
            continue;
        }
        if token
            .bytes()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        {
            for x in &mut out {
                x.element(token)
            }
            continue;
        }
        let rules = doc;
        let choices = rules[token]["choices"].as_array().map_or_else(
            || vec![token],
            |list| {
                list.iter()
                    .map(|a| a["symbols"][0]["rule_id"].as_str().unwrap())
                    .collect()
            },
        );
        let mut next = vec![];
        for id in choices {
            let label = rules[id]["symbols"]["symbols"][0]["value"]
                .as_str()
                .unwrap();
            // Choice identifiers give bit patterns in architectural field order, then the spelling.
            let mut pieces = id.split("__").next().unwrap().split('_');
            let key = pieces.next().unwrap();
            let mut bits = pieces.collect::<Vec<_>>();
            assert_eq!(bits.pop(), Some(label));
            let parts = &f.bindings[key];
            if parts.len() == 1 && bits.len() > 1 {
                let pattern = bits.concat();
                let mut x = out.clone();
                for c in &mut x {
                    c.pattern(f.pos(parts[0].name()), &pattern);
                    c.element(label)
                }
                next.extend(x);
                continue;
            }
            assert_eq!(parts.len(), bits.len(), "{}: {id}", f.name);
            let mut choice = Encoding {
                mask: 0,
                value: 0,
                ..e.clone()
            };
            for (part, pattern) in parts.iter().zip(bits) {
                let k = part.name();
                let field = f.fields[k];
                assert!(
                    pattern.len() <= field.width as usize,
                    "{}: {id} {k}",
                    f.name
                );
                choice.pattern(f.pos(k), pattern)
            }
            for prev in &out {
                if (prev.value ^ choice.value) & prev.mask & choice.mask != 0 {
                    continue;
                }
                let mut x = prev.clone();
                x.fix(choice.mask, choice.value);
                x.element(label);
                next.push(x)
            }
        }
        assert!(!next.is_empty(), "{}: {token}", f.name);
        out = next;
    }
    if f.has("imm6") {
        for x in &mut out {
            let bits = if f.read(x, "op") & 2 == 0 { 48 } else { 32 };
            let mask = bits << f.pos("imm6");
            x.fix(mask, mask)
        }
    }
    out
}
fn elements(f: &Form, e: &Encoding) -> Vec<Encoding> {
    let mut out = vec![];
    for size in 0..3 {
        let mut v = e.clone();
        if f.has("opc1") {
            v.pattern(f.pos("opc1"), ["1x", "0x", "0x"][size]);
            v.pattern(f.pos("opc2"), ["xx", "x1", "00"][size]);
        } else if f.has("imm4") {
            v.fix(
                ((2 << size) - 1) << f.pos("imm4"),
                1 << (f.pos("imm4") + size as u32),
            )
        } else {
            f.set(&mut v, "B", (2 - size as u32) >> 1);
            f.set(&mut v, "E", (2 - size as u32) & 1)
        }
        let signed = f.has("U") && size < 2;
        for u in 0..=u32::from(signed) {
            let mut x = v.clone();
            if f.has("U") {
                f.set(&mut x, "U", u)
            }
            let sign = if signed { ["S", "U"][u as usize] } else { "" };
            x.element(&format!("{sign}{}", 8 << size));
            out.push(x)
        }
    }
    out
}
fn shifts(f: &Form, e: &Encoding) -> Vec<Encoding> {
    let mut out = vec![];
    let narrow = e.mnemonic.ends_with('N');
    let sign = f.has("U") && f.mask("U") & e.mask == 0;
    for width in 3..=6 {
        if width == 6 && e.mask & f.mask("L") != 0 {
            break;
        }
        for u in 0..=u32::from(sign) {
            let mut x = e.clone();
            f.set(&mut x, "L", u32::from(width == 6));
            if width < 6 {
                x.fix(
                    (63 & !ones(width)) << f.pos("imm6"),
                    1 << (width + f.pos("imm6")),
                )
            }
            let ty = if sign {
                f.set(&mut x, "U", u);
                ["S", "U"][u as usize]
            } else if f.suffix.contains(&"I") {
                "I"
            } else if e.mnemonic.starts_with("VQ") {
                "S"
            } else {
                ""
            };
            x.element(&format!("{ty}{}", 1 << (width + u32::from(narrow))));
            out.push(x);
        }
    }
    out
}

pub(super) fn reg(f: &Form, kind: char, k: char) -> Wire {
    let mut lo = f.fields[format!("V{k}").as_str()].range();
    let hi = f.fields[k.to_ascii_uppercase().to_string().as_str()].range();
    if kind == 'Q' {
        lo = (lo.0 + 1, lo.1 - 1)
    }
    if kind == 'S' {
        vec![lo, hi]
    } else {
        vec![hi, lo]
    }
}
fn lane(f: &Form, e: &Encoding, kind: char, k: char) -> Slot {
    let (reg, index) = if f.has("opc1") && f.has("Rt") || e.mnemonic.starts_with("VDUP_") {
        let mut spans = vec![];
        let key = if f.has("opc1") && f.has("Rt") {
            spans.push((f.pos("opc1"), 1));
            "opc2"
        } else {
            "imm4"
        };
        let (p, n) = f.fields[key].range();
        let fixed = (f.mask(key) & e.mask).count_ones();
        if fixed < n {
            spans.push((p + fixed, n - fixed))
        }
        (reg(f, kind, k), spans)
    } else {
        let m = f.fields["M"].range();
        let vm = f.fields["Vm"].range();
        let low = (vm.0, 3);
        let high = (vm.0 + 3, 1);
        if kind == 'S' {
            (vec![low, m], vec![high])
        } else if f.args.contains(&"0") {
            (vec![m, vm], vec![])
        } else if (matches!(f.group, "simd2reg_scalar" | "simd_2r_sc") && f.read(e, "size") == 1)
            || e.mnemonic.starts_with("VFM")
        {
            (vec![low], vec![m, high])
        } else {
            (vec![vm], vec![m])
        }
    };
    Slot::Lane(kind, reg, index)
}
pub(super) fn operands(f: &Form, e: &Encoding) -> Vec<Slot> {
    let mut out = vec![];
    for (i, &arg) in f.args.iter().enumerate() {
        let mut chars = arg.chars();
        let Some(kind) = chars.next() else { continue };
        let Some(k) = chars.next() else { continue };
        let slot = if matches!(arg, "Rt" | "Rt2") {
            Slot::Reg(f.wire(&[arg]))
        } else if matches!(kind, 'S' | 'D' | 'Q') && matches!(k, 'd' | 'n' | 'm') && arg != "Sm1" {
            if arg.ends_with("[x]") || f.args.get(i + 1) == Some(&"[") {
                lane(f, e, kind, k)
            } else {
                Slot::Vector(kind, reg(f, kind, k))
            }
        } else {
            continue;
        };
        if !out.contains(&slot) {
            out.push(slot)
        }
    }
    if f.has("rot") {
        out.push(Slot::Angle(f.wire(&["rot"])))
    }
    if matches!(f.args.last(), Some(&"0" | &"0.0")) {
        out.push(Slot::Constant(0))
    }
    let extra = if e.mnemonic.starts_with("VEXT_") {
        Slot::Imm(vec![(f.pos("imm4"), 3 + f.read(e, "Q"))], 0)
    } else if f.has("imm4H") {
        Slot::Float(f.wire(&["imm4H", "imm4L"]))
    } else if f.has("cmode") {
        let w = f.wire(&["i", "imm3", "imm4"]);
        match f.read(e, "cmode") {
            14 if f.read(e, "op") == 1 => Slot::ByteMask(w),
            14 => Slot::Byte(w),
            15 => Slot::Float(w),
            _ => Slot::Modified,
        }
    } else if f.has("imm6") {
        let n = (f.mask("imm6") & !e.mask).count_ones();
        let w = vec![(f.pos("imm6"), n)];
        if matches!(f.mnemonic, "VSHLL" | "VSHL" | "VQSHL" | "VQSHLU" | "VSLI") {
            Slot::Imm(w, 0)
        } else {
            Slot::Fraction(w, 1 << n)
        }
    } else if e.mnemonic.starts_with("VSHLL_") {
        Slot::Constant(8 << f.read(e, "size"))
    } else if f.has("sx") {
        Slot::Fraction(f.wire(&["imm4", "i"]), 16 << f.read(e, "sx"))
    } else {
        return out;
    };
    out.push(extra);
    out
}
