use crate::model::{Form, Isa, Wire};
use serde_json::Value;
use std::collections::BTreeMap;

pub type Fields<'a> = BTreeMap<&'a str, u64>;
pub struct Registers<'a> {
    arrays: BTreeMap<String, &'a Value>,
    pub entries: BTreeMap<(&'a str, &'a str), &'a Value>,
}
pub fn mask(field: &Value) -> u128 {
    field["rangeset"]
        .as_array()
        .unwrap()
        .iter()
        .fold(0, |m, p| {
            let n = p["width"].as_u64().unwrap();
            let start = p["start"].as_u64().unwrap();
            assert!(n + start <= 128);
            m | ((u128::MAX >> (128 - n)) << start)
        })
}
impl<'a> Registers<'a> {
    pub fn new(doc: &'a Value) -> Self {
        let mut entries = BTreeMap::new();
        let mut arrays = BTreeMap::new();
        for r in doc.as_array().unwrap() {
            if let Some(state @ ("AArch32" | "AArch64")) = r["state"].as_str() {
                let name = r["name"].as_str().unwrap();
                if state == "AArch64" && r["_type"] == "RegisterArray" {
                    for a in r["accessors"].as_array().into_iter().flatten() {
                        if let Some(index) = a["index_variable"].as_str() {
                            for option in a["encoding"].as_array().into_iter().flatten() {
                                let label = option["asmvalue"].as_str().unwrap();
                                for span in a["indexes"].as_array().unwrap() {
                                    let start = span["start"].as_u64().unwrap();
                                    for i in start..start + span["width"].as_u64().unwrap() {
                                        arrays.insert(
                                            label.replace(&format!("<{index}>"), &i.to_string()),
                                            r,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                assert!(entries.insert((state, name), r).is_none(), "{state} {name}")
            }
        }
        Self { entries, arrays }
    }
    pub fn fields(&self, state: &str, name: &str) -> Fields<'a> {
        self.layout(state, name)
            .into_iter()
            .map(|(n, m, _)| (n, m))
            .collect()
    }
    pub fn layout(&self, state: &str, name: &str) -> Vec<(&'a str, u64, Option<&'a Value>)> {
        let reg = if state == "AArch64"
            && let Some(&r) = self.arrays.get(name)
        {
            r
        } else {
            self.entries[&(state, name)]
        };
        let mut fields = vec![];
        visit_fields(reg, &mut |x, bits, condition| {
            if let Some(name) = x["name"].as_str() {
                fields.push((name, bits.try_into().unwrap(), condition))
            }
        });
        fields
    }
}

// A nested field numbers bits locally. Its parent can occupy several disjoint ranges.
fn scatter(value: u128, mut parent: u128) -> u128 {
    if parent == u128::MAX {
        return value;
    }
    let mut bits = 0;
    let mut remaining = value;
    while remaining != 0 {
        assert_ne!(parent, 0);
        let bit = parent.isolate_lowest_one();
        if remaining & 1 != 0 {
            bits |= bit
        }
        remaining >>= 1;
        parent ^= bit
    }
    bits
}
pub fn visit_fields<'a>(
    reg: &'a Value,
    visit: &mut impl FnMut(&'a Value, u128, Option<&'a Value>),
) {
    fn walk<'a>(
        x: &'a Value,
        parent: u128,
        condition: Option<&'a Value>,
        visit: &mut impl FnMut(&'a Value, u128, Option<&'a Value>),
    ) {
        if x["bitfields"].is_object() {
            walk(&x["bitfields"], parent, condition, visit)
        } else if let Some(options) = x["options"].as_array() {
            for opt in options {
                walk(opt, parent, Some(&opt["condition"]), visit)
            }
        } else if let Some(items) = x["bitfields"].as_array() {
            let pos = if x["_type"] == "Fields.NestedBitfields" {
                scatter(mask(x), parent)
            } else {
                parent
            };
            for item in items {
                walk(item, pos, condition, visit)
            }
        } else if let Some(alts) = x["fields"].as_array() {
            for alt in alts {
                visit(
                    &alt["field"],
                    scatter(mask(x), parent),
                    Some(&alt["condition"]),
                )
            }
        } else {
            visit(x, scatter(mask(x), parent), condition)
        }
    }
    if let Some(sets) = reg["fieldsets"].as_array() {
        for field in sets.iter().flat_map(|s| s["values"].as_array().unwrap()) {
            walk(field, u128::MAX, None, visit)
        }
    } else {
        walk(reg, u128::MAX, None, visit)
    }
}

pub fn actions(node: &Value, visit: &mut impl FnMut(&Value)) {
    if let Some(branches) = node.as_array() {
        for b in branches {
            actions(b, visit)
        }
    } else if node["_type"] == "Accessors.Permission.SystemAccess" {
        actions(&node["access"], visit)
    } else {
        visit(node)
    }
}
fn writes_flags(action: &Value) -> bool {
    let var = &action["var"];
    action["_type"] == "AST.Assignment"
        && var["_type"] == "AST.Concat"
        && var["values"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v["_type"] == "AST.DotAtom" && v["values"][0]["value"] == "PSTATE")
        && var["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["values"][1]["value"].as_str().unwrap())
            .eq(["N", "Z", "C", "V"])
}
pub const SINGLE: [&str; 5] = ["coproc", "opc1", "CRn", "CRm", "opc2"];
pub const PAIR: [&str; 3] = ["coproc", "opc1", "CRm"];
pub fn coprocessors(regs: &Registers, forms: &[Form]) -> String {
    let mut wires = Vec::new();
    for (op, names) in [("MRC", &SINGLE[..]), ("MRRC", &PAIR[..])] {
        let mut selections = forms
            .iter()
            .filter(|f| f.isa != Isa::A64 && f.mnemonic == op)
            .map(|f| names.iter().flat_map(|n| f.bound(n)).collect::<Wire>());
        let first = selections.next().unwrap();
        assert!(selections.all(|x| x == first));
        wires.push(first);
    }
    let mut tests = Vec::new();
    for (&(state, _), reg) in &regs.entries {
        if state != "AArch32" {
            continue;
        }
        for a in reg["accessors"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|a| a["name"] == "A32.MRC")
        {
            let mut writes = false;
            actions(&a["access"], &mut |x| writes |= writes_flags(x));
            if !writes {
                continue;
            }
            for entry in a["encoding"].as_array().unwrap() {
                let mut mask = 0;
                let mut value = 0;
                for (name, &(pos, width)) in SINGLE.iter().zip(&wires[0]) {
                    let b = crate::json::digits(&entry["encodings"][name]);
                    let bits = u32::from_str_radix(b, 2).unwrap();
                    let w = if *name == "coproc" {
                        b.len() as u32
                    } else {
                        width
                    };
                    assert_eq!(w, b.len() as u32);
                    mask |= ((1 << w) - 1) << pos;
                    value |= bits << pos;
                }
                tests.push(format!("word&{mask:#x}=={value:#x}"));
            }
        }
    }
    assert!(!tests.is_empty());
    format!(
        "pub(super) const CP_FIELDS:[operand::Wire;2]=[&{:?},&{:?}];pub(super)fn apsr_source(word:u32)->bool{{{}}}",
        wires[0],
        wires[1],
        tests.join("||")
    )
}

pub fn bits(v: &Value, index: usize) -> usize {
    if v["_type"] == "Values.EquationValue" {
        let p = &v["slice"][0];
        return (index >> p["start"].as_u64().unwrap()) & ((1 << p["width"].as_u64().unwrap()) - 1);
    }
    let mut text = v["value"].as_str().unwrap();
    let mut result = 0;
    while !text.is_empty() {
        if let Some(rest) = text.strip_prefix('\'') {
            let (literal, tail) = rest.split_once('\'').unwrap();
            result = result << literal.len() | usize::from_str_radix(literal, 2).unwrap();
            text = tail
        } else {
            let (field, tail) = text.split_once(']').unwrap();
            let (_, slice) = field.split_once('[').unwrap();
            let (hi, lo) = slice.split_once(':').unwrap_or((slice, slice));
            let low = lo.parse::<usize>().unwrap();
            let n = hi.parse::<usize>().unwrap() + 1 - low;
            result = result << n | ((index >> low) & ((1 << n) - 1));
            text = tail
        }
        text = text.trim_start_matches(':')
    }
    result
}
pub fn selectors(
    a: &Value,
    fields: &[&str],
    widths: &[usize],
    mut emit: impl FnMut(String, usize, usize),
) {
    let mut add = |i: usize| {
        for e in a["encoding"].as_array().unwrap() {
            let mut name = e["asmvalue"].as_str().unwrap().to_owned();
            if let Some(k) = a["index_variable"].as_str() {
                name = name.replace(&format!("<{k}>"), &i.to_string())
            }
            if name.contains('<') {
                assert!(name.starts_with('S'));
                continue;
            }
            let mut raw = 0;
            for (&k, &n) in fields.iter().zip(widths) {
                let part = bits(&e["encodings"][k], i);
                assert!(part < (1 << n), "{name} {k}");
                raw = raw << n | part
            }
            emit(name, raw, i)
        }
    };
    if let Some(spans) = a["indexes"].as_array() {
        for span in spans {
            let first = span["start"].as_u64().unwrap() as usize;
            for i in first..first + span["width"].as_u64().unwrap() as usize {
                add(i)
            }
        }
    } else {
        add(0)
    }
}
pub fn sync(regs: &Registers, a32: bool) -> String {
    use std::fmt::Write;
    let mut out = String::from("pub(super)mod sync{");
    for (reg, shared, arm, wide) in [
        ("SCTLR_EL1", "EIS IESB", "CP15BEN", "EOS"),
        ("SCTLR2_EL1", "NMEA", "", "TEIS TEOS"),
        ("HCR_EL2", "TGE", "E2H", ""),
        ("MDCR_EL2", "TDE", "", ""),
        ("HCRX_EL2", "FnXS SCTLR2En", "", ""),
        ("SCR_EL3", "HXEn SCTLR2En EA NMEA", "", "NS EEL2"),
    ] {
        let fields = regs.fields("AArch64", reg);
        for name in shared
            .split_whitespace()
            .chain(if a32 { arm } else { wide }.split_whitespace())
        {
            let mask = fields[name];
            assert!(mask.is_power_of_two());
            writeln!(
                out,
                "pub const {}_{}:u32={};",
                reg.split('_').next().unwrap(),
                name.to_ascii_uppercase(),
                mask.trailing_zeros()
            )
            .unwrap()
        }
    }
    out + "}"
}
pub fn defined(reg: &Value) -> u64 {
    let mut result = 0;
    visit_fields(reg, &mut |x, bits, _| {
        if x["_type"] != "Fields.Reserved" {
            result |= bits
        }
    });
    result.try_into().unwrap()
}
