use crate::model::{Form, Isa, Wire};
use serde_json::Value;
use std::collections::BTreeMap;

pub type Fields<'a> = BTreeMap<&'a str, u64>;
pub struct Registers<'a> {
    pub entries: BTreeMap<(&'a str, &'a str), &'a Value>,
}
pub fn mask(field: &Value) -> u64 {
    field["rangeset"]
        .as_array()
        .unwrap()
        .iter()
        .fold(0, |m, p| {
            let n = p["width"].as_u64().unwrap();
            let start = p["start"].as_u64().unwrap();
            assert!(n + start <= 64);
            m | ((u64::MAX >> (64 - n)) << start)
        })
}
impl<'a> Registers<'a> {
    pub fn new(doc: &'a Value) -> Self {
        let mut entries = BTreeMap::new();
        for r in doc.as_array().unwrap() {
            if let Some(state @ ("AArch32" | "AArch64")) = r["state"].as_str() {
                let name = r["name"].as_str().unwrap();
                assert!(entries.insert((state, name), r).is_none(), "{state} {name}")
            }
        }
        Self { entries }
    }
    pub fn fields(&self, state: &str, name: &str) -> Fields<'a> {
        self.layout(state, name)
            .into_iter()
            .map(|(n, m, _)| (n, m))
            .collect()
    }
    pub fn layout(&self, state: &str, name: &str) -> Vec<(&'a str, u64, Option<&'a Value>)> {
        let reg = self.entries[&(state, name)];
        let mut fields = vec![];
        fn collect<'a>(
            node: &'a Value,
            condition: Option<&'a Value>,
            fields: &mut Vec<(&'a str, u64, Option<&'a Value>)>,
        ) {
            if let Some(options) = node["options"].as_array() {
                for option in options {
                    collect(option, Some(&option["condition"]), fields)
                }
            } else if let Some(items) = node["bitfields"].as_array() {
                for item in items {
                    collect(item, condition, fields)
                }
            } else if let Some(alternatives) = node["fields"].as_array() {
                for option in alternatives {
                    if let Some(n) = option["field"]["name"].as_str() {
                        fields.push((n, mask(node), Some(&option["condition"])))
                    }
                }
            } else if let Some(n) = node["name"].as_str() {
                fields.push((n, mask(node), condition))
            }
        }
        if let Some(layouts) = reg["fieldsets"].as_array() {
            for field in layouts.iter().flat_map(|s| s["values"].as_array().unwrap()) {
                collect(field, None, &mut fields)
            }
        } else {
            collect(reg, None, &mut fields)
        }
        fields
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
