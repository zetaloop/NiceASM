use super::Bank;
use crate::{json::digits, output::intern};
use serde_json::Value;
use std::{collections::BTreeMap, fmt::Write};

// Context index: NVTGE, EL, host, NVx. NVTGE is possible only with NVx=101.
const BYTE: u128 = 0x0101_0101_0101_0101;
const NVTGE: u128 = BYTE << 69;
const ALL: u128 = u64::MAX as u128 | NVTGE;
fn contexts(bits: u128) -> (u128, u128) {
    let active = (bits | bits << 64) & ALL;
    (active, ALL ^ active)
}
fn condition(c: &Value) -> (u128, u128) {
    let l = &c["left"];
    let r = &c["right"];
    let arg = &c["arguments"][0]["value"];
    if c["_type"] == "AST.Bool" {
        return if c["value"] == true {
            (ALL, 0)
        } else {
            (0, ALL)
        };
    }
    match c["name"].as_str() {
        Some("ELIsInHost") if arg == "EL2" => return contexts(0xff00_ff00_ff00_ff00),
        Some("IsFeatureImplemented") if arg == "FEAT_NV3" => return (ALL, ALL ^ NVTGE),
        Some("EffectivelyAtEL0InHost") => return (contexts(0xffff | 0xffff << 32).0, ALL),
        Some("EffectivelyAtEL0NotInHost") => return (contexts(0xffff_ffff).0, ALL),
        _ => (),
    }
    match c["op"].as_str() {
        Some("!") => {
            let (a, b) = condition(&c["expr"]);
            (b, a)
        }
        Some(op @ ("&&" | "||")) => {
            let (a, b) = condition(l);
            let (x, y) = condition(r);
            if op == "&&" {
                (a & x, b | y)
            } else {
                (a | x, b & y)
            }
        }
        Some(op @ ("!=" | "==" | "IN")) => {
            let (a, b) = if l["values"][0]["value"] == "PSTATE"
                && l["values"][1]["value"] == "EL"
                && let Some(el) = r["value"].as_str().and_then(|s| s.strip_prefix("EL"))
            {
                contexts(0xffff << (16 * el.parse::<u32>().unwrap()))
            } else if l["name"] == "EffectiveHCRX_EL2_NVTGE" {
                (NVTGE, ALL ^ NVTGE)
            } else if l["name"] == "EffectiveHCR_EL2_NVx" {
                let mut bits = 0;
                for v in r["values"]
                    .as_array()
                    .map_or(std::slice::from_ref(r), Vec::as_slice)
                {
                    let (m, b) = crate::json::pattern(0, digits(v));
                    for i in 0..8 {
                        if i & m == b {
                            bits |= 1 << i
                        }
                    }
                }
                contexts(bits * BYTE)
            } else {
                return (ALL, ALL);
            };
            if op == "!=" { (b, a) } else { (a, b) }
        }
        _ => (ALL, ALL),
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
enum Binding {
    Memory(usize),
    Register(String),
    Unresolved,
}
fn offset(x: &Value, index: usize) -> usize {
    match x["_type"].as_str().unwrap() {
        "AST.Integer" => x["value"].as_u64().unwrap() as usize,
        "AST.Identifier" => index,
        "AST.BinaryOp" => {
            let a = offset(&x["left"], index);
            let b = offset(&x["right"], index);
            match x["op"].as_str().unwrap() {
                "+" => a + b,
                "*" => a * b,
                _ => unreachable!(),
            }
        }
        _ => panic!("{x}"),
    }
}
fn destination(node: &Value, index: Option<usize>, names: &BTreeMap<String, usize>) -> Binding {
    match node["_type"].as_str() {
        Some("AST.SquareOp") => return destination(&node["var"], index, names),
        Some("AST.BinaryOp") if node["op"] == "::" => {
            let first = destination(&node["left"], index, names);
            assert_eq!(first, destination(&node["right"], index, names));
            return first;
        }
        Some("AST.Function") => (),
        _ => return Binding::Unresolved,
    }
    let name = node["name"]
        .as_str()
        .unwrap()
        .trim_start_matches("DirectRead")
        .trim_start_matches("DirectWrite")
        .to_ascii_uppercase();
    let args = node["arguments"].as_array().unwrap();
    if matches!(name.as_str(), "NVMEM" | "NVMEM128") {
        return Binding::Memory(offset(&args[0], index.unwrap_or_default()));
    }
    if names.contains_key(&name) {
        return Binding::Register(name);
    }
    if let Some(index) = index {
        let mut numbered = name.clone();
        numbered.insert_str(name.rfind("_EL").unwrap_or(name.len()), &index.to_string());
        if names.contains_key(&numbered) {
            return Binding::Register(numbered);
        }
    }
    if let [v] = args.as_slice()
        && v["_type"] == "AST.Function"
    {
        return destination(v, index, names);
    }
    Binding::Unresolved
}
fn assignments<'a>(
    node: &'a Value,
    mut active: u128,
    write: bool,
    visit: &mut impl FnMut(u128, &'a Value),
) {
    if let Some(branches) = node.as_array() {
        for arm in branches {
            let (yes, no) = condition(&arm["condition"]);
            if active & yes != 0 {
                assignments(&arm["access"], active & yes, write, visit)
            }
            active &= no;
            if active == 0 {
                break;
            }
        }
    } else if node["_type"] == "Accessors.Permission.SystemAccess" {
        assignments(
            &node["access"],
            active & condition(&node["condition"]).0,
            write,
            visit,
        )
    } else if node["_type"] == "AST.Assignment" {
        visit(active, &node[if write { "var" } else { "val" }])
    } else if node["name"]
        .as_str()
        .is_some_and(|n| n.starts_with("DirectWrite"))
    {
        visit(active, node)
    } else if node["_type"] == "AST.StatementBlock" {
        assignments(&node["statements"], active, write, visit)
    }
}
pub fn emit(bank: &Bank) -> String {
    let names = bank
        .regs
        .iter()
        .enumerate()
        .map(|(i, r)| (r.name.to_ascii_uppercase(), i))
        .collect();
    let mut offsets = vec![0];
    let mut rows = vec![];
    for r in &bank.regs {
        let mut targets: Vec<(Binding, [u128; 2])> = vec![];
        for a in &r.access {
            let w = a.mode % 2;
            assignments(&a.accessor["access"], ALL, w != 0, &mut |mask, node| {
                let dest = destination(
                    node,
                    a.accessor["index_variable"].as_str().map(|_| a.index),
                    &names,
                );
                if let Some((_, m)) = targets.iter_mut().find(|(k, _)| *k == dest) {
                    m[w] |= mask
                } else {
                    let mut masks = [0, 0];
                    masks[w] = mask;
                    targets.push((dest, masks))
                }
            })
        }
        if targets.iter().any(|(k, _)| match k {
            Binding::Unresolved => false,
            Binding::Register(n) => !n.eq_ignore_ascii_case(&r.name),
            _ => true,
        }) {
            rows.extend(targets)
        }
        offsets.push(rows.len())
    }
    let (masks, index) = intern(rows.iter().map(|(_, m)| (m[0], m[1])));
    let mut out = format!(
        "use super::super::effects::Binding;pub(in crate::aarch64)static CONTEXTS:[(u128,u128);{}]={masks:?};pub(in crate::aarch64)static OFFSETS:[u16;{}]={offsets:?};pub(in crate::aarch64)static ROUTES:[(u8,Binding);{}]=[",
        masks.len(),
        offsets.len(),
        rows.len()
    );
    for ((b, _), i) in rows.into_iter().zip(index) {
        let expr = match b {
            Binding::Register(n) => format!("Register(SysReg::{n})"),
            _ => format!("{b:?}"),
        };
        writeln!(out, "({i},Binding::{expr}),").unwrap()
    }
    out + "];"
}
