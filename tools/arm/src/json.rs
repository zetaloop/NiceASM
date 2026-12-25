use crate::model::{Encoding, Field, Form, Isa, Part, Span};
use serde_json::Value;
use std::collections::BTreeMap;
pub fn symbols(node: &Value) -> impl Iterator<Item = &str> {
    node["assembly"]["symbols"]
        .as_array()
        .unwrap()
        .iter()
        .map(symbol)
}
fn symbol(x: &Value) -> &str {
    x["rule_id"]
        .as_str()
        .or_else(|| x["value"].as_str())
        .unwrap()
}
pub fn outside_it(node: &Value) -> Option<&str> {
    fn requires(p: &Value) -> bool {
        match p["op"].as_str() {
            Some("!") => p["expr"]["name"] == "InITBlock",
            Some("&&") => requires(&p["left"]) || requires(&p["right"]),
            _ => false,
        }
    }
    if node["encoding"]["width"] != 16 {
        return None;
    }
    let mut result = None;
    for alias in node["children"].as_array().unwrap() {
        if alias["operation_id"] == node["operation_id"] && requires(&alias["preferred"]) {
            let name = symbols(alias).next().unwrap();
            if let Some(prev) = result.replace(name) {
                assert_eq!(prev, name)
            }
        }
    }
    result
}
fn size(s: &str) -> Option<u8> {
    crate::model::Arrangement::parse(s).map(|a| a.bytes)
}
fn element(rules: &Value, id: &str) -> Option<u8> {
    let rule = &rules[id];
    if let Some(choices) = rule["choices"].as_array() {
        let mut sizes = choices
            .iter()
            .filter(|c| !c.is_null())
            .map(|c| element(rules, symbol(&c["symbols"][0])));
        let first = sizes.next()??;
        return sizes.all(|n| n == Some(first)).then_some(first);
    }
    match rule["symbols"]["symbols"].as_array()?.as_slice() {
        [s] if s["value"].is_string() => size(symbol(s)),
        _ => None,
    }
}
pub fn digits(x: &Value) -> &str {
    x["value"].as_str().unwrap().trim_matches('\'')
}
pub fn number(x: &Value) -> u32 {
    x.as_u64().unwrap().try_into().unwrap()
}

impl Encoding {
    pub fn fix(&mut self, mask: u32, value: u32) {
        assert_eq!(value & !mask, 0);
        assert_eq!(
            (self.value ^ value) & mask & self.mask,
            0,
            "{}",
            self.mnemonic
        );
        self.value |= value;
        self.mask |= mask;
    }
    pub fn pattern(&mut self, pos: u32, bits: &str) {
        let (m, v) = pattern(pos, bits);
        self.fix(m, v)
    }
}
pub fn pattern(pos: u32, bits: &str) -> Span {
    let (mut mask, mut value) = (0, 0);
    for b in bits.bytes() {
        mask <<= 1;
        value <<= 1;
        match b {
            b'0' => mask |= 1,
            b'1' => {
                mask |= 1;
                value |= 1
            }
            b'x' => {}
            _ => panic!("invalid encoding {bits}"),
        }
    }
    (mask << pos, value << pos)
}

pub fn primary(doc: &Value) -> Field {
    let a64 = doc["instructions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|set| set["name"] == "A64")
        .unwrap();
    let op = a64["encoding"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == "op1")
        .unwrap();
    Field {
        start: number(&op["range"]["start"]) as u8,
        width: number(&op["range"]["width"]) as u8,
        value: None,
    }
}
pub fn parse(doc: &Value) -> Vec<Form<'_>> {
    fn walk<'a>(set: &'a Value, rules: &'a Value, isa: Isa, forms: &mut Vec<Form<'a>>) {
        let group = set["name"].as_str().unwrap();
        for child in set["children"].as_array().unwrap() {
            match child["_type"].as_str().unwrap() {
                "Instruction.Instruction" => forms.push(form(rules, isa, group, child)),
                "Instruction.InstructionGroup" => walk(child, rules, isa, forms),
                other => panic!("unexpected {other}"),
            }
        }
    }
    let mut forms = Vec::new();
    for set in doc["instructions"].as_array().unwrap() {
        let isa = match set["name"].as_str().unwrap() {
            "A32" => Isa::A32,
            "T32" => Isa::T32,
            "A64" => Isa::A64,
            other => panic!("unknown ISA {other}"),
        };
        walk(set, &doc["assembly_rules"], isa, &mut forms)
    }
    forms
}
fn form<'a>(rules: &'a Value, isa: Isa, group: &'a str, node: &'a Value) -> Form<'a> {
    let name = node["name"].as_str().unwrap();
    let syntax: Vec<_> = symbols(node).collect();
    let mnemonic = syntax[0];
    let space = syntax
        .iter()
        .position(|s| *s == "SPACE")
        .unwrap_or(syntax.len());
    let suffix = syntax[1..space].to_vec();
    let mut args = vec![];
    for &id in syntax.iter().skip(space + 1) {
        if isa == Isa::A64 {
            args.push(id);
            continue;
        }
        let id = if matches!(
            id.split("__").next().unwrap(),
            "rd_choice" | "rdm_choice" | "vd_d_choice" | "d_vd_choice"
        ) {
            rules[id]["choices"]
                .as_array()
                .unwrap()
                .iter()
                .find_map(|c| c["symbols"][0]["rule_id"].as_str())
                .unwrap()
        } else {
            id
        };
        let parts = &rules[id]["symbols"]["symbols"];
        let key = id.split("__").next().unwrap();
        let role = match key {
            "D_Rd" => "Rd",
            "DN_Rdn" => "Rdn",
            "N_Rn" => "Rn",
            "D_Vd" | "N_Vn" | "M_Vm" => match (parts[0]["value"].as_str().unwrap(), key) {
                ("Q", "D_Vd") => "Qd",
                ("Q", "N_Vn") => "Qn",
                ("Q", _) => "Qm",
                (_, "D_Vd") => "Dd",
                (_, "N_Vn") => "Dn",
                _ => "Dm",
            },
            "Ddx" => "Dd[x]",
            "Dnx" => "Dn[x]",
            "Dmx" => "Dm[x]",
            "Vd_D" => "Sd",
            "Vn_N" => "Sn",
            "Vm_M" => "Sm",
            _ => key,
        };
        args.push(role);
    }

    let mut fields = BTreeMap::new();
    let mut ordered = Vec::new();
    let mut encoding = Encoding {
        types: vec![],
        mask: 0,
        value: 0,
        should: 0,
        default: 0,
        excluded: vec![],
        mnemonic: mnemonic.into(),
    };
    let width = number(&node["encoding"]["width"]) as u8;
    for b in node["encoding"]["values"].as_array().unwrap() {
        let pos = number(&b["range"]["start"]);
        let length = number(&b["range"]["width"]);
        let bits = digits(&b["value"]);
        assert_eq!(bits.len(), length as usize);
        encoding.pattern(pos, bits);
        encoding.should |= u32::from_str_radix(digits(&b["should_be_mask"]), 2).unwrap() << pos;
        if let Some(k) = b["name"].as_str() {
            fields.insert(
                k,
                Field {
                    start: pos as u8,
                    width: length as u8,
                    value: (!bits.contains('x')).then(|| u32::from_str_radix(bits, 2).unwrap()),
                },
            );
            ordered.push(k);
        }
    }
    encoding.default = encoding.value & encoding.should;
    encoding.mask &= !encoding.should;
    encoding.value &= !encoding.should;
    let bindings = node["_meta"]["encoded_in"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(arg, list)| {
            let parts = list
                .as_array()
                .unwrap()
                .iter()
                .map(|x| {
                    let part = if x["op"] == "NOT" && x["expr"]["op"] == "XOR" {
                        Part::InvertedXor(
                            x["expr"]["left"]["value"].as_str().unwrap(),
                            x["expr"]["right"]["value"].as_str().unwrap(),
                        )
                    } else {
                        Part::Field(x["value"].as_str().unwrap())
                    };
                    assert!(fields.contains_key(part.name()), "{name}: {part:?}");
                    part
                })
                .collect();
            (arg.trim_matches(['<', '>']), parts)
        })
        .collect();
    let mut operands = args.iter().copied().peekable();
    let destination = operands.peek().and_then(|id| {
        let s = &rules[*id]["symbols"]["symbols"];
        (s[1]["rule_id"] == "UInteger").then(|| size(s[0]["value"].as_str()?))?
    });
    let mut source_byte = false;
    let mut source_half = false;
    let mut dest_byte = false;
    let mut input = false;
    let mut dot = false;
    let mut elements = Vec::new();
    if isa == Isa::A64 {
        for s in operands {
            if s == "COMMA" {
                input = true
            }
            let mut width = size(s);
            if dot && width.is_none() {
                width = element(rules, s)
            } else if let Some(n) = width {
                elements.push(n)
            }
            dot = s == ".";
            match (input, width) {
                (true, Some(1)) => source_byte = true,
                (true, Some(2)) => source_half = true,
                (false, Some(1)) => dest_byte = true,
                _ => (),
            }
        }
    }

    Form {
        isa,
        group,
        name,
        mnemonic,
        operation: node["operation_id"].as_str().unwrap(),
        encoding,
        syntax,
        fields,
        ordered,
        suffix,
        args,
        width,
        bindings,
        outside: outside_it(node),
        destination,
        source_byte,
        source_half,
        dest_byte,
        elements,
        aliases: node["children"].as_array().unwrap(),
        condition: &node["condition"],
    }
}
