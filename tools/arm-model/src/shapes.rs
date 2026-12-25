use crate::{
    json::pattern,
    model::{Encoding, Form, Wire},
};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Arrangement {
    pub bytes: u8,
    pub count: u8,
}
impl Arrangement {
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim_start_matches('.').trim_end_matches(['[', '-']);
        let bytes = match s.as_bytes().last()? {
            b'B' => 1,
            b'H' => 2,
            b'S' => 4,
            b'D' => 8,
            b'Q' => 16,
            _ => return None,
        };
        let count = if s.len() == 1 {
            0
        } else {
            s[..s.len() - 1].parse().ok()?
        };
        Some(Self { bytes, count })
    }
}
#[derive(Debug, Clone)]
pub struct Shape {
    pub wire: Wire,
    pub values: Vec<Option<Arrangement>>,
}
fn positions(w: &Wire) -> Vec<u32> {
    w.iter().rev().flat_map(|&(p, n)| p..p + n).collect()
}
fn deposit(mut x: u32, places: &[u32]) -> u32 {
    let mut word = 0;
    for &p in places {
        word |= (x & 1) << p;
        x >>= 1
    }
    word
}
impl Encoding {
    pub fn allow(&mut self, wire: &Wire, mut accept: impl FnMut(u32) -> bool) {
        let places = positions(wire);
        let bits = deposit(u32::MAX, &places);
        let mut yes = vec![];
        let mut no = vec![];
        for n in 0..1 << places.len() {
            let word = deposit(n, &places);
            if (word ^ self.value) & self.mask & bits == 0 {
                if accept(n) {
                    yes.push(word)
                } else {
                    no.push(word)
                }
            }
        }
        assert!(!yes.is_empty(), "{} {wire:?}", self.mnemonic);
        if no.is_empty() {
            return;
        }
        let fixed = yes.iter().fold(bits, |a, w| a & !(w ^ yes[0]));
        self.fix(fixed, yes[0] & fixed);
        for value in no {
            if value & fixed != self.value & fixed {
                continue;
            }
            let mut mask = bits & !self.mask;
            for &p in &places {
                let m = mask & !(1 << p);
                if !yes.iter().any(|v| (v ^ value) & m == 0) {
                    mask = m
                }
            }
            if !self.excluded.contains(&(mask, value & mask)) {
                self.excluded.push((mask, value & mask))
            }
        }
    }
}
fn options<'a>(id: &str, rules: &'a Value) -> Option<Vec<(&'a str, Arrangement)>> {
    rules[id]["choices"]
        .as_array()?
        .iter()
        .map(|c| {
            let key = c["symbols"][0]["rule_id"].as_str()?;
            let text = rules[key]["symbols"]["symbols"][0]["value"].as_str()?;
            Some((key, Arrangement::parse(text)?))
        })
        .collect()
}
fn encoded(id: &str) -> String {
    id.split('_')
        .skip(1)
        .take_while(|s| !s.is_empty() && s.bytes().all(|b| matches!(b, b'0' | b'1' | b'x')))
        .collect()
}

pub fn arrangements<'a>(
    f: &Form<'a>,
    e: &Encoding,
    rules: &Value,
) -> std::collections::BTreeMap<&'a str, Shape> {
    let mut result = std::collections::BTreeMap::new();
    let mut sized = vec![];
    for &id in &f.args {
        let key = id.split('_').next().unwrap();
        if key == "T"
            && !f.bindings.contains_key(key)
            && let Some(a) = rules[id]["symbols"]["symbols"][0]["value"]
                .as_str()
                .and_then(Arrangement::parse)
        {
            result.insert(
                id,
                Shape {
                    wire: vec![],
                    values: vec![Some(a)],
                },
            );
            continue;
        }
        if !matches!(key, "T" | "Ta" | "Tb" | "Ts" | "V" | "Va" | "Vb")
            || !f.bindings.contains_key(key)
            || result.contains_key(id)
        {
            continue;
        }
        let Some(opts) = options(id, rules) else {
            continue;
        };
        let mut wire = f.bound(key);
        let mut width = positions(&wire).len();
        let pattern_width = encoded(opts[0].0).len();
        if pattern_width > 0 && pattern_width < width {
            let missing = width - pattern_width;
            let (pos, n) = wire[0];
            assert_eq!(
                e.mask >> pos & ((1 << n) - 1),
                ((1 << missing) - 1) << (n as usize - missing),
                "{} {id}",
                f.name
            );
            wire[0].1 -= missing as u32;
            width = pattern_width;
        }
        let field = f.bindings[key][0].name();
        if field == "imm13" {
            let pos = f.pos(field);
            wire = vec![(pos + 12, 1), (pos + 1, 5)];
            width = 6
        }

        let mut values = vec![None; 1 << width];
        if pattern_width != 0 {
            for (name, arr) in opts {
                let bits = encoded(name);
                assert_eq!(bits.len(), width, "{} {id}", f.name);
                let (m, v) = pattern(0, &bits);
                for (i, item) in values.iter_mut().enumerate() {
                    if i as u32 & m == v {
                        assert!(item.replace(arr).is_none())
                    }
                }
            }
        } else if f.bindings[key][0].name() == "immh" {
            let q = usize::from(f.bindings[key].len() > 1);
            for (i, item) in values.iter_mut().enumerate() {
                if let Some(k) = (i >> q).checked_ilog2() {
                    let idx = ((k as usize) << q) | (i & q);
                    *item = opts.get(idx).map(|(_, a)| *a)
                }
            }
        } else if f.bindings[key].len() == 1 && f.bindings[key][0].name() == "size" && width == 2 {
            sized.push((
                id,
                wire,
                opts.into_iter().map(|(_, a)| a).collect::<Vec<_>>(),
            ));
            continue;
        } else {
            for (i, entry) in values.iter_mut().enumerate() {
                let k = match field {
                    "imm13" => {
                        if i & 32 != 0 {
                            3
                        } else {
                            ((!i & 31).checked_ilog2().unwrap_or(0) + 1).saturating_sub(3) as usize
                        }
                    }
                    "tsz" => {
                        if i == 0 {
                            continue;
                        }
                        opts.len() - 1 - i.trailing_zeros() as usize
                    }
                    "tszh" if f.group == "sve_int_pred_dup" => {
                        if i == 0 {
                            continue;
                        }
                        opts.len() - 1 - i.trailing_zeros() as usize
                    }
                    "tszh" if f.group == "sve_intx_extract_narrow" && !i.is_power_of_two() => {
                        continue;
                    }
                    "tszh" | "tsize" => {
                        if i == 0 {
                            continue;
                        }
                        i.ilog2() as usize
                    }
                    "sz" | "Q" => i,
                    _ => panic!("{} {id} {field}", f.name),
                };
                *entry = Some(opts[k].1)
            }
        }
        result.insert(id, Shape { wire, values });
    }
    // Widening and narrowing scalable instructions encode the wider element size.
    for (id, wire, choices) in &sized {
        let mut values = vec![None; 4];
        for (i, arr) in choices.iter().enumerate() {
            let widest = sized
                .iter()
                .filter(|(_, w, _)| w == wire)
                .map(|(_, _, a)| a[i].bytes)
                .max()
                .unwrap();
            values[widest.ilog2() as usize] = Some(*arr)
        }
        result.insert(
            *id,
            Shape {
                wire: wire.clone(),
                values,
            },
        );
    }
    result
}
