use std::{
    collections::{BTreeMap, HashMap},
    fmt::Write,
    hash::Hash,
};

pub fn intern<T: Eq + Hash + Clone>(values: impl IntoIterator<Item = T>) -> (Vec<T>, Vec<usize>) {
    let mut distinct = vec![];
    let mut ids = HashMap::new();
    let index = values
        .into_iter()
        .map(|x| {
            *ids.entry(x.clone()).or_insert_with(|| {
                distinct.push(x);
                distinct.len() - 1
            })
        })
        .collect();
    (distinct, index)
}

#[derive(Default)]
pub struct Arms(BTreeMap<String, Vec<String>>);
impl Arms {
    pub fn add(&mut self, name: &str, body: impl Into<String>) {
        self.0.entry(body.into()).or_default().push(name.into());
    }
    pub fn emit(self, ty: &str) -> String {
        let mut result = String::new();
        for (body, names) in self.0 {
            let pattern = names
                .into_iter()
                .map(|x| format!("{ty}::{x}"))
                .collect::<Vec<_>>()
                .join("|");
            writeln!(result, "{pattern}=>{body},").unwrap()
        }
        result
    }
}

pub fn storage(names: &[String]) -> String {
    let mut pos = 0;
    let mut offsets = vec![0];
    for s in names {
        pos += s.len();
        offsets.push(pos)
    }
    let bits = if pos > 65535 { 32 } else { 16 };
    format!(
        "#[inline]const fn spelling_at(i:usize)->&'static str{{const TEXT:&str={:?};static OFFSETS:[u{bits};{}]={offsets:?};TEXT.split_at(OFFSETS[i+1] as usize).0.split_at(OFFSETS[i] as usize).1}}",
        names.concat(),
        offsets.len()
    )
}
fn index(names: &[String]) -> (u32, Vec<usize>, Vec<u16>) {
    let n = names.len();
    let count = n.div_ceil(3);
    let reduce = |x: u32, size: usize| ((x as u64 * size as u64) >> 32) as usize;
    'base: for base in 131u32.. {
        let mut groups = vec![vec![]; count];
        for (i, name) in names.iter().enumerate() {
            let hash = name
                .bytes()
                .fold(0u32, |h, b| {
                    h.wrapping_mul(base)
                        .wrapping_add(b.to_ascii_lowercase() as u32)
                })
                .wrapping_mul(0x9e3779b9);
            groups[reduce(hash, count)].push((hash.rotate_left(16), i));
        }
        let mut slots = vec![n; n];
        let mut factors = vec![0; count];
        let mut order: Vec<_> = (0..count).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(groups[i].len()));
        // Place large buckets first. Each bucket has its own perfect multiplier.
        for i in order {
            let g = &groups[i];
            if g.iter()
                .enumerate()
                .any(|(k, (h, _))| g[..k].iter().any(|(x, _)| x == h))
            {
                continue 'base;
            }
            let mut used = Vec::with_capacity(g.len());
            let Some(d) = (1..=u16::MAX).find(|&d| {
                used.clear();
                g.iter().all(|&(h, _)| {
                    let j = reduce(h.wrapping_mul(d as u32), n);
                    if slots[j] != n || used.contains(&j) {
                        return false;
                    }
                    used.push(j);
                    true
                })
            }) else {
                continue 'base;
            };
            factors[i] = d;
            for (pos, &(_, j)) in used.into_iter().zip(g) {
                slots[pos] = j
            }
        }
        return (base, slots, factors);
    }
    unreachable!()
}
pub fn lookup(names: &[String], value: &str) -> String {
    let (base, slots, factors) = index(names);
    let max = names.iter().map(String::len).max().unwrap();
    format!(
        "{}pub const fn from_name(name:&str)->Option<Self>{{match crate::names::candidate(name,&{slots:?},&{factors:?},{base},{max}){{Some(i)if name.eq_ignore_ascii_case(Self::spelling_at(i as usize))=>Some({value}),_=>None,}}}}",
        storage(names)
    )
}
pub fn enumeration(ty: &str, names: &[String], a32: bool) -> String {
    let mut out = format!("impl {ty}{{");
    for (i, name) in names.iter().enumerate() {
        writeln!(out, "pub const {name}:Self=Self({i});").unwrap()
    }
    if ty == "Mnemonic" && a32 {
        write!(
            out,
            "pub(super) const MAX_NAME:usize={};",
            names.iter().map(String::len).max().unwrap()
        )
        .unwrap()
    }
    let labels = names
        .iter()
        .map(|s| match ty {
            "Code" => s.clone(),
            "Mnemonic" if a32 => s.to_ascii_lowercase().replace('_', "."),
            _ => s.to_ascii_lowercase(),
        })
        .collect::<Vec<_>>();
    let value = if ty == "VReg" {
        "Self(i as u8)"
    } else {
        "Self(i)"
    };
    write!(out,"pub fn all()->impl ExactSizeIterator<Item=Self>{{(0..{}).map(Self)}}{}pub const fn name(self)->&'static str{{Self::spelling_at(self.0 as usize)}}}}",names.len(),lookup(&labels,value)).unwrap();
    out
}

use crate::model::Encoding;
fn groups<'a, R: std::ops::Deref<Target = Encoding>>(
    rows: &[&'a R],
    held: u32,
) -> (u32, BTreeMap<u32, Vec<&'a R>>) {
    let common = rows.iter().fold(!held, |m, r| m & r.mask);
    let mut groups = BTreeMap::<u32, Vec<&R>>::new();
    for r in rows {
        groups.entry(r.value & common).or_default().push(r)
    }
    (common, groups)
}

pub fn prefixes<R: std::ops::Deref<Target = Encoding>>(
    rows: Vec<&R>,
    bits: std::ops::Range<u32>,
    out: &mut String,
    mut emit: impl FnMut(u32, u32, &[&R]) -> String,
) {
    let shift = bits.start;
    let keys = u32::MAX >> (32 - bits.len());
    write!(out, "match word>>{shift}").unwrap();
    if bits.end < 32 {
        write!(out, "&{keys:#x}").unwrap();
    }
    out.push('{');
    let mut pending = vec![rows];
    while let Some(rows) = pending.pop() {
        let (mut mask, parts) = groups(&rows, !(keys << shift));
        // A pair such as B/BL can share one jump target and select the code locally.
        if rows.len() > 2 && parts.len() > 1 {
            pending.extend(parts.into_values().rev());
            continue;
        }
        if let [a, b] = rows.as_slice() {
            mask &= !(a.value ^ b.value);
        }
        let value = rows[0].value & mask;
        let target = emit(value, mask, &rows);
        // Range patterns send unrelated prefixes through a second decision tree.
        for prefix in 0..=keys {
            if prefix << shift & mask == value {
                write!(out, "{prefix:#x}=>{target},").unwrap()
            }
        }
    }
    out.push_str("_=>None}")
}

pub fn dispatch<R: std::ops::Deref<Target = Encoding>>(
    rows: &[&R],
    held: u32,
    out: &mut String,
    finish: &impl Fn(&R) -> String,
) {
    let (common, groups) = groups(rows, held);
    if groups.len() > 1 {
        out.push_str(&format!("match word&{common:#x}{{"));
        for (bits, g) in groups {
            out.push_str(&format!("{bits:#x}=>{{"));
            dispatch(&g, held | common, out, finish);
            out.push_str("},");
        }
        out.push_str("_=>None}");
        return;
    }
    for r in rows {
        let mask = r.mask & !held;
        let mut tests = vec![];
        if mask == u32::MAX {
            tests.push(format!("word=={:#x}", r.value))
        } else if mask != 0 {
            tests.push(format!("word&{mask:#x}=={:#x}", r.value & mask))
        }
        for &(m, v) in &r.excluded {
            tests.push(format!("word&{m:#x}!={v:#x}"))
        }
        let target = finish(r);
        if tests.is_empty() {
            out.push_str(&target);
            return;
        }
        out.push_str(&format!("if {}{{return {target};}}", tests.join("&&")));
    }
    out.push_str("None")
}

pub fn variants<'a>(names: impl IntoIterator<Item = &'a str>) -> String {
    names
        .into_iter()
        .map(|n| format!("Self::{n}"))
        .collect::<Vec<_>>()
        .join("|")
}

pub fn target_method(out: &mut String, names: &std::collections::BTreeSet<String>, a64: bool) {
    let attr = if a64 {
        "#[doc(hidden)]pub const"
    } else {
        "#[cfg(feature=\"alloc\")] pub(super)"
    };
    let body = variants(names.iter().map(String::as_str));
    writeln!(
        out,
        "impl Mnemonic{{{attr} fn takes_target(self)->bool{{matches!(self,{body})}}}}"
    )
    .unwrap();
}
