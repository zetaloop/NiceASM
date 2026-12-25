use crate::{a32_ops::Row, a32_slots::Slot, json::symbols, model::Isa};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};
pub fn target_method(out: &mut String, names: &BTreeSet<String>, a64: bool) {
    let attr = if a64 {
        "#[doc(hidden)]pub const"
    } else {
        "#[cfg(feature=\"alloc\")] pub(super)"
    };
    let body = crate::output::variants(names.iter().map(String::as_str));
    writeln!(
        out,
        "impl Mnemonic{{{attr} fn takes_target(self)->bool{{matches!(self,{body})}}}}"
    )
    .unwrap();
}
pub fn a32(rows: &[Row]) -> (Vec<String>, String) {
    let mut out = String::from("impl Code{pub(super) fn outside(self)->Mnemonic{match self{");
    let mut by_name = BTreeMap::<String, [Vec<&Row>; 2]>::new();
    let mut targets = BTreeSet::new();
    let mut comparisons = BTreeMap::new();
    let mut complements = BTreeMap::new();
    let mut shifts = BTreeMap::new();
    for r in rows {
        let thumb = r.form.isa == Isa::T32;
        let mut add = |n: &str| by_name.entry(n.into()).or_default()[usize::from(thumb)].push(r);
        add(&r.mnemonic);
        if let Some(n) = r.form.outside
            && n != r.mnemonic
        {
            add(n);
            writeln!(out, "Self::{}=>Mnemonic::{n},", r.name).unwrap();
        }
        if r.slots.last().is_some_and(|s| *s == Slot::Target) {
            targets.insert(r.mnemonic.clone());
        }
        let (base, suffix) = r.mnemonic.split_once('_').unwrap_or((&r.mnemonic, ""));
        for a in r.form.aliases {
            let alias = symbols(a).next().unwrap();
            match alias {
                "VACLE" | "VACLT" | "VCLE" | "VCLT" if !suffix.is_empty() => {
                    comparisons.insert(format!("{alias}_{suffix}"), r.mnemonic.clone());
                }
                "VAND" | "VORN" if suffix.starts_with('I') => {
                    let width = suffix[1..].parse::<u32>().unwrap();
                    complements.insert(format!("{alias}_{suffix}"), (r.mnemonic.clone(), width));
                }
                _ if alias.starts_with('V')
                    && symbols(a).last() == Some("0")
                    && alias.contains("SHR") =>
                {
                    shifts.insert(alias, base);
                }
                _ => (),
            }
        }
    }
    out.push_str("_=>self.mnemonic()}}}\nimpl Mnemonic{pub(super) fn reversed_comparison(self)->Option<Self>{match self{");
    let mut names = by_name.keys().cloned().collect::<BTreeSet<_>>();
    names.extend(["VEXT_16", "VEXT_32", "VEXT_64", "VPUSH", "VPOP"].map(String::from));
    for (n, base) in comparisons {
        writeln!(out, "Self::{n}=>Some(Self::{base}),").unwrap();
        names.insert(n);
    }
    out.push_str("_=>None}} pub(super) fn complement(self)->Option<(Self,u32)>{match self{");
    for (n, (base, w)) in complements {
        writeln!(out, "Self::{n}=>Some((Self::{base},{w})),").unwrap();
        names.insert(n);
    }
    out.push_str(
        "_=>None}} pub(super) fn shift_alias(self,amount:u64)->Option<Self>{match(self,amount){",
    );
    for n in &names {
        let Some((stem, ty)) = n.split_once('_') else {
            continue;
        };
        if stem == "VSHLL" && ty.starts_with(['U', 'S']) {
            let w = &ty[1..];
            writeln!(out, "(Self::{n},{w})=>Some(Self::VSHLL_I{w}),").unwrap();
        }
        if let Some(&base) = shifts.get(stem) {
            let target = if base == "VORR" {
                base.into()
            } else {
                format!("{base}_{ty}")
            };
            assert!(names.contains(&target), "{n} -> {target}");
            writeln!(out, "(Self::{n},0)=>Some(Self::{target}),").unwrap();
        }
    }
    out.push_str("_=>None}} pub(super) fn alias_only(self)->bool{matches!(self,");
    let mut names = names.into_iter().collect::<Vec<_>>();
    for stem in ["LSL", "LSR", "ASR", "ROR", "RRX"] {
        names.push(stem.into());
        names.push(format!("{stem}S"));
    }
    let mut offsets = vec![0];
    let mut codes = vec![];
    out += &crate::output::variants(
        names
            .iter()
            .filter(|n| !by_name.contains_key(*n))
            .map(String::as_str),
    );
    for n in &names {
        for group in by_name.entry(n.clone()).or_default() {
            group.sort_by_key(|r| (r.form.width == 32, r.form.group.ends_with("_nimm")));
            codes.extend(group.iter().map(|r| format!("Code::{}", r.name)));
            offsets.push(codes.len());
        }
    }
    assert!(codes.len() <= u16::MAX.into());
    writeln!(out,")}}pub(super) fn candidates(self,isa:Isa)->&'static [Code]{{static START:[u16;{}]={offsets:?};static CODES:[Code;{}]=[{}];let i=self.0 as usize*2+isa as usize;&CODES[START[i] as usize..START[i+1] as usize]}}}}",offsets.len(),codes.len(),codes.join(",")).unwrap();
    target_method(&mut out, &targets, false);
    (names, out)
}
