use serde_json::Value;
use std::{collections::BTreeSet, fmt::Write};
type Set<'a> = BTreeSet<&'a str>;
type Rules<'a> = BTreeSet<(Set<'a>, &'a str)>;

fn alternatives(expr: &Value, premise: bool) -> Vec<Set<'_>> {
    if expr["_type"] == "AST.Identifier" {
        return vec![Set::from([expr["value"].as_str().unwrap()])];
    }
    let parts = || {
        (
            alternatives(&expr["left"], premise),
            alternatives(&expr["right"], premise),
        )
    };
    match expr["op"].as_str() {
        Some("||") => {
            let (mut a, b) = parts();
            a.extend(b);
            a
        }
        Some("&&") => {
            let (a, b) = parts();
            a.iter()
                .flat_map(|x| b.iter().map(move |y| x | y))
                .collect()
        }
        _ if premise => vec![],
        _ => vec![Set::new()],
    }
}
fn closure<'a>(mut known: Set<'a>, rules: &Rules<'a>) -> Set<'a> {
    loop {
        let count = known.len();
        for (guard, name) in rules {
            if guard.is_subset(&known) {
                known.insert(name);
            }
        }
        if known.len() == count {
            return known;
        }
    }
}
#[derive(Default)]
struct Dependencies<'a> {
    features: Set<'a>,
    versions: Set<'a>,
    conflicts: BTreeSet<(&'a str, &'a str)>,
    revisions: Rules<'a>,
    alternatives: BTreeSet<(Set<'a>, Vec<Set<'a>>)>,
}
impl<'a> Dependencies<'a> {
    fn add(&mut self, given: &Set<'a>, expr: &'a Value) {
        if expr["op"] == "&&" {
            self.add(given, &expr["left"]);
            self.add(given, &expr["right"]);
            return;
        }
        if !given
            .iter()
            .all(|f| self.features.contains(f) || self.versions.contains(f))
        {
            return;
        }
        if expr["op"] == "!" && given.len() == 1 && given.is_subset(&self.features) {
            if let Some(b) = expr["expr"]["value"]
                .as_str()
                .filter(|x| self.features.contains(x))
            {
                let &a = given.first().unwrap();
                self.conflicts.extend([(a, b), (b, a)]);
            }
            return;
        }
        let choices = alternatives(expr, false);
        if let [one] = choices.as_slice() {
            self.revisions.extend(
                one.intersection(&self.versions)
                    .map(|&f| (given.clone(), f)),
            );
        }
        if !given.is_disjoint(&self.features)
            && choices
                .iter()
                .all(|c| !c.is_empty() && c.is_subset(&self.features))
        {
            self.alternatives.insert((given.clone(), choices));
        }
    }
    fn implications(&self) -> Rules<'a> {
        let mut rules: Rules = [
            "FEAT_Crypto",
            "FEAT_BF16",
            "FEAT_DotProd",
            "FEAT_I8MM",
            "FEAT_RDM",
        ]
        .map(|x| (Set::from([x]), "FEAT_AdvSIMD"))
        .into();
        loop {
            let before = rules.len();
            for (given, options) in &self.alternatives {
                let seed = given & &self.features;
                // Revision guards only apply if the premise itself implies the revision.
                if seed != *given
                    && !given.is_subset(&closure(seed.clone(), &(&self.revisions | &rules)))
                {
                    continue;
                }
                let common = if let [only] = options.as_slice() {
                    only.clone()
                } else {
                    options
                        .iter()
                        .map(|c| closure(&seed | c, &rules))
                        .reduce(|a, b| &a & &b)
                        .unwrap()
                };
                rules.extend(common.difference(&seed).map(|&f| (seed.clone(), f)));
            }
            if rules.len() == before {
                return rules;
            }
        }
    }
}
#[derive(serde::Deserialize)]
pub struct Features {
    parameters: Vec<Parameter>,
}

#[derive(serde::Deserialize)]
struct Parameter {
    name: String,
    constraints: Vec<Value>,
}

pub fn generate(doc: &Features) -> String {
    let params = &doc.parameters;
    let (features, versions) = params
        .iter()
        .map(|p| p.name.as_str())
        .partition(|n| n.starts_with("FEAT_"));
    let mut d = Dependencies {
        features,
        versions,
        ..Default::default()
    };
    for c in params.iter().flat_map(|p| &p.constraints) {
        if c["op"] == "==>" || c["op"] == "<=>" {
            for given in alternatives(&c["left"], true) {
                d.add(&given, &c["right"]);
            }
        }
        if c["op"] == "<=>" {
            for given in alternatives(&c["right"], true) {
                d.add(&given, &c["left"]);
            }
        }
    }
    let rules = d.implications();
    let names: Vec<_> = d.features.iter().copied().collect();
    let id = |name: &str| names.binary_search(&name).unwrap();
    let n = names.len();
    let single: Vec<_> = names
        .iter()
        .map(|&f| closure(Set::from([f]), &rules))
        .collect();
    let mut out = String::from(
        "#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)] pub struct Feature(pub(super) u16);impl Feature{",
    );
    for (i, f) in names.iter().enumerate() {
        writeln!(
            out,
            "pub const {}:Self=Self({i});",
            f[5..].to_ascii_uppercase()
        )
        .unwrap()
    }
    write!(out,"pub fn all()->impl ExactSizeIterator<Item=Self>{{(0..{n}).map(Self)}} pub(super) fn excludes(self)->&'static [Self]{{match self{{").unwrap();
    let mut offsets = vec![0];
    let mut implied = Vec::new();
    for (i, g) in single.iter().enumerate() {
        implied.extend(g.iter().map(|f| format!("Feature({})", id(f))));
        offsets.push(implied.len());
        let conflicts: BTreeSet<_> = d
            .conflicts
            .iter()
            .filter(|(a, _)| g.contains(a))
            .map(|(_, b)| id(b))
            .collect();
        if !conflicts.is_empty() {
            write!(
                out,
                "Self({i})=>&[{}],",
                conflicts
                    .into_iter()
                    .map(|k| format!("Self({k})"))
                    .collect::<Vec<_>>()
                    .join(",")
            )
            .unwrap();
        }
    }
    out.push_str("_=>&[],}}pub const fn name(self)->&'static str{match self.0{");
    for (i, name) in names.iter().enumerate() {
        write!(out, "{i}=>{name:?},").unwrap();
    }
    out.push_str("_=>unreachable!(),}}}");
    write!(out,"pub(super) const WORDS:usize={};pub(super) static OFFSETS:[u16;{}]={offsets:?};pub(super) static IMPLIED:&[Feature]=&[{}];pub(super) static COMBINED:&[(&[Feature],Feature)]=&[",n.div_ceil(64),offsets.len(),implied.join(",")).unwrap();
    for (guard, f) in rules {
        if guard.len() > 1 && guard.iter().all(|g| !single[id(g)].contains(f)) {
            write!(
                out,
                "(&[{}],Feature({})),",
                guard
                    .iter()
                    .map(|n| format!("Feature({})", id(n)))
                    .collect::<Vec<_>>()
                    .join(","),
                id(f)
            )
            .unwrap();
        }
    }
    out + "];"
}
