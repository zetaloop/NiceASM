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
        if expr["op"] == "!" && given.len() == 1 {
            if let Some(b) = expr["expr"]["value"]
                .as_str()
                .filter(|x| self.features.contains(x) || self.versions.contains(x))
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
        if choices
            .iter()
            .all(|c| !c.is_empty() && c.is_subset(&self.features))
        {
            self.alternatives.insert((given.clone(), choices));
        }
    }
    fn implications(&self) -> Rules<'a> {
        // Only the features named in a premise may satisfy its revision guards.
        let dependencies: Vec<_> = self
            .alternatives
            .iter()
            .filter_map(|(given, options)| {
                let seed = given & &self.features;
                given
                    .is_subset(&closure(seed.clone(), &self.revisions))
                    .then_some((seed, options))
            })
            .collect();
        // Arm ARM A1.5 and A2: these extensions use the SIMD&FP register file.
        let mut rules = Rules::from(
            [
                "FEAT_Crypto",
                "FEAT_BF16",
                "FEAT_DotProd",
                "FEAT_I8MM",
                "FEAT_RDM",
            ]
            .map(|x| (Set::from([x]), "FEAT_AdvSIMD")),
        );
        loop {
            let before = rules.len();
            for (given, options) in &dependencies {
                let common = if let [only] = options.as_slice() {
                    only.clone()
                } else {
                    options
                        .iter()
                        .map(|c| closure(given | c, &rules))
                        .reduce(|a, b| &a & &b)
                        .unwrap()
                };
                rules.extend(common.difference(given).map(|&f| (given.clone(), f)));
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

pub fn cpu_feature(name: &str) -> bool {
    !matches!(name, "FEAT_GICv3" | "FEAT_GICv3_NMI")
}
// A condition may refer to a capability with no dependency declaration in Features.json.
fn inputs<'a>(x: &'a Value, names: &mut Set<'a>) {
    match x["_type"].as_str() {
        Some("AST.BinaryOp") => {
            inputs(&x["left"], names);
            inputs(&x["right"], names)
        }
        Some("AST.UnaryOp") => inputs(&x["expr"], names),
        Some("AST.Function") if x["name"] == "IsFeatureImplemented" => {
            let name = x["arguments"][0]["value"].as_str().unwrap();
            if cpu_feature(name) {
                names.insert(name);
            }
        }
        _ => (),
    }
}
pub fn generate<'a>(doc: &'a Features, conditions: impl Iterator<Item = &'a Value>) -> String {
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
    for expr in conditions {
        inputs(expr, &mut d.features)
    }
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
    let n = d.features.len();
    // Only revisions used in exclusions need a bit in the runtime profile.
    let markers: Set = d
        .conflicts
        .iter()
        .filter_map(|&(a, _)| d.versions.contains(a).then_some(a))
        .collect();
    let names: Vec<_> = d.features.iter().chain(&markers).copied().collect();
    let ids: std::collections::BTreeMap<_, _> =
        names.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    let id = |name: &str| ids[name];
    let single: Vec<_> = names[..n]
        .iter()
        .map(|&f| closure(closure(Set::from([f]), &rules), &d.revisions))
        .collect();
    let mut out = String::from(
        "#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)] pub struct Feature(pub(super) u16);impl Feature{",
    );
    for (i, f) in names[..n].iter().enumerate() {
        writeln!(
            out,
            "pub const {}:Self=Self({i});",
            f[5..].to_ascii_uppercase()
        )
        .unwrap()
    }
    write!(out,"pub fn all()->impl ExactSizeIterator<Item=Self>{{(0..{n}).map(Self)}} pub(super) fn excludes(self)->&'static [u16]{{match self{{").unwrap();
    let mut offsets = vec![0];
    let mut implied = Vec::new();
    for (i, g) in single.iter().enumerate() {
        implied.extend(g.iter().filter_map(|f| ids.get(f).copied()));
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
                    .map(|k| k.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            )
            .unwrap();
        }
    }
    out.push_str("_=>&[],}}pub const fn name(self)->&'static str{match self.0{");
    for (i, name) in names[..n].iter().enumerate() {
        write!(out, "{i}=>{name:?},").unwrap();
    }
    out.push_str("_=>unreachable!(),}}}");
    write!(out,"pub(super) const WORDS:usize={};pub(super) static OFFSETS:[u16;{}]={offsets:?};pub(super) static IMPLIED:&[u16]=&{implied:?};pub(super) static COMBINED:&[(&[u16],u16)]=&[",names.len().div_ceil(64),offsets.len()).unwrap();
    for (guard, f) in rules {
        if guard.len() > 1 && guard.iter().all(|g| !single[id(g)].contains(f)) {
            write!(
                out,
                "(&{:?},{}),",
                guard.iter().map(|n| id(n)).collect::<Vec<_>>(),
                id(f)
            )
            .unwrap();
        }
    }
    out + "];"
}
