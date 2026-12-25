use crate::system::Registers;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Field {
    Named(String),
    Mask(u64),
}
impl From<&str> for Field {
    fn from(name: &str) -> Self {
        Self::Named(name.into())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Test {
    pub reg: String,
    pub field: Field,
    pub op: &'static str,
    pub value: usize,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Term {
    Feature(String, bool),
    Test(Test),
    Resource,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Requirement(pub Vec<BTreeSet<Term>>);
impl Requirement {
    pub fn yes() -> Self {
        Self(vec![BTreeSet::new()])
    }
    pub fn term(t: Term) -> Self {
        Self(vec![BTreeSet::from([t])])
    }
    pub fn feature(name: &str) -> Self {
        Self::term(Term::Feature(
            name.trim_start_matches("FEAT_").to_ascii_uppercase(),
            true,
        ))
    }
    pub fn test(reg: &str, field: impl Into<Field>, op: &'static str, value: usize) -> Self {
        Self::term(Term::Test(Test {
            reg: reg.into(),
            field: field.into(),
            op,
            value,
        }))
    }
    pub fn resource() -> Self {
        Self::term(Term::Resource)
    }
    fn reduce(mut self) -> Self {
        self.0.sort();
        self.0.dedup();
        let all = &self.0;
        let mut paths: Vec<_> = all
            .iter()
            .filter(|a| !all.iter().any(|b| b.len() < a.len() && b.is_subset(a)))
            .cloned()
            .collect();
        paths.sort_by_key(|g| g.iter().any(|t| !matches!(t, Term::Feature(..))));
        Self(paths)
    }
    pub fn or(mut self, b: Self) -> Self {
        self.0.extend(b.0);
        self.reduce()
    }
    pub fn and(self, b: Self) -> Self {
        Self(
            self.0
                .iter()
                .flat_map(|x| b.0.iter().map(move |y| x | y))
                .collect(),
        )
        .reduce()
    }
    pub fn assume(mut self, known: impl Fn(&Term) -> bool) -> Self {
        for path in &mut self.0 {
            path.retain(|t| !known(t))
        }
        self.reduce()
    }
    pub fn condition(x: &Value) -> Self {
        let a = &x["left"];
        let b = &x["right"];
        match x["op"].as_str() {
            Some("&&") => Self::condition(a).and(Self::condition(b)),
            Some("||") => Self::condition(a).or(Self::condition(b)),
            Some("!") => {
                let result = Self::condition(&x["expr"]);
                let [g] = result.0.as_slice() else {
                    panic!("{x}")
                };
                assert_eq!(g.len(), 1);
                let Term::Feature(name, v) = g.first().unwrap() else {
                    panic!("{x}")
                };
                Self::term(Term::Feature(name.clone(), !*v))
            }
            Some("==" | "!=" | ">") => {
                let field = if a["name"] == "UInt" {
                    &a["arguments"][0]
                } else {
                    a
                };
                assert_eq!(field["_type"], "Types.Field");
                let field = &field["value"];
                let value = b["value"]
                    .as_u64()
                    .unwrap_or_else(|| u64::from_str_radix(crate::json::digits(b), 2).unwrap());
                Self::test(
                    field["name"].as_str().unwrap(),
                    field["field"].as_str().unwrap(),
                    if x["op"] == ">" {
                        ">"
                    } else if x["op"] == "!=" {
                        "!="
                    } else {
                        "=="
                    },
                    value as usize,
                )
            }
            None if x["_type"] == "AST.Bool" => {
                if x["value"] == true {
                    Self::yes()
                } else {
                    Self::default()
                }
            }
            _ => {
                let arg = x["arguments"][0]["value"].as_str().unwrap_or_default();
                match x["name"].as_str() {
                    Some("IsFeatureImplemented") if crate::cpu::cpu_feature(arg) => {
                        Self::feature(arg)
                    }
                    Some("HaveEL") => Self::feature(arg),
                    Some("IsHighestEL") => ((arg[2..].parse::<u8>().unwrap() + 1)..=3)
                        .fold(Self::feature(arg), |r, n| {
                            r.and(Self::term(Term::Feature(format!("EL{n}"), false)))
                        }),
                    Some(
                        "ImpDefBool"
                        | "HaveELUsingSecurityState"
                        | "IsG1ActivityMonitorImplemented"
                        | "IsG1ActivityMonitorOffsetImplemented"
                        | "IsFeatureImplemented",
                    ) => Self::resource(),
                    _ => panic!("unknown condition {x}"),
                }
            }
        }
    }
    pub fn access(reg: &Value, a: &Value, index: usize) -> Self {
        Self::condition(&reg["condition"])
            .and(Self::condition(&a["condition"]))
            .and(extent(a, index))
    }
}
pub fn extent(a: &Value, index: usize) -> Requirement {
    use Requirement as R;
    if a["indexes"].is_null() {
        return R::yes();
    }
    fn matches(x: &Value, i: usize) -> bool {
        if x["op"] == "||" {
            matches(&x["left"], i) || matches(&x["right"], i)
        } else {
            assert_eq!(x["op"], "==");
            x["right"]["value"] == i
        }
    }
    for branch in a["access"]["access"].as_array().unwrap() {
        if branch["access"]["name"] != "Undefined" {
            break;
        }
        let x = &branch["condition"];
        let mut rhs = &x["right"];
        if x["op"] == "!"
            && x["expr"]["op"] == "IN"
            && !x["expr"]["right"]["values"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v["value"] == index)
        {
            return R::default();
        }
        let count = |v: &Value| v["value"].as_str().is_some_and(|k| k.starts_with("NUM_"));
        if x["op"] == "&&" && rhs["op"] == "<" && count(&rhs["left"]) && matches(&x["left"], index)
            || x["op"] == "||"
                && x["left"]["right"]["op"] == ">="
                && count(&x["left"]["right"]["right"])
        {
            return R::resource();
        }
        if x["op"] != ">=" {
            continue;
        }
        if rhs["_type"] == "AST.Integer"
            && x["left"]["value"] == a["index_variable"]
            && index >= rhs["value"].as_u64().unwrap() as usize
        {
            return R::default();
        }
        let mut n = index;
        if rhs["op"] == "*" {
            n /= rhs["right"]["value"].as_u64().unwrap() as usize;
            rhs = &rhs["left"]
        }
        if !count(rhs) {
            continue;
        }
        let Some(name) = rhs["value"].as_str().unwrap().strip_prefix("NUM_TRACE_") else {
            return R::resource();
        };
        let field = match name {
            "ADDRESS_COMPARATOR_PAIRS" => "NUMACPAIRS",
            "CONTEXT_IDENTIFIER_COMPARATORS" => "NUMCIDC",
            "VIRTUAL_CONTEXT_IDENTIFIER_COMPARATORS" => "NUMVMIDC",
            "RESOURCE_SELECTOR_PAIRS" => {
                n -= 1;
                "NUMRSPAIR"
            }
            "SINGLE_SHOT_COMPARATOR_CONTROLS" => "NUMSSCC",
            "COUNTERS" => "NUMCNTR",
            "EXTERNAL_INPUT_SELECTOR_RESOURCES" => "NUMEXTINSEL",
            _ => panic!("{name}"),
        };
        return R::test(
            if matches!(field, "NUMCNTR" | "NUMEXTINSEL") {
                "TRCIDR5"
            } else {
                "TRCIDR4"
            },
            field,
            ">",
            n,
        );
    }
    R::yes()
}
#[derive(Default)]
pub struct Config(pub Vec<Vec<Test>>);
impl Config {
    pub fn id(&mut self, t: Vec<Test>) -> usize {
        if let Some(i) = self.0.iter().position(|v| v == &t) {
            return i;
        }
        self.0.push(t);
        self.0.len() - 1
    }
    pub fn emit(&self, regs: &Registers, vis: &str) -> String {
        let mut out = format!(
            "{vis}fn config(id:u8,mut read:impl FnMut(SysReg)->Option<u64>)->Option<bool>{{match id{{"
        );
        for (i, tests) in self.0.iter().enumerate() {
            let mut groups = BTreeMap::<&str, Vec<String>>::new();
            for t in tests {
                let bits = match &t.field {
                    Field::Named(name) => regs.fields("AArch64", &t.reg)[name.as_str()],
                    Field::Mask(mask) => *mask,
                };
                let n = (t.value as u64) << bits.trailing_zeros();
                groups
                    .entry(&t.reg)
                    .or_default()
                    .push(format!("(v&{bits:#x}){}{n}", t.op))
            }
            let body = groups
                .into_iter()
                .map(|(name, terms)| format!("read(SysReg::{name}).map(|v|{})", terms.join("&&")))
                .reduce(|a, b| format!("crate::arm::barrier::and({a},||{b})"))
                .unwrap_or_else(|| "None".into());
            writeln!(out, "{i}=>{body},").unwrap()
        }
        out + "_=>unreachable!(),}}"
    }
}
