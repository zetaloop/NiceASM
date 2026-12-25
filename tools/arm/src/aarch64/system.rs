mod access;
mod bindings;
pub use access::generate as accesses;

use super::encoding::Code;
use crate::{
    json::{digits, symbols},
    requirements::Requirement,
    system::{self as sysreg, Registers},
    trace::{self, Trace},
};
use serde_json::Value;
use std::{collections::BTreeMap, fmt::Write};
const FIELDS: [&str; 5] = ["op0", "op1", "CRn", "CRm", "op2"];
const WIDTHS: [usize; 5] = [2, 3, 4, 4, 3];
pub struct Access<'a> {
    pub mode: usize,
    pub accessor: &'a Value,
    pub reg: &'a Value,
    pub index: usize,
}
pub struct Register<'a> {
    pub name: String,
    pub raw: usize,
    pub flags: u8,
    pub access: Vec<Access<'a>>,
    pub etm: Option<Trace>,
}
pub struct Pstate<'a> {
    pub variant: String,
    pub name: &'a str,
    pub register: String,
    pub bits: u32,
    pub mask: u32,
    pub required: Requirement,
}
pub struct Operation<'a> {
    pub accessor: &'a Value,
    pub family: &'a str,
    pub name: &'a str,
    pub raw: usize,
    pub usage: &'static str,
    pub required: Requirement,
}
pub struct Bank<'a> {
    pub regs: Vec<Register<'a>>,
    pub fields: Vec<Pstate<'a>>,
    pub operations: Vec<Operation<'a>>,
}
impl<'a> Bank<'a> {
    pub fn new(regs: &Registers<'a>, codes: &[Code], rules: &Value) -> Self {
        let fields_by_name: BTreeMap<_, _> = rules["pstatefield_option"]["choices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|choice| {
                let id = choice["symbols"][0]["rule_id"].as_str().unwrap();
                let rule = &rules[id];
                (
                    rule["symbols"]["symbols"][0]["value"].as_str().unwrap(),
                    Requirement::condition(&rule["condition"]),
                )
            })
            .collect();
        let mut entries = BTreeMap::new();
        let mut operations = vec![];
        let mut fields = vec![];
        let mut families = BTreeMap::new();
        for code in codes
            .iter()
            .filter(|r| matches!(r.form.group, "systeminstrs" | "syspairinstrs"))
        {
            for a in code.form.aliases {
                let mut s = symbols(a);
                let family = s.next().unwrap();
                families.insert(
                    family,
                    (
                        code.value as usize >> 21 & 3,
                        s.any(|x| x.contains("optional_")),
                    ),
                );
            }
        }
        for (&(state, _), &r) in &regs.entries {
            if state != "AArch64" {
                continue;
            }
            for a in r["accessors"].as_array().into_iter().flatten() {
                let Some(op) = a["name"].as_str().and_then(|s| s.strip_prefix("A64.")) else {
                    continue;
                };
                if let Some(mode) = ["MRS", "MSRregister", "MRRS", "MSRRregister"]
                    .iter()
                    .position(|s| *s == op)
                {
                    sysreg::selectors(a, &FIELDS, &WIDTHS, |name, raw, index| {
                        assert!(raw & 0x8000 != 0);
                        let item = entries
                            .entry((raw, name.clone()))
                            .or_insert_with(|| Register {
                                name,
                                raw,
                                flags: 0,
                                access: vec![],
                                etm: None,
                            });
                        item.flags |= 1 << (mode % 2);
                        item.access.push(Access {
                            mode,
                            reg: r,
                            accessor: a,
                            index,
                        })
                    });
                    continue;
                }
                if op == "MSRimmediate" {
                    for piece in a["encoding"].as_array().unwrap() {
                        let mut selector = String::new();
                        for (k, n) in FIELDS[1..].iter().zip(&WIDTHS[1..]) {
                            let val = &piece["encodings"][k];
                            if val.is_null() {
                                selector.push_str(&"x".repeat(*n))
                            } else {
                                selector.push_str(digits(val))
                            }
                        }
                        let (mask, bits) = crate::json::pattern(5, &selector);
                        let name = piece["asmvalue"].as_str().unwrap();
                        let variant = name
                            .chars()
                            .enumerate()
                            .map(|(i, c)| {
                                if i == 0
                                    || name
                                        .as_bytes()
                                        .get(i + 1)
                                        .is_some_and(u8::is_ascii_lowercase)
                                {
                                    c
                                } else {
                                    c.to_ascii_lowercase()
                                }
                            })
                            .collect();
                        fields.push(Pstate {
                            variant,
                            name,
                            register: r["name"].as_str().unwrap().to_ascii_uppercase(),
                            mask,
                            bits,
                            required: fields_by_name[name].clone(),
                        })
                    }
                    continue;
                }
                if let Some(&(space, optional)) = families.get(op) {
                    let mut data = false;
                    let mut named = false;
                    sysreg::visit_fields(r, &mut |v, _, condition| {
                        data |= v["_type"] != "Fields.Reserved";
                        named |= v["_type"] == "Fields.Field" && condition.is_none()
                    });
                    for piece in a["encoding"].as_array().unwrap() {
                        let mut raw = space;
                        for (k, w) in FIELDS[1..].iter().zip(&WIDTHS[1..]) {
                            raw = raw << w | sysreg::bits(&piece["encodings"][k], 0)
                        }
                        let name = piece["asmvalue"].as_str().unwrap_or("");
                        let usage = if !data {
                            "Absent"
                        } else if optional && (name.is_empty() || !named) {
                            "Optional"
                        } else {
                            "Required"
                        };
                        operations.push(Operation {
                            family: op,
                            accessor: a,
                            raw,
                            name,
                            usage,
                            required: Requirement::access(r, a, 0),
                        })
                    }
                }
            }
        }
        let mut rows: Vec<_> = entries.into_values().collect();
        for t in trace::registers() {
            let raw = t.selector();
            let flags = u8::from(t.allows(false)) + 2 * u8::from(t.allows(true));
            if let Some(row) = rows.iter_mut().find(|r| r.raw == raw) {
                assert_eq!(row.flags, flags);
                row.etm = Some(t)
            } else {
                rows.push(Register {
                    name: t.name.clone(),
                    raw,
                    flags,
                    access: vec![],
                    etm: Some(t),
                })
            }
        }
        rows.sort_by_key(|r| r.raw);
        let mut previous = 0;
        let (mut regs, other): (Vec<_>, Vec<_>) = rows
            .into_iter()
            .partition(|r| std::mem::replace(&mut previous, r.raw) != r.raw);
        regs.extend(other);
        operations.sort_by_key(|o| o.raw);
        Self {
            regs,
            fields,
            operations,
        }
    }
    pub fn emit(&self) -> String {
        let mut out = String::from(
            "use super::super::{Mnemonic,SysOp,SysReg,system::RegisterUse};impl SysReg{",
        );
        let mut pages = [0; 512];
        let mut masks = vec![[0u64; 2]];
        let mut starts = vec![0];
        let mut alt = String::new();
        let mut prev = 0;
        for (i, r) in self.regs.iter().enumerate() {
            writeln!(
                out,
                "pub const {}:Self=Self({i});",
                r.name.to_ascii_uppercase()
            )
            .unwrap();
            let raw = r.raw;
            if raw <= prev {
                write!(alt, "{raw} if access&{}==access=>SysReg({i}),", r.flags).unwrap();
                continue;
            }
            prev = raw;
            let page = &mut pages[(raw & 0x7fff) >> 6];
            if *page == 0 {
                *page = starts.len();
                starts.push(i);
                masks.push([0, 0])
            }
            for (b, mask) in masks[*page].iter_mut().enumerate() {
                if r.flags & (1 << b) != 0 {
                    *mask |= 1 << (raw & 63)
                }
            }
        }
        let n = self.regs.len();
        let raw = self.regs.iter().map(|r| r.raw).collect::<Vec<_>>();
        let access = self.regs.iter().map(|r| r.flags).collect::<Vec<_>>();
        let length = starts.len();
        write!(out,"}}pub(crate)static REGISTERS:[u16;{n}]={raw:?};pub(crate)static ACCESS:[u8;{n}]={access:?};pub(crate)static PAGES:[u8;512]={pages:?};pub(crate)static STARTS:[u16;{length}]={starts:?};pub(crate)const fn alternate(raw:u16,access:u8)->SysReg{{match raw{{{alt}_=>SysReg(raw)}}}}").unwrap();
        for (i, name) in ["READABLE", "WRITABLE"].iter().enumerate() {
            write!(
                out,
                "pub(crate)static {name}:[u64;{length}]={:?};",
                masks.iter().map(|m| m[i]).collect::<Vec<_>>()
            )
            .unwrap()
        }
        out += &text("name", self.regs.iter().map(|r| r.name.clone()).collect());
        out += &self.pstate();
        out += &bindings::emit(self);
        out.push_str("impl SysOp{");
        let mut ids = vec![];
        let mut labels = vec![];
        let mut spell = String::new();
        for (i, o) in self.operations.iter().enumerate() {
            let name = if o.name.is_empty() {
                o.family.to_owned()
            } else {
                format!("{}_{}", o.family, o.name)
            };
            writeln!(out, "pub const {name}:Self=Self({i});").unwrap();
            labels.push(if o.name.is_empty() {
                name
            } else {
                o.name.into()
            });
            ids.push(o.raw);
            write!(spell, "(Mnemonic::{},RegisterUse::{}),", o.family, o.usage).unwrap()
        }
        let n = ids.len();
        write!(out,"}}pub(crate)static OPERATIONS:[u16;{n}]={ids:?};pub(crate)static SPELLINGS:[(Mnemonic,RegisterUse);{n}]=[{spell}];").unwrap();
        out + &text("operation_name", labels)
    }
    fn pstate(&self) -> String {
        let mut variants = String::new();
        let mut labels = String::new();
        let mut values = String::new();
        let mut regs = String::new();
        let mut encode = String::new();
        for p in &self.fields {
            let v = &p.variant;
            write!(variants, "{v},").unwrap();
            write!(values, "Self::{v},").unwrap();
            write!(labels, "Self::{v}=>{:?},", p.name).unwrap();
            write!(regs, "Self::{v}=>SysReg::{},", p.register).unwrap();
            write!(encode, "Self::{v}=>({:#x},{:#x}),", p.bits, p.mask).unwrap()
        }
        let (grid, ids) = crate::output::intern((0..64).map(|i| {
            (0..16)
                .map(|k| {
                    let w = (i >> 3) << 16 | 4 << 12 | k << 8 | (i & 7) << 5;
                    self.fields
                        .iter()
                        .find(|p| w & p.mask == p.bits)
                        .map_or_else(
                            || "None".into(),
                            |p| format!("Some(PstateField::{})", p.variant),
                        )
                })
                .collect::<Vec<_>>()
        }));
        format!(
            "#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)]#[repr(u8)]pub enum PstateField{{{variants}}}impl PstateField{{pub const fn name(self)->&'static str{{match self{{{labels}}}}}#[cfg(feature=\"alloc\")]pub(crate)fn from_spelling(s:&str,op:Mnemonic)->Option<Self>{{[{values}].into_iter().find(|f|f.spelling(op).eq_ignore_ascii_case(s))}}pub const fn register(self)->SysReg{{match self{{{regs}}}}}pub(crate)const fn encoding(self)->(u32,u32){{match self{{{encode}}}}}pub(crate)const fn read(word:u32)->Option<Self>{{const ROW:[u8;64]={ids:?};const GRID:[[Option<PstateField>;16];{}]=[{}];GRID[ROW[((word>>13&56)|(word>>5&7))as usize]as usize][(word>>8&15)as usize]}}}}",
            grid.len(),
            grid.iter()
                .map(|row| format!("[{}]", row.join(",")))
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}
fn text(name: &str, values: Vec<String>) -> String {
    format!(
        "pub(crate)fn {name}(index:u16)->&'static str{{{}spelling_at(index as usize)}}",
        crate::output::storage(&values)
    )
}
