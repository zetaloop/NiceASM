use crate::{
    a64::Code,
    a64_slots::{Class, Slot},
    bank::Bank,
    layout::Layouts,
    output::Arms,
    system,
};
use std::fmt::Write;
#[derive(PartialEq, Clone, Copy)]
pub enum Kind {
    Ordinary,
    Exclusive,
    Block,
    Gcs,
    Compare,
    Update,
}
pub struct Transfer {
    pub bytes: u32,
    pub kind: Kind,
    pub pair: bool,
    pub load: bool,
    pub vector: bool,
}
impl Class {
    pub fn bits(self) -> u32 {
        match self {
            Self::B => 8,
            Self::H => 16,
            Self::W | Self::S => 32,
            Self::X | Self::D => 64,
            Self::Q => 128,
            _ => unreachable!(),
        }
    }
}
impl Code<'_> {
    pub fn transfer(&self) -> Option<Transfer> {
        use Kind::*;
        let f = self.form;
        let m = f.mnemonic;
        let g = f.group;
        if self.lanes()
            || !matches!(self.slots.last(), Some(Slot::Memory(_))) && g != "loadlit"
            || m.starts_with("PRF")
            || m == "RPRFM"
        {
            return None;
        }
        let kind = match g {
            "memop" if m.contains("64B") => Block,
            "memop" if m.starts_with("LDAPR") => Ordinary,
            "memop" | "memop_unpriv" | "memop_128" => Update,
            "ldst_gcs" => Gcs,
            _ if g.starts_with("ldstexcl") => Exclusive,
            _ if g.contains("comswap") => Compare,
            _ => Ordinary,
        };
        let load = m.starts_with("LD");
        let pair = g.starts_with("ldstpair")
            || matches!(
                g,
                "ldiappstilp" | "ldstexclp" | "ldstnapair_offs" | "memop_128"
            )
            || g.contains("comswappr");
        let class = match self.slots[usize::from(kind == Exclusive && !load)] {
            Slot::Reg(c, _) | Slot::Stack(c, _) => c,
            Slot::List(_) => Class::V,
            _ => panic!("{}", self.name),
        };
        let vector = !matches!(class, Class::W | Class::X);
        let bytes = if kind == Block {
            64
        } else if class == Class::V {
            0
        } else if matches!(m, "LDPSW" | "LDRSW") {
            4
        } else if f.has("size") && !pair && !vector {
            1 << f.read(self, "size")
        } else {
            class.bits() / 8
        };
        Some(Transfer {
            kind,
            bytes,
            pair,
            load,
            vector,
        })
    }
}
impl Transfer {
    fn vector(&self) -> String {
        if self.bytes == 0 && !self.load {
            "Store(64<<((word>>30)&1))".into()
        } else if !self.load {
            format!("Store({})", self.bytes * 8)
        } else if self.kind == Kind::Update {
            format!("Exchange({})", self.bytes * 8)
        } else {
            "Load".into()
        }
    }
    fn emit(&self, r: &Code, l: &mut Layouts) -> String {
        let f = r.form;
        let m = f.mnemonic;
        let g = f.group;
        let bytes = self.bytes;
        let load = self.load;
        let addr = match r.slots.last().unwrap() {
            Slot::Target => "MemoryAddress::Literal(inst.target)".into(),
            s => {
                let base = format!(
                    "{{let Operand::Memory(m)=const{{{}}}.read(inst)else{{unreachable!()}};m}}",
                    l.slot(s)
                );
                match m {
                    "LDGM" | "STGM" | "STZGM" | "LDG" => {
                        let block = match m {
                            "LDG" => "Bytes(16)",
                            "STZGM" => "DczidBs",
                            _ => "GmidBs",
                        };
                        format!("MemoryAddress::Aligned{{base:{base},size:BlockSize::{block}}}")
                    }
                    _ if g == "ldst_pac" => format!("MemoryAddress::Authenticated({base})"),
                    _ => format!("MemoryAddress::Base({base})"),
                }
            }
        };
        if matches!(self.kind, Kind::Compare | Kind::Update) {
            let compare = self.kind == Kind::Compare;
            let op = if compare { "CompareExchange" } else { "Update" };
            let checked = if m.starts_with("RCW") { "Checked" } else { "" };
            let zero = if self.pair || self.vector {
                "false"
            } else if compare {
                "(inst.fields>>16)&31==31"
            } else {
                "inst.fields&31==31"
            };
            let n = bytes << u32::from(self.pair);
            let acquire = f.fixed("A") != 0;
            let release = f.fixed("R") != 0;
            return format!(
                "Plan::Fixed({addr},Transfer::atomic({n},MemoryOperation::{checked}{op},{acquire},{release},{zero}))"
            );
        }
        let operation = match self.kind {
            Kind::Block => "Block",
            Kind::Gcs => "Gcs",
            Kind::Exclusive => "Exclusive",
            _ => "Transfer",
        };
        let order = if m.starts_with("LDLAR") {
            "LimitedAcquire"
        } else if m.starts_with("STLLR") {
            "LimitedRelease"
        } else if m.starts_with("STL") || m == "STILP" {
            "Release"
        } else if m.starts_with("LDA") || m == "LDIAPP" {
            if m.starts_with("LDAP") && m != "LDAP" || m == "LDIAPP" {
                "AcquireRcpc"
            } else {
                "Acquire"
            }
        } else {
            "Relaxed"
        };
        let range = match m {
            "LDGM" | "STGM" => "TagBlock".into(),
            "STZGM" => "DataBlock{element_bytes:16}".into(),
            "LDG" | "STG" => "Tags(1)".into(),
            "ST2G" => "Tags(2)".into(),
            "STZG" => "contiguous(16,1,1)".into(),
            "STZ2G" => "contiguous(16,2,1)".into(),
            _ if bytes == 0 => {
                let layout = if g.starts_with("asisdlse") {
                    format!(
                        "Some(({},8<<((inst.fields>>{})&1)))",
                        m.as_bytes()[2] - b'0',
                        f.pos("Q")
                    )
                } else {
                    "None".into()
                };
                format!("list(const{{{}}}.read(inst),{layout})", l.slot(&r.slots[0]))
            }
            _ if self.pair => format!("contiguous({bytes},2,1)"),
            _ => format!("single({bytes})"),
        };
        let tagged = if matches!(m, "STZGM" | "STZG" | "STZ2G" | "STGP") {
            ".tagged()"
        } else {
            ""
        };
        format!(
            "Plan::Fixed({addr},Transfer::direct(MemoryRange::{range},MemoryOperation::{operation},MemoryOrder::{order},{load}){tagged})"
        )
    }
}
pub fn generate(rows: &[Code], bank: &Bank, l: &mut Layouts) -> (String, String) {
    let mut zero = String::new();
    for o in &bank.operations {
        let mut block = None;
        system::actions(&o.accessor["access"], &mut |x| {
            if x["name"] != "AArch64_MemZero" {
                return;
            }
            let kind = x["arguments"][1]["value"].as_str().unwrap();
            let size = if matches!(kind, "CacheType_TagWrite" | "CacheType_TagZero") {
                "DczidTbs"
            } else {
                "DczidBs"
            };
            let payload = if matches!(kind, "CacheType_Data" | "CacheType_Data_Tag") {
                "DataBlock{element_bytes:1}"
            } else {
                "TagBlock"
            };
            let tag = if kind == "CacheType_Data_Tag" {
                ".tagged()"
            } else {
                ""
            };
            let desc = (size, payload, tag);
            assert!(block.replace(desc).is_none_or(|last| last == desc));
        });
        if let Some((size, payload, tag)) = block {
            write!(zero,"super::SysOp::{}_{}=>(BlockSize::{size},Transfer::direct(MemoryRange::{payload},MemoryOperation::Transfer,MemoryOrder::Relaxed,false){tag}),",o.family,o.name).unwrap()
        }
    }
    let mut plans = Arms::default();
    let mut vectors = Arms::default();
    for r in rows {
        let expr = if r.mops().is_some() {
            "Plan::Mops".into()
        } else if r.transition().is_some() {
            "Plan::Transition".into()
        } else if r.gcs().is_some() {
            "Plan::Guarded".into()
        } else if matches!(r.form.group, "systemmove" | "systemmovepr") {
            "Plan::System".into()
        } else if r.form.group == "systeminstrs" {
            format!(
                "{{let(size,transfer)=match super::SysOp::read(inst.fields){{{zero}op=>return super::effects::gcs::Gcs::system(op).map(Plan::GuardedSystem)}};let base=super::effects::general::Field::X(0).register(inst.fields).into();Plan::Fixed(MemoryAddress::Aligned{{base,size}},transfer)}}"
            )
        } else if r.lanes() && r.form.mnemonic != "ADR" {
            if r.slots.len() == 2 {
                "Plan::Whole"
            } else {
                "Plan::Predicated"
            }
            .into()
        } else if let Some(t) = r.transfer() {
            if t.vector {
                vectors.add(&r.name, format!("VectorTransfer::{}", t.vector()))
            }
            t.emit(r, l)
        } else {
            continue;
        };
        plans.add(&r.name, expr)
    }
    (
        format!(
            "use super::effects::memory::{{BlockSize,Plan,Transfer,MemoryAddress,MemoryOperation,MemoryOrder,MemoryRange}};pub(super)fn transfer(inst:&Instruction)->Option<Plan>{{Some(match inst.code(){{{}_=>return None}})}}",
            plans.emit("Code")
        ),
        format!(
            "use crate::aarch64::effects::general::VectorTransfer;pub(in crate::aarch64)fn vector_memory(inst:&Instruction)->Option<VectorTransfer>{{let word=inst.fields;Some(match inst.code(){{{}_=>return None}})}}",
            vectors.emit("Code")
        ),
    )
}
