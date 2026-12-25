use crate::{
    a64::Code,
    a64_slots::Slot,
    layout::Layouts,
    matrix::Matrix,
    output::{Arms, lookup},
};
use std::fmt::Write;
fn registers() -> String {
    let mut out = String::from("impl Register{");
    let mut index = String::new();
    let mut names = vec![];
    let mut values = String::new();
    for c in ["W", "X", "B", "H", "S", "D", "Q", "V", "Z", "P", "PN"] {
        write!(index, "RegisterClass::{c}=>{},", names.len()).unwrap();
        let stack = matches!(c, "W" | "X");
        for n in 0..if c.starts_with('P') {
            16
        } else if stack {
            33
        } else {
            32
        } {
            let name = match n {
                32 if c == "W" => "WSP".into(),
                32 => "SP".into(),
                31 if stack => format!("{c}ZR"),
                _ => format!("{c}{n}"),
            };
            if n != 32 {
                writeln!(
                    out,
                    "pub const {name}:Self=Self{{class:RegisterClass::{c},number:{n}}};"
                )
                .unwrap()
            }
            write!(values, "Self::{name},").unwrap();
            names.push(name.to_ascii_lowercase())
        }
    }
    write!(out,"pub const fn name(self)->&'static str{{let start=match self.class{{{index}}};Self::spelling_at(start+self.number as usize)}}const VALUES:[Self;{}]=[{values}];pub fn all()->impl ExactSizeIterator<Item=Self>{{Self::VALUES.iter().copied()}}{}}}",names.len(),lookup(&names,"Self::VALUES[i as usize]")).unwrap();
    out
}
fn selectors() -> String {
    let mut out = String::from(
        "impl super::VectorCount{pub const VLX2:Self=Self(0);pub const VLX4:Self=Self(1);}impl super::PredicatePattern{",
    );
    let mut cases = String::new();
    for i in (0..=13).chain(29..=31) {
        let n = match i {
            0 => "POW2".into(),
            29 => "MUL4".into(),
            30 => "MUL3".into(),
            31 => "ALL".into(),
            _ => format!("VL{}", if i <= 8 { i } else { 1 << (i - 5) }),
        };
        write!(out, "pub const {n}:Self=Self({i});").unwrap();
        write!(cases, "{i}=>Some({n:?}),").unwrap()
    }
    write!(out,"}}pub(super)fn pattern_name(n:u8)->Option<&'static str>{{match n{{{cases}_=>None}}}}impl super::Barrier{{").unwrap();
    cases.clear();
    for (i, scope) in ["OSH", "NSH", "ISH", ""].iter().enumerate() {
        for (j, suffix) in ["LD", "ST", ""].iter().enumerate() {
            let bits = 4 * i + j + 1;
            let name = if bits == 15 {
                "SY".into()
            } else {
                format!("{scope}{suffix}")
            };
            write!(out, "pub const {name}:Self=Self{{bits:{bits},nxs:false}};").unwrap();
            write!(cases, "({bits},false)=>Some({name:?}),").unwrap();
            if j == 2 {
                write!(out, "pub const {name}_NXS:Self=Self{{bits:{i},nxs:true}};").unwrap();
                write!(cases, "({i},true)=>Some(\"{name}nXS\"),").unwrap()
            }
        }
    }
    write!(out,"}}pub(super)fn barrier_name(n:u8,nxs:bool)->Option<&'static str>{{match(n,nxs){{{cases}_=>None}}}}pub(super)const PREFETCH_NAMES:u32=0x1ffffff;impl super::Prefetch{{").unwrap();
    cases.clear();
    let mut hint = |n: usize, name: String, range| {
        write!(
            out,
            "pub const {name}:Self=Self::{}({n});",
            if range { "Range" } else { "Memory" }
        )
        .unwrap();
        write!(cases, "({n},{range})=>Some({name:?}),").unwrap()
    };
    for (i, kind) in ["PLD", "PLI", "PST"].iter().enumerate() {
        for (j, level) in ["L1", "L2", "L3", "SLC"].iter().enumerate() {
            for (k, policy) in ["KEEP", "STRM"].iter().enumerate() {
                hint(8 * i + 2 * j + k, format!("{kind}{level}{policy}"), false)
            }
        }
    }
    hint(24, "IR".into(), false);
    for (k, n) in [
        (0, "PLDKEEP"),
        (1, "PSTKEEP"),
        (4, "PLDSTRM"),
        (5, "PSTSTRM"),
    ] {
        hint(k, n.into(), true)
    }
    write!(out,"}}pub(super)fn prefetch_name(n:u8,range:bool)->Option<&'static str>{{match(n,range){{{cases}_=>None}}}}pub(super)const SCALABLE_PREFETCH:[super::Prefetch;16]=[").unwrap();
    for i in 0..16 {
        if i % 8 < 6 {
            write!(out, "super::Prefetch::Memory({}),", i + i / 8 * 8).unwrap()
        } else {
            write!(out, "super::Prefetch::Scalable({i}),").unwrap()
        }
    }
    out + "];"
}
fn expansion(r: &Code) -> Option<String> {
    let f = r.form;
    let m = f.mnemonic;
    Some(match f.group {
        "condbranch" => "if word&14==14{Long::Direct}else{Long::Skip(word^1)}".into(),
        "compbranch" | "testbranch" => format!("Long::Skip(word^{})", f.mask("op")),
        "compbranch_imm" | "compbranch_regs" | "compbranch_regs2"
            if m.ends_with("EQ") || m.ends_with("NE") =>
        {
            "Long::Skip(word^0x200000)".into()
        }
        "compbranch_regs" | "compbranch_regs2" => {
            "{let swap=(word^(word>>16))&31;Long::Skip(word^0x200000^swap^(swap<<16))}".into()
        }
        "compbranch_imm" => {
            let inc = m.ends_with("GT") || m.ends_with("HI");
            format!(
                "if word>>15&63=={}{{Long::Taken}}else{{Long::Skip((word^0x200000){}0x8000)}}",
                if inc { 63 } else { 0 },
                if inc { "+" } else { "-" }
            )
        }
        _ => return None,
    })
}
pub fn generate(rows: &[Code], layouts: &mut Layouts) -> String {
    let mut out = registers() + &selectors();
    let mut flags = Arms::default();
    let mut conditions = Arms::default();
    let mut pages = Arms::default();
    let mut long = Arms::default();
    for r in rows {
        let f = r.form;
        let mut bits = u32::from(f.suffix.contains(&"cond_option"));
        if matches!(f.group, "memcms" | "memset_go") {
            for (i, arg) in f.args.split(|s| *s == "COMMA").enumerate() {
                bits |= (u32::from(arg[0] == "[") * 2 + u32::from(arg.last() == Some(&"!")) * 4)
                    << (2 * i)
            }
        }
        if f.group == "mortlach_zero_zt"
            || f.args.first() == Some(&"{")
                && matches!(r.slots.first(), Some(Slot::Matrix(Matrix::Slice(..))))
        {
            bits |= 512
        }
        if matches!(r.slots.last(), Some(Slot::Biased(_))) {
            bits |= 1024
        }
        if r.mnemonic == "ISB" {
            bits |= 2048
        }
        if bits != 0 {
            flags.add(&r.name, bits.to_string())
        }
        if let Some(slot) = r.slots.iter().find(|s| matches!(s, Slot::Condition(_))) {
            conditions.add(&r.name, format!("{}.read(inst)", layouts.slot(slot)))
        }
        if f.group == "ldst_pos" || f.group == "addsub_imm" && r.mnemonic == "ADD" {
            pages.add(
                &r.name,
                format!(
                    "Some(const{{{}.page_field()}})",
                    layouts.slot(r.slots.last().unwrap())
                ),
            )
        }
        if let Some(expr) = expansion(r) {
            long.add(&r.name, expr)
        }
    }
    write!(out,"impl Code{{pub(super)fn format_flags(self)->u16{{match self{{{}_=>0}}}}pub(super)fn condition(self,inst:&Instruction)->Option<super::Condition>{{let op=match self{{{}_=>return None}};let Operand::Condition(c)=op else{{unreachable!()}};Some(c)}}",flags.emit("Self"),conditions.emit("Self")).unwrap();
    write!(out,"#[cfg(feature=\"alloc\")]pub(super)fn page_field(self)->Option<(u8,u8,u32)>{{match self{{{}_=>None}}}}#[cfg(feature=\"alloc\")]pub(super)fn expansion(self,word:u32)->Option<super::block::Long>{{use super::block::Long;Some(match self{{{}_=>return None}})}}}}",pages.emit("Self"),long.emit("Self")).unwrap();
    out + "impl super::PstateField{pub(super)fn spelling(self,mnemonic:Mnemonic)->&'static str{match(mnemonic,self){(Mnemonic::SMSTART|Mnemonic::SMSTOP,Self::Svcrsm)=>\"SM\",(Mnemonic::SMSTART|Mnemonic::SMSTOP,Self::Svcrza)=>\"ZA\",_=>self.name()}}}"
}
