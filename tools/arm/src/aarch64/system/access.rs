use super::Bank;
use crate::{
    requirements::extent,
    system::{self as sysreg, Registers},
    trace::Width,
};
use serde_json::Value;
use std::fmt::Write;
// Possible and definite execution states for EL0..3, including EL0 in a host.
const ACTIVE: u8 = 0x7f;
fn truth(x: &Value) -> (u8, u8) {
    let l = &x["left"];
    let r = &x["right"];
    let mask = match x["op"].as_str() {
        Some("!") => {
            let (a, b) = truth(&x["expr"]);
            return (b, a);
        }
        Some(op @ ("&&" | "||")) => {
            let (a, b) = truth(l);
            let (c, d) = truth(r);
            return if op == "&&" {
                (a & c, b | d)
            } else {
                (a | c, b & d)
            };
        }
        Some(op @ ("==" | "!="))
            if l["values"][0]["value"] == "PSTATE"
                && l["values"][1]["value"] == "EL"
                && let Some(n) = r["value"].as_str().and_then(|s| s.strip_prefix("EL")) =>
        {
            let bits = (0x11 << n.parse::<u8>().unwrap()) & ACTIVE;
            if op == "==" { bits } else { ACTIVE ^ bits }
        }
        _ if x["_type"] == "AST.Bool" => {
            if x["value"] == true {
                ACTIVE
            } else {
                0
            }
        }
        _ if x["name"] == "EffectivelyAtEL0InHost" => 0x50,
        _ if x["name"] == "EffectivelyAtEL0NotInHost" => 0x21,
        _ => return (ACTIVE, ACTIVE),
    };
    (mask, ACTIVE ^ mask)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arg {
    Link,
    Single,
    Pair,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Use {
    arg: Arg,
    write: bool,
    conditional: bool,
}
fn fields(v: &Value, write: bool, role: &mut Option<Use>, slice: &mut Option<(u64, u64)>) {
    if v["_type"] == "AST.Assignment" {
        fields(&v["val"], false, role, slice);
        fields(&v["var"], true, role, slice);
        return;
    }
    if v["_type"] == "AST.SquareOp" && v["var"]["name"] == "X" {
        let range = &v["arguments"][0];
        let (first, n) = if let Some(i) = range["value"].as_u64() {
            (i, 1)
        } else {
            let i = range["right"]["value"].as_u64().unwrap();
            (i, range["left"]["value"].as_u64().unwrap() - i + 1)
        };
        *slice = Some((first, n))
    }
    if v["_type"] == "AST.Function" {
        let arg = match v["name"].as_str() {
            Some("X")
                if v["arguments"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|a| a["value"] == "t2")
                    || role.is_some_and(|v| v.arg == Arg::Pair) =>
            {
                Some(Arg::Pair)
            }
            Some("X") => Some(Arg::Single),
            Some("GCSPUSHX" | "GCSPOPCX") => Some(Arg::Link),
            _ => None,
        };
        if let Some(arg) = arg {
            *role = Some(Use {
                arg,
                write,
                conditional: false,
            })
        }
    }
    if let Some(list) = v.as_array() {
        for x in list {
            fields(x, write, role, slice)
        }
    } else if let Some(map) = v.as_object() {
        for x in map.values() {
            fields(x, write, role, slice)
        }
    }
}
#[derive(Default)]
struct Paths {
    used: u8,
    empty: u8,
    role: Option<Use>,
    slice: Option<(u64, u64)>,
}
impl Paths {
    fn visit(&mut self, node: &Value, mut active: u8) {
        if active == 0 {
            return;
        }
        if let Some(list) = node.as_array() {
            for a in list {
                let (yes, no) = truth(&a["condition"]);
                self.visit(&a["access"], active & yes);
                active &= no;
                if active == 0 {
                    break;
                }
            }
            self.empty |= active;
            return;
        }
        if node["_type"] == "Accessors.Permission.SystemAccess" {
            let (yes, no) = truth(&node["condition"]);
            self.empty |= active & no;
            self.visit(&node["access"], active & yes);
            return;
        }
        if matches!(
            node["name"].as_str(),
            Some(
                "Undefined"
                    | "AArch64_SystemAccessTrap"
                    | "AArch64_SystemAccessTraptoEL1orEL2"
                    | "AArch64_FGDTSystemAccessTrap"
                    | "EXLOCKException"
                    | "UnimplementedIDRegister"
                    | "Halt"
                    | "AArch64_nLSTGTrap"
            )
        ) {
            return;
        }
        let mut role = None;
        fields(node, false, &mut role, &mut self.slice);
        if let Some(r) = role {
            assert!(self.role.replace(r).is_none_or(|old| old == r));
            self.used |= active
        } else {
            self.empty |= active
        }
    }
    fn plan(&mut self, accessor: &Value, usage: &str, plans: &mut Vec<[Option<Use>; 5]>) -> usize {
        self.visit(&accessor["access"], ACTIVE);
        let plan = [ACTIVE, 0x11, 0x22, 0x44, 8].map(|mask| {
            let mut r = self.role?;
            if mask & self.used == 0 {
                return None;
            }
            if !r.write && r.arg != Arg::Link {
                if usage == "Absent" {
                    return None;
                }
                r.conditional = usage == "Optional"
            }
            r.conditional |= mask & self.empty != 0;
            Some(r)
        });
        plans.iter().position(|p| *p == plan).unwrap_or_else(|| {
            plans.push(plan);
            plans.len() - 1
        })
    }
}
const VIS: &str = "pub(in crate::aarch64)";
pub fn generate(bank: &Bank, regs: &Registers) -> String {
    let mut out = String::from(
        "use crate::aarch64::effects::{ranges::Access,system::{Argument,Argument::*}};type Role=Option<(Argument,Access)>;pub(in crate::aarch64)const BANKS:[[super::super::SysReg;7];3]={use super::super::SysReg;[",
    );
    for level in 1..=3 {
        out.push('[');
        for n in ["ELR", "SPSR", "ESR", "TINDEX", "STINDEX", "VBAR", "FAR"] {
            write!(out, "SysReg::{n}_EL{level},").unwrap()
        }
        out.push_str("],")
    }
    out.push_str("]};");
    for (r, f, key) in [
        ("ISR_EL1", "A", "SERROR"),
        ("HCR_EL2", "VSE", "VSE"),
        ("SCR_EL3", "DSE", "DSE"),
    ] {
        let m = regs.fields("AArch64", r)[f];
        assert!(m.is_power_of_two());
        write!(out, "{VIS}const {key}:u32={};", m.trailing_zeros()).unwrap()
    }
    let m = regs.fields("AArch64", "VNCR_EL2")["BADDR"];
    write!(
        out,
        "{VIS}const BASE:(u32,u32)=({},{});",
        m.trailing_zeros(),
        m.count_ones()
    )
    .unwrap();
    let mut plans = vec![[None; 5]];
    let ops = bank
        .operations
        .iter()
        .map(|o| Paths::default().plan(o.accessor, o.usage, &mut plans))
        .collect::<Vec<_>>();
    let mut moves = vec![];
    let mut pair = String::new();
    let mut source = String::new();
    let mut trace = vec![];
    let mut masks = vec![];
    let mut start = None;
    for (i, r) in bank.regs.iter().enumerate() {
        let mut modes = [0; 4];
        let name = r.name.to_ascii_uppercase();
        let is_trace = r.etm.is_some() || r.raw & 0xfc00 == 0x8800;
        if is_trace {
            assert_eq!(i, *start.get_or_insert(i) + trace.len());
            let mut ids = [[0; 2]; 2];
            let mut id = |w: Width, opt: bool, ete: bool| {
                let key = (
                    w,
                    opt,
                    ete && matches!(w, Width::Attributes(_) | Width::VmidMask(_)),
                );
                1 + masks.iter().position(|v| *v == key).unwrap_or_else(|| {
                    masks.push(key);
                    masks.len() - 1
                })
            };
            for (write, slots) in ids.iter_mut().enumerate() {
                let wr = write == 1;
                if let Some(t) = &r.etm
                    && t.allows(wr)
                    && !t.required.0.is_empty()
                {
                    slots[0] = id(t.width(wr), t.optional(wr), false)
                }
                for a in r.access.iter().filter(|a| a.mode == write) {
                    let mut bits = sysreg::defined(a.reg);
                    if wr && name == "TRCIMSPEC0" {
                        bits &= 0xf0
                    }
                    if wr && name.starts_with("TRCSSCSR") {
                        bits &= 0xc0000000
                    }
                    let width = match r.etm.as_ref().map(|t| t.width) {
                        Some(Width::Attributes(_)) => Width::Attributes(0),
                        Some(Width::Address) => Width::Mask(u64::MAX),
                        Some(Width::Vmid | Width::Context) => Width::Mask(u32::MAX.into()),
                        Some(w) if !matches!(w, Width::Mask(_)) => w,
                        _ => Width::Mask(bits),
                    };
                    slots[1] = id(
                        width,
                        name.starts_with("TRCIMSPEC") && name != "TRCIMSPEC0",
                        true,
                    )
                }
            }
            trace.push(ids)
        } else {
            let mut slice = None;
            for a in &r.access {
                if extent(a.accessor, a.index).0.is_empty() {
                    continue;
                }
                let mut paths = Paths::default();
                modes[a.mode] = paths.plan(a.accessor, "Required", &mut plans);
                if a.mode == 1
                    && let Some(s) = paths.slice
                {
                    assert!(slice.replace(s).is_none_or(|old| old == s));
                }
            }
            if let Some(s) = slice {
                write!(source, "SysReg::{name}=>Some({s:?}),").unwrap()
            }
        }
        moves.push([modes[0], modes[1]]);
        if modes[2..] != [0, 0] {
            write!(pair, "SysReg::{name}=>Some({:?}),", &modes[2..]).unwrap()
        }
    }
    write!(out,"{VIS}static OPERATIONS:[u8;{}]={ops:?};{VIS}static MOVES:[[u8;2];{}]={moves:?};{VIS}static PLANS:[[Role;5];{}]=[",ops.len(),moves.len(),plans.len()).unwrap();
    for plan in plans {
        out.push('[');
        for u in plan {
            if let Some(r) = u {
                write!(
                    out,
                    "Some(({:?},Access::{}{})),",
                    r.arg,
                    if r.conditional { "Conditional" } else { "" },
                    if r.write { "Write" } else { "Read" }
                )
                .unwrap()
            } else {
                out.push_str("None,")
            }
        }
        out.push_str("],")
    }
    out.push_str("];");
    for (n, ty, cases) in [("pair", "[u8;2]", pair), ("source", "(u32,u32)", source)] {
        write!(out,"{VIS}fn {n}(r:super::super::SysReg)->Option<{ty}>{{use super::super::SysReg;match r{{{cases}_=>None}}}}").unwrap()
    }
    write!(out,"{VIS}fn trace(reg:super::super::SysReg,write:bool)->Option<[u8;2]>{{static INDEX:[[[u8;2];2];{}]={trace:?};Some(INDEX.get(usize::from(reg.0).checked_sub({})?)?[usize::from(write)])}}{VIS}fn trace_mask(id:u8,read:impl FnMut(super::super::SysReg)->Option<u64>,rme:impl FnOnce()->Option<bool>)->(u64,u64){{use crate::arm::trace::Width;use super::super::SysReg;match id{{",trace.len(),start.unwrap()).unwrap();
    for (i, (w, opt, ete)) in masks.iter().enumerate() {
        let expr = match w {
            Width::Mask(x) => format!("({},{x})", if *opt { 0 } else { *x }),
            _ => {
                let kind = match w {
                    Width::Attributes(_) if *ete => "EteAttributes(rme())".into(),
                    Width::VmidMask(n) if *ete => format!("VmidMask32({n})"),
                    _ => format!("{w:?}"),
                };
                let e = format!(
                    "Width::{kind}.masks([SysReg::TRCIDR2,SysReg::TRCIDR3,SysReg::TRCIDR4],read)"
                );
                if *opt { format!("(0,{e}.1)") } else { e }
            }
        };
        writeln!(out, "{}=>{expr},", i + 1).unwrap()
    }
    out.push_str("_=>unreachable!()}}");
    for (n, op) in [("REGISTER", "A64.MRS"), ("OPERATION", "A64.SYS")] {
        let item = regs
            .entries
            .values()
            .flat_map(|v| v["accessors"].as_array().into_iter().flatten())
            .find(|a| {
                a["name"] == op
                    && a["encoding"][0]["encodings"]["op1"]["_type"] == "Values.EquationValue"
                    && a["encoding"][0]["encodings"]["CRn"]["value"]
                        .as_str()
                        .is_some_and(|v| v.contains('x'))
            })
            .unwrap();
        let fields = &item["encoding"][0]["encodings"];
        let (mask, bits) = crate::json::pattern(7, crate::json::digits(&fields["CRn"]));
        let space = sysreg::bits(&fields["op0"], 0);
        write!(
            out,
            "{VIS}const PRIVATE_{n}:(u16,u16)=({},{});",
            mask | 3 << 14,
            bits as usize | space << 14
        )
        .unwrap()
    }
    out
}
