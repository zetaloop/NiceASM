use super::{
    encoding::Row,
    operand::{Slot, Writeback},
};
use crate::model::Isa;

pub fn check(r: &Row) -> Option<String> {
    use Slot::*;
    let f = r.form;
    let m = f.mnemonic;
    let arm = f.isa == Isa::A32;
    let mut terms = Vec::<String>::new();
    let value = |key: &str| {
        let p = f.pos(key);
        if p == 0 {
            "(inst.fields&15)".to_string()
        } else {
            format!("(inst.fields>>{p}&15)")
        }
    };
    let reg = |key: &str| {
        r.slots
            .iter()
            .any(|s| matches!(s,Reg(w) if f.has(key)&&w.as_slice()==[f.fields[key].range()]))
    };
    let mut forbidden = Vec::new();
    let mut distinct = Vec::new();
    let writes = r
        .slots
        .iter()
        .any(|s| matches!(s, Memory(_, Writeback::Pre | Writeback::Post)));
    match f.group {
        "ldstm16" => terms.push("inst.fields&255==0".into()),
        "pushpop16" => terms.push("inst.fields&511==0".into()),
        "it16" => terms.push("!ItState(inst.fields as u8).valid()".into()),
        "addsub16_2h" if m == "CMP" => {
            terms.push("inst.fields&0xc0==0||inst.fields&0x87==0x87||inst.fields&0x78==0x78".into())
        }
        "addsub16_2h" if f.has("Rdn") => terms.push("inst.fields&255==255".into()),
        "cps" | "cps16" if r.slots.iter().any(|s| matches!(s, Interrupts(_))) => {
            terms.push(format!("inst.fields&{:#x}==0", 7 << f.pos("F")))
        }
        "bx16" | "blx_reg" | "bxj_reg" if m != "BX" => forbidden.push("Rm"),
        "bx_jaz" => forbidden.push("Rm"),
        "eret" if m == "SUBS" => terms.push(format!("{}!=14", value("Rn"))),
        "ldstm" | "ldstexcept" if m.starts_with("SRS") => (),
        "ldstm" | "ldstexcept" => {
            forbidden.push("Rn");
            if m.starts_with(['L', 'S']) {
                let load = m.starts_with('L');
                let user = r.slots.iter().any(|s| matches!(s, UserList(_)));
                if !arm {
                    terms
                        .push("(inst.fields as u16).count_ones()<2||inst.fields&(1<<13)!=0".into());
                    terms.push(
                        if load {
                            "inst.fields&0xc000==0xc000"
                        } else {
                            "inst.fields&(1<<15)!=0"
                        }
                        .into(),
                    )
                } else if !r.slots.contains(&ExceptionReturn) {
                    terms.push("inst.fields as u16==0".into())
                }
                if !arm || load && !user {
                    terms.push("inst.writeback_listed()".into())
                }
            }
        }
        "movfpsr" | "fp_msr" => {
            let write = m == "VMSR";
            terms.push(format!(
                "FP_ACCESS[{}]&(1<<(inst.fields>>16&15))==0",
                usize::from(write)
            ));
            if write {
                forbidden.push("Rt")
            } else {
                terms.push("inst.fields&0xf000==0xf000&&inst.fields>>16&15!=1".into())
            }
        }
        "cp_mov32" | "movcpgp32" if m == "MRC" => {
            terms.push("inst.fields&0xf000==0xf000&&!apsr_source(inst.fields)".into())
        }
        "cp_mov32" | "movcpgp32" | "cp_mov64" | "movcpgp64" | "movsimdfpgp64" | "simdfp_mov64" => {
            forbidden.push("Rt");
            if f.has("Rt2") {
                forbidden.push("Rt2");
                if m == "MRRC" || m == "VMOV" && matches!(r.slots.first(), Some(Reg(_))) {
                    distinct.push(("Rt", "Rt2"))
                }
                if f.bindings.contains_key("Sm1") {
                    terms.push("inst.fields&0x2f==0x2f".into())
                }
            }
        }
        "ldstcp" | "cp_ldst" => {
            if r.slots.contains(&Target) {
                if !arm && r.slots.len() == 2 {
                    terms.push("true".into())
                }
            } else if writes || !arm {
                forbidden.push("Rn")
            }
        }
        "ldstsimdfp" | "simdfp_ldst" => {
            if r.slots.iter().any(|s| matches!(s, Vectors(..))) {
                terms.push(format!(
                    "inst.list().count==0||inst.list().exceeds({})",
                    if m.starts_with('F') { 16 } else { 32 }
                ));
                if !r.slots.contains(&Target) {
                    forbidden.push("Rn")
                }
            } else if !arm && m == "VSTR" {
                forbidden.push("Rn")
            }
        }
        "simd3reg_tbl" | "simd_tbl" => terms.push("inst.list().registers().is_none()".into()),
        _ if matches!(r.slots.first(), Some(Structure(..))) => {
            forbidden.push("Rn");
            terms.push("inst.list().registers().is_none()".into())
        }
        _ if f.operation == "VCVT_xv" && f.read(r, "sx") == 0 => terms.push(format!(
            "operand::read(&{:?},inst.fields)>16",
            f.wire(&["imm4", "i"])
        )),
        _ if matches!(m, "MSR" | "MRS") => {
            if let Some(Banked(w)) = r.slots.iter().find(|s| matches!(s, Banked(_))) {
                terms.push(format!(
                    "BankedReg(operand::read(&{w:?},inst.fields)as u8).name().is_none()"
                ))
            } else if m == "MSR" {
                terms.push(format!("inst.fields&{:#x}==0", f.mask("mask")))
            }
            if reg("Rd") {
                forbidden.push("Rd")
            }
            if reg("Rn") {
                forbidden.push("Rn")
            }
        }
        "ldst_excl" | "ldstex" | "ldstex_bhd" | "ldastl" => {
            forbidden.push("Rn");
            if reg("Rd") {
                forbidden.push("Rd");
                distinct.extend([("Rd", "Rn"), ("Rd", "Rt")])
            }
            if arm && m.ends_with('D') {
                let t = value("Rt");
                terms.push(format!("{t}&1!=0||{t}==14"));
                if reg("Rd") {
                    terms.push(format!("{}=={t}+1", value("Rd")))
                }
            } else {
                forbidden.push("Rt");
                if reg("Rt2") {
                    forbidden.push("Rt2");
                    distinct.push((if reg("Rd") { "Rd" } else { "Rt" }, "Rt2"))
                }
            }
        }
        "tblbr" => forbidden.push("Rm"),
        g if f.width == 32
            && (g.starts_with("ldst")
                || g.starts_with("ldlit")
                || g.starts_with("preload")
                || g == "lddlit") =>
        {
            let load = m.starts_with('L');
            let unprivileged = m.ends_with('T');
            let indexed = f.has("Rm");
            if indexed {
                forbidden.push("Rm")
            }
            if m.starts_with("PL") {
                if arm && m == "PLDW" {
                    forbidden.push("Rn")
                }
            } else if arm && m.ends_with('D') {
                let t = value("Rt");
                terms.push(format!("{t}&1!=0||{t}==14"));
                if indexed && load {
                    terms.push(format!("({}>>1)==({t}>>1)", value("Rm")))
                }
                if writes {
                    if !load || indexed {
                        forbidden.push("Rn")
                    }
                    terms.push(format!("({}>>1)==({t}>>1)", value("Rn")))
                }
            } else {
                if arm && !matches!(m, "LDR" | "STR" | "STRT")
                    || !arm && (!load || unprivileged || reg("Rt2") || writes && m != "LDR")
                {
                    forbidden.push("Rt")
                }
                if reg("Rt2") {
                    forbidden.push("Rt2");
                    if load {
                        distinct.push(("Rt", "Rt2"))
                    } else {
                        forbidden.push("Rn")
                    }
                    if writes {
                        distinct.push(("Rn", "Rt2"))
                    }
                }
                if writes {
                    if arm && (indexed || !load || unprivileged) {
                        forbidden.push("Rn")
                    }
                    distinct.push(("Rn", "Rt"))
                }
            }
        }
        _ if f.width == 32 => {
            let g = f.group;
            let data = matches!(g, "dpint_immm" | "dpint_shiftr");
            if matches!(g, "movw" | "dpint_imms") {
                forbidden.push("Rd")
            }
            if data
                || g.ends_with("_regsh")
                || matches!(
                    g,
                    "mul_half"
                        | "mul_word"
                        | "smul_div"
                        | "clz"
                        | "crc32"
                        | "intsat"
                        | "bfx"
                        | "bfi"
                        | "extend"
                        | "extendr"
                        | "pack"
                        | "parallel"
                        | "reverse"
                        | "sat16"
                        | "sat32"
                        | "sat_bit"
                        | "selbytes"
                        | "usad"
                        | "addsub_par"
                        | "dpint_2r"
                        | "shiftr"
                        | "lmul"
                        | "div"
                        | "mul_abd"
                )
            {
                for k in ["Rd", "RdLo", "RdHi", "Rn", "Rm", "Ra", "Rs"] {
                    if k == "Rs" && matches!(r.slots.last(), Some(Variable(..))) {
                        forbidden.push(k);
                        continue;
                    }
                    if !reg(k) {
                        continue;
                    }
                    if k == "Rd"
                        && data
                        && f.selected(r, "S") == Some(1)
                        && matches!(m, "ADDS" | "SUBS" | "ANDS" | "EORS")
                    {
                        continue;
                    }
                    if k == "Rn" && matches!(g, "extend" | "extendr") {
                        continue;
                    }
                    if k == "Rm" && matches!(m, "BFI" | "BFC") {
                        continue;
                    }
                    if k == "Ra"
                        && matches!(g, "smul_div" | "mul_abd" | "usad")
                        && !m.starts_with("SMMLS")
                        && m != "MLS"
                    {
                        continue;
                    }
                    forbidden.push(k)
                }
                if reg("RdLo") {
                    distinct.push(("RdLo", "RdHi"))
                }
                if matches!(r.slots.last(), Some(Bits(..))) {
                    terms.push(
                        "matches!(inst.operands().next_back(),Some(Operand::Bits(b))if !b.valid())"
                            .into(),
                    )
                }
            } else if reg("Rt") && m == "VMOV" || reg("Rt") && m == "VDUP" {
                forbidden.push("Rt")
            }
        }
        _ => (),
    }
    forbidden.retain(|&k| {
        let mask = f.mask(k);
        !r.excluded.contains(&(mask, mask))
    });
    forbidden.sort();
    forbidden.dedup();
    terms.extend(forbidden.into_iter().map(|k| format!("{}==15", value(k))));
    terms.extend(
        distinct
            .into_iter()
            .map(|(a, b)| format!("{}=={}", value(a), value(b))),
    );
    (!terms.is_empty()).then(|| terms.join("||"))
}
