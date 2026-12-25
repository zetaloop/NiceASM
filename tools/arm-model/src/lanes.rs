use crate::{
    a64::Code, a64_slots::Slot, address::Base, layout::Layouts, matrix::Matrix, output::Arms,
};
use std::fmt::Write;
impl Code<'_> {
    pub fn lanes(&self) -> bool {
        let g = self.form.group;
        (g.starts_with("sve_") || g.starts_with("mortlach_"))
            && matches!(self.slots.last(), Some(Slot::Memory(_)))
    }
}
fn predicated(r: &Code) -> String {
    let f = r.form;
    let m = f.mnemonic;
    let g = f.group;
    let Slot::Memory(a) = r.slots.last().unwrap() else {
        unreachable!()
    };
    let usage = if m.starts_with("PRF") {
        "Prefetch"
    } else if m.starts_with("ST") {
        "Store"
    } else if m.starts_with("LDFF") {
        "FirstFault"
    } else if m.starts_with("LDNF") {
        "NonFault"
    } else {
        "Load"
    };
    let bits = match m.chars().last().unwrap() {
        'B' => 8,
        'H' => 16,
        'W' => 32,
        'D' => 64,
        'Q' => 128,
        _ => panic!("{m}"),
    };
    let (step, bits, registers) = match &r.slots[0] {
        Slot::Matrix(Matrix::Slice(a, ..)) => (a.bytes.to_string(), bits, 1),
        Slot::Selector(..) => {
            let n = if g.starts_with("sve_mem_32b") {
                32
            } else if g.starts_with("sve_mem_64b") {
                64
            } else {
                bits
            };
            ((n / 8).to_string(), n, 1)
        }
        Slot::List(l) => {
            let vector = &l.vector;
            let widths = vector
                .elements
                .iter()
                .enumerate()
                .filter_map(|(i, a)| a.arrangement.map(|v| (i, v.bytes)))
                .collect::<Vec<_>>();
            let width = widths[0].1;
            let step = if widths.iter().all(|&(_, bytes)| bytes == width) {
                width.to_string()
            } else {
                let [(p, w)] = vector.shape.as_slice() else {
                    panic!("{}", r.name)
                };
                let base = width >> widths[0].0;
                assert!(widths.iter().all(|&(i, v)| v == base << i), "{}", r.name);
                format!("{base}<<((word>>{p})&{})", (1 << w) - 1)
            };
            (step, bits, l.count)
        }
        _ => panic!("{}", r.name),
    };
    let limit = if m.starts_with("LD1RO") {
        Some(32)
    } else if m.starts_with("LD1RQ") {
        Some(16)
    } else {
        None
    };
    let broadcast = g == "sve_mem_ld_dup";
    let check_sp = matches!(a.base, Base::Stack(_)) && usage != "Prefetch";
    format!(
        "Lanes{{step:{step},bits:{bits},registers:{registers},limit:{limit:?},usage:Use::{usage},check_sp:{check_sp},broadcast:{broadcast}}}"
    )
}
pub fn generate(rows: &[Code], layouts: &mut Layouts) -> String {
    let mut addr = Arms::default();
    let mut lanes = Arms::default();
    let mut addresses = Arms::default();
    let mut ffr = Arms::default();
    for r in rows {
        let g = r.form.group;
        let m = r.form.mnemonic;
        if matches!(m, "RDFFR" | "RDFFRS" | "SETFFR" | "WRFFR") {
            let other = if r.slots.len() > 1 || m == "WRFFR" {
                "Some(Register{class:RegisterClass::P,number:(word>>5)as u8&15})"
            } else {
                "None"
            };
            let expr = if m.starts_with("RD") {
                format!("Read(Register{{class:RegisterClass::P,number:word as u8&15}},{other})")
            } else {
                format!("Write({other})")
            };
            ffr.add(&r.name, format!("Ffr::{expr}"))
        }
        if !r.lanes() {
            continue;
        }
        let mem = format!(
            "{{let Operand::Memory(m)=const{{{}}}.read(inst)else{{unreachable!()}};m}}",
            layouts.slot(r.slots.last().unwrap())
        );
        if r.slots.len() == 2 {
            let load = m.starts_with("LD");
            let action = match g {
                "sve_int_bin_cons_misc_0_a" => "Calculate".into(),
                "sve_mem_32b_acqfill" | "sve_mem_relspill" => format!("Ordered(32,{load})"),
                "mortlach_zt_ldst" => format!("Table(64,{load})"),
                _ => {
                    let unit = match g {
                        "sve_mem_32b_pfill" | "sve_mem_pspill" => "Eighth",
                        "mortlach_ctxt_ldst" => "Svl",
                        "sve_mem_32b_fill" | "sve_mem_spill" => "Vl",
                        _ => panic!("{g}"),
                    };
                    format!("Vector(VectorUnit::{unit},{load})")
                }
            };
            addr.add(&r.name, format!("(AddressUse::{action},{mem})"))
        } else {
            lanes.add(&r.name, predicated(r));
            addresses.add(
                &r.name,
                format!(
                    "(const{{{}}}.read(inst).group().first.register,{mem})",
                    layouts.slot(&r.slots[1])
                ),
            )
        }
    }
    let mut out = String::from(
        "use crate::aarch64::{Memory,VectorUnit,effects::{lanes::{Lanes,Use,AddressUse},predicate::Ffr}};",
    );
    for (n, t, arms, word) in [
        ("address_use", "(AddressUse,Memory)", addr, false),
        ("lanes", "Lanes", lanes, true),
        ("lane_address", "(Register,Memory)", addresses, false),
        ("ffr", "Ffr", ffr, true),
    ] {
        let decl = if word { "let word=inst.fields;" } else { "" };
        write!(out,"pub(in crate::aarch64)fn {n}(inst:&Instruction)->Option<{t}>{{{decl}Some(match inst.code(){{{}_=>return None}})}}",arms.emit("Code")).unwrap()
    }
    out
}
