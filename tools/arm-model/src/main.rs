mod a32;
mod a32_ops;
mod a32_slots;
mod a32_vector;
mod a64;
mod a64_slots;
mod access;
mod address;
mod alias_gen;
mod allocation;
mod bank;
mod bindings;
mod condition;
mod constrained;
mod controls;
mod coprocessor;
mod cpu;
mod emit;
mod execution;
mod float;
mod general;
mod hardware;
mod json;
mod lanes;
mod layout;
mod matrix;
mod model;
mod output;
mod plans;
mod requirements;
mod roles;
mod rules;
mod shapes;
mod simd;
mod spelling;
mod syntax;
mod system;
mod trace;
mod transfer;
mod vectors;
use serde_json::Value;
use std::{env, fs, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let source = args.next().expect("expected Arm source directory");
    let dest = args.next().expect("expected output directory");
    let source = Path::new(&source);
    let dest = Path::new(&dest);
    let features = serde_json::from_slice(&fs::read(source.join("Features.json"))?)?;
    let arm = dest.join("arm/generated");
    fs::create_dir_all(&arm)?;
    fs::copy(source.join("docs/notice.html"), arm.join("NOTICE.html"))?;
    let doc: Value = serde_json::from_slice(&fs::read(source.join("Instructions.json"))?)?;
    let forms = json::parse(&doc);
    let regs: Value = serde_json::from_slice(&fs::read(source.join("Registers.json"))?)?;
    let registers = system::Registers::new(&regs);
    let conditions = forms
        .iter()
        .map(|f| f.condition)
        .chain(registers.entries.values().flat_map(|&r| {
            std::iter::once(r)
                .chain(r["accessors"].as_array().into_iter().flatten())
                .map(|x| &x["condition"])
        }));
    fs::write(arm.join("mod.rs"), cpu::generate(&features, conditions))?;
    let codes = a64::codes(&forms, &doc["assembly_rules"]);
    let mut layouts = layout::Layouts::default();
    let (floating, mut facts) = emit::floating(&codes, &registers);
    let (exec, access) = execution::generate(&codes, &mut layouts, &mut facts);
    let bank = bank::Bank::new(&registers, &codes, &doc["assembly_rules"]);
    let (transfers, vector) = transfer::generate(&codes, &bank, &mut layouts);
    let fields = codes.iter().map(general::General::new).collect::<Vec<_>>();
    let (stack, regs) = general::generate(&codes, &fields, &mut layouts);
    let fp = access
        + &roles::generate(&bank, &registers)
        + &regs
        + &vector
        + &floating
        + &plans::generate(&codes, &fields, &facts)
        + &lanes::generate(&codes, &mut layouts);
    let dir = dest.join("aarch64/generated");
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("registers.rs"), fp)?;
    fs::write(dir.join("system.rs"), bank.emit())?;
    fs::write(
        dir.join("requirements.rs"),
        hardware::generate(&codes, &bank, &registers),
    )?;
    fs::write(
        dir.join("mod.rs"),
        "pub(super)mod system;pub(super)mod registers;pub(super)mod requirements;".to_owned()
            + &a64::generate(&codes, &mut layouts, json::primary(&doc))
            + &format!(
                "pub(super)const NEP:u32={};",
                registers.fields("AArch64", "FPCR")["NEP"].trailing_zeros()
            )
            + &stack
            + &exec
            + &transfers
            + &system::sync(&registers, false),
    )?;
    let rows = a32_ops::rows(&forms, &doc["assembly_rules"]);
    let a32 = a32_ops::generate(&rows)
        + &access::generate(&rows)
        + &system::coprocessors(&registers, &forms)
        + &coprocessor::generate(&rows, &registers, &doc["assembly_rules"]);
    let out = dest.join("aarch32/generated");
    fs::create_dir_all(&out)?;
    fs::write(out.join("mod.rs"), a32)?;
    println!("Arm: {} A32/T32, {} A64", rows.len(), codes.len());
    Ok(())
}
