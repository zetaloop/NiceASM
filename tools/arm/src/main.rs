mod aarch32;
mod aarch64;
mod condition;
mod cpu;
mod json;
mod model;
mod output;
mod requirements;
mod system;
mod trace;

use serde_json::Value;
use std::{env, fs, path::Path, time::Instant};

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
        .chain(registers.conditions());
    fs::write(arm.join("mod.rs"), cpu::generate(&features, conditions))?;
    let rules = &doc["assembly_rules"];
    let report = |isa: &str, start: Instant, (codes, names): (usize, usize)| {
        println!(
            "  {isa:<10}{codes:4} encodings    {names:4} mnemonics    {:.2}s",
            start.elapsed().as_secs_f64()
        );
    };
    report(
        "AArch32",
        Instant::now(),
        aarch32::generate(&forms, rules, &registers, dest)?,
    );
    report(
        "AArch64",
        Instant::now(),
        aarch64::generate(&forms, rules, json::primary(&doc), &registers, dest)?,
    );
    Ok(())
}
