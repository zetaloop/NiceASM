mod address;
mod alias;
mod allocation;
mod encoding;
mod execution;
mod float;
mod general;
mod hardware;
mod lanes;
mod layout;
mod matrix;
mod memory;
mod operand;
mod registers;
mod shapes;
mod simd;
mod syntax;
mod system;
mod vector;

use crate::{model::Form, system::Registers};
use serde_json::Value;
use std::{fs, io, path::Path};

pub fn generate(
    forms: &[Form],
    rules: &Value,
    primary: crate::model::Field,
    registers: &Registers,
    dest: &Path,
) -> io::Result<(usize, usize)> {
    let codes = encoding::codes(forms, rules);
    let mut layouts = layout::Layouts::default();
    let (floating, mut facts) = float::generate(&codes, registers);
    let (exec, access) = execution::generate(&codes, &mut layouts, &mut facts);
    let bank = system::Bank::new(registers, &codes, rules);
    let (transfers, vector) = memory::generate(&codes, &bank, &mut layouts);
    let fields = codes.iter().map(general::General::new).collect::<Vec<_>>();
    let (stack, general) = general::generate(&codes, &fields, &mut layouts);
    let accesses = access
        + &system::accesses(&bank, registers)
        + &general
        + &vector
        + &floating
        + &registers::generate(&codes, &fields, &facts)
        + &lanes::generate(&codes, &mut layouts);
    let dir = dest.join("aarch64/generated");
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("registers.rs"), accesses)?;
    fs::write(dir.join("system.rs"), bank.emit())?;
    fs::write(
        dir.join("requirements.rs"),
        hardware::generate(&codes, &bank, registers),
    )?;
    let slots = layout::generate(&codes, &mut layouts);
    let (aliases, mnemonics) = alias::generate(&codes, &mut layouts);
    fs::write(
        dir.join("mod.rs"),
        "pub(super)mod system;pub(super)mod registers;pub(super)mod requirements;".to_owned()
            + &encoding::generate(&codes)
            + &slots
            + &aliases
            + &syntax::generate(&codes, &mut layouts)
            + &layouts.tables()
            + &allocation::generate(&codes, primary)
            + &format!(
                "pub(super)const NEP:u32={};",
                registers.fields("AArch64", "FPCR")["NEP"].trailing_zeros()
            )
            + &stack
            + &exec
            + &transfers
            + &crate::system::sync(registers, false),
    )?;
    Ok((codes.len(), mnemonics))
}
