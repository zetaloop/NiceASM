mod alias;
mod constraints;
mod encoding;
mod execution;
mod flags;
mod operand;
mod registers;
mod system;
mod vector;

use crate::{model::Form, system::Registers};
use serde_json::Value;
use std::{fs, io, path::Path};

pub fn generate(forms: &[Form], rules: &Value, regs: &Registers, dest: &Path) -> io::Result<()> {
    let rows = encoding::rows(forms, rules);
    let source = encoding::generate(&rows)
        + &registers::generate(&rows)
        + &system::coprocessors(regs, forms)
        + &system::generate(&rows, regs, rules);
    let dir = dest.join("aarch32/generated");
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("mod.rs"), source)?;
    println!("AArch32: {} encodings", rows.len());
    Ok(())
}
