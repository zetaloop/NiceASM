mod cpu;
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
    fs::write(arm.join("mod.rs"), cpu::generate(&features))?;
    fs::copy(source.join("docs/notice.html"), arm.join("NOTICE.html"))?;
    Ok(())
}
