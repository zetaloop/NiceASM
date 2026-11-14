# NiceASM

Instruction values and metadata for Rust.

```rust
use niceasm::x86::{Code, Instruction, Register};

let mut instruction = Instruction::new(
    Code::ADD_GPR64_GPR64_01,
    &[Register::RAX.into(), Register::RCX.into()],
).expect("valid operands");

instruction.set_operand(1, Register::RDX.into()).expect("valid register");
assert_eq!(instruction.code().mnemonic().name(), "add");
```

`Code` describes an encoding form. Its operand metadata includes register classes, widths, access modes, and constant operands. `Instruction` stores operand values and encoding modifiers.

## Building from source

Source preparation uses Python, Clang, and the Rust toolchain:

```sh
python prepare.py
cargo build
```

The preparation script retrieves the revisions in `sources.json`, reads Intel XED's instruction definitions, and generates Rust tables. Source downloads use the user cache directory. Published crates include the generated files.

To update the source revisions and regenerate:

```sh
python prepare.py --update
```
