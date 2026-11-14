# NiceASM

NiceASM is a Rust library for inspecting and modifying machine-code instructions. It represents instructions and operands as structured values, with metadata describing their encodings.

## Building from source

Building from source requires Python, Clang, and the Rust toolchain.

```sh
python prepare.py
cargo build
```

Published crates include the generated sources.

To update the instruction definitions:

```sh
python prepare.py --update
```
