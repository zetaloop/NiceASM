# NiceASM

NiceASM is a Rust library for inspecting and modifying machine-code instructions. It represents instructions and operands as structured values, with metadata describing their encodings.

## Building from source

Building from source requires Python, Clang, and the Rust toolchain.

```sh
python prepare.py
cargo build
```

Published crates include the generated sources.

To update the instruction definitions, run `python prepare.py --update`.

## Examples

### Edit an x86 instruction

The default `x86` feature includes `decode_record()`. This example changes `mov rax, [rcx + 8]` to `mov rdx, [rcx + 8]` in the original encoding.

```rust
use niceasm::x86::{Bitness, Decoder, Register};

let mut decoder = Decoder::new(Bitness::Bits64, &[0x48, 0x8b, 0x41, 0x08], 0x1000);
let mut record = decoder.decode_record().unwrap();
record.edit(|inst| inst.set_operand(0, Register::RDX.into())).unwrap();
assert_eq!(record.bytes(), &[0x48, 0x8b, 0x51, 0x08]);
```

### Assemble an A64 block

Enable the `aarch64` feature to use `a64!`. The block resolves `done` to the address of `ret` during layout.

```rust
use niceasm::aarch64::Block;

let mut block = Block::new();
let done = block.label();
niceasm::a64!(block;
    cmp w0, w1;
    b.eq @{done};
    mov w0, #0;
    @{done}: ret;
);
let (bytes, layout) = block.encode(0x1000).unwrap();
assert_eq!(layout.label_ip(done), Some(0x100c));
assert_eq!(&bytes[4..8], &0x54000040u32.to_le_bytes()); // b.eq +8
```
