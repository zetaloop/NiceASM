# NiceASM

NiceASM is a `no_std` Rust library for decoding, editing, assembling and relocating x86 and Arm instructions. It uses `alloc` for blocks and owned text.

## Choosing a backend

| Cargo feature | Instruction sets | Rust module | Assembly macro |
| --- | --- | --- | --- |
| `x86` (default) | 16-, 32- and 64-bit x86 | `niceasm::x86` | `x86!` |
| `aarch64` | A64 | `niceasm::aarch64` | `aarch64!` |
| `aarch32` | A32 and Thumb (T32) | `niceasm::aarch32` | `aarch32!` |

Features can be combined. For example, `cargo build --no-default-features --features aarch32` builds just the AArch32 backend.

* `Decoder::decode()` produces an `Instruction`. Use `Instruction::new` for a specific `Code`, or `assemble` to select an encoding by mnemonic and operands. `requirements()` describes the hardware needed for an encoding. The assembler can also select for a target CPU.
* `Decoder::decode_record()` preserves the original bytes in a `Decoded` record. Use `edit` for changes that fit the original layout. For example, a longer branch needs an `Instruction` and a new layout.
* `effects()` describes register, flag, memory, stack and processor state changes. The Arm backends also expose `barriers()`. Supplying known execution state and register values can narrow conditional accesses.
* `Block` combines instructions, original records, assembly text and labels. `encode_blocks` resolves references between blocks, and `relocate_blocks` moves decoded blocks together.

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

### Assemble an AArch64 block

Enable the `aarch64` feature to use `aarch64!`. The block resolves `done` to the address of `ret` during layout.

```rust
use niceasm::aarch64;

let mut block = aarch64::Block::new();
let done = block.label();
aarch64!(block;
    cmp w0, w1;
    b.eq @{done};
    mov w0, #0;
    @{done}: ret;
);
let (bytes, layout) = block.encode(0x1000).unwrap();
assert_eq!(layout.label_ip(done), Some(0x100c));
assert_eq!(&bytes[4..8], &0x54000040u32.to_le_bytes()); // b.eq +8
```

### Decode and inspect an AArch32 instruction

With `aarch32` enabled, inspect the operands of `add r0, r1, r2` and the corresponding register accesses.

```rust
use niceasm::aarch32::{Access, Decoder, Isa, Register, Storage};

let mut decoder = Decoder::new(Isa::A32, &[0x02, 0x00, 0x81, 0xe0], 0x1000);
let instruction = decoder.decode().unwrap();
assert_eq!(instruction.to_string(), "add r0, r1, r2");
let mut uses = Vec::new();
instruction.effects().registers(|a| uses.push((a.storage, a.access)));
assert!(uses.contains(&(Storage::Register(Register::R1), Access::Read)));
assert!(uses.contains(&(Storage::Register(Register::R2), Access::Read)));
assert!(uses.contains(&(Storage::Register(Register::R0), Access::Write)));
```

### Assemble text into a block

Each backend provides `text::parse` and `Block::append_text`. Labels are local to one text fragment. Thumb IT state carries across fragments, so the two conditional moves below inherit their conditions from the first fragment.

```rust
use niceasm::aarch32::{text, Isa};

let mut block = text::parse(Isa::T32, "ite eq").unwrap();
block.append_text("moveq r0, #1\nmovne r0, #0\nbx lr").unwrap();
let (bytes, _) = block.encode(0x1000).unwrap();
assert_eq!(bytes, [0x0c, 0xbf, 0x01, 0x20, 0x00, 0x20, 0x70, 0x47]);
```

`ParseError` identifies the line and byte column. When placement fails later, `BlockError::source` carries a `SourceSpan` with the fragment number, line and column.

### Move a branch and its target

Direct branches to an imported instruction follow it to its new address. Data references keep their targets unless explicitly bound to a label.

```rust
use niceasm::x86::{Bitness::Bits64, Decoder, FarBranch, relocate};

let mut decoder = Decoder::new(Bits64, &[0xeb, 0x00, 0xc3], 0x1000);
let jump = decoder.decode_record().unwrap();
let ret = decoder.decode_record().unwrap();
assert_eq!(jump.instruction().near_branch_target(), Some(0x1002));

let (bytes, _) = relocate(Bits64, &[jump, ret], 0x2000, FarBranch::None).unwrap();
let moved = Decoder::new(Bits64, &bytes, 0x2000).decode().unwrap();
assert_eq!(moved.near_branch_target(), Some(0x2002));
```

For Intel text, `Formatter::with_ip(start)` prints an IP-relative target using `.` for the instruction start. Reassembling at the same address preserves the target even when the selected encoding changes length. `with_next_ip(end)` prints the displacement from the end of the original instruction.
