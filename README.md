# <img height="80" alt="NiceASM" src="https://raw.githubusercontent.com/zetaloop/NiceASM/HEAD/niceasm.svg" />

NiceASM is a `no_std` Rust library for decoding, editing, assembling and relocating x86 and Arm machine code.

It has no external Rust dependencies. You can decode, edit, assemble and encode individual instructions without heap allocation.

## Choosing a backend

The default build includes `x86` (16, 32 and 64 bits), `aarch32` (A32 and Thumb) and `aarch64` (A64) on every host. To shorten build times, you can select individual backends. This example builds both Arm backends for a target without a global allocator.

```toml
[dependencies]
niceasm = { version = "0.1", default-features = false, features = ["aarch32", "aarch64"] }
```

The `alloc` feature enables blocks, relocation, assembly macros, text parsing and formatting into a new `String`. It is on by default. `Formatter::write` works with any `core::fmt::Write` even without `alloc`.

## Editing in place

`decode_record()` keeps the original bytes and field positions. This patch changes `mov rax, [rcx + 8]` to `mov rdx, [rcx + 8]`. If an edit needs a larger field or an extra prefix, `edit` returns an error and leaves the record intact.

```rust
use niceasm::x86::{Bitness, Decoder, Register};

let mut decoder = Decoder::new(Bitness::Bits64, &[0x48, 0x8b, 0x41, 0x08], 0x1000);
let mut record = decoder.decode_record().unwrap();
record.edit(|inst| inst.set_operand(0, Register::RDX.into())).unwrap();
assert_eq!(record.bytes(), &[0x48, 0x8b, 0x51, 0x08]);
```

If the replacement needs more space, use `decode()` to get an `Instruction` you can edit and encode again. When you pass an `Instruction` to `Block::push`, NiceASM can widen a branch to reach its target. Use `push_exact` when the branch must keep its original width.

## Moving code

`Block::from_entries` updates direct branches between instructions you move together. To insert code between them, use `map_entries` to assign each instruction a label, then place the labels as you build the block.

Here `jmp` originally targets the `ret` immediately after it. Inserting a `nop` between them changes the displacement from zero to one.

```rust
use niceasm::x86::{Bitness::Bits64, Block, Decoder};

let mut decoder = Decoder::new(Bits64, &[0xeb, 0x00, 0xc3], 0x1000);
let entries = [decoder.decode_record().unwrap(), decoder.decode_record().unwrap()];
let mut block = Block::new(Bits64);
let map = block.map_entries(&entries);
block.place(map.label(0)).push_mapped(&map, &entries[0]);
niceasm::x86!(block; nop;);
block.place(map.label(1)).push_mapped(&map, &entries[1]);

let (bytes, layout) = block.encode(0x2000).unwrap();
assert_eq!(bytes, [0xeb, 0x01, 0x90, 0xc3]);
assert_eq!(layout.label_ip(map.label(1)), Some(0x2003));
```

The jump skips the `nop` because the second label is on `ret`. Place that label before the `nop` to execute it on this path.

IP-relative data references keep their original addresses even when they point into the block being moved. Use `push_target` to redirect a reference to a label.

## Assembling a block

Use `@done` for a label local to one macro invocation. Here `@{done}` refers to a label created in Rust, so we can look up its address after encoding the block.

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

`Block::with_cpu` applies the same target to macro instructions, `emit` and `append_text`. Only encodings known to be supported qualify. Use `cpu::baseline` when you know some of the processor's features, or `cpu::exact` when the list is complete.

## Inspecting conditional effects

For `subeq sp, sp, #16`, the stack adjustment depends on the incoming zero flag. The register callback can supply just that bit.

```rust
use niceasm::aarch32::{Decoder, Flag, Isa, RegisterInput};

let mut decoder = Decoder::new(Isa::A32, &[0x10, 0xd0, 0x4d, 0x02], 0x1000);
let instruction = decoder.decode().unwrap();
let delta = |z| instruction.effects().with_registers(|input| match input {
    RegisterInput::Flag(Flag::Z) => z,
    _ => None,
}).stack_delta();

assert_eq!(delta(None), None);
assert_eq!(delta(Some(0)), Some(0));
assert_eq!(delta(Some(1)), Some(-16));
```

Return `None` for any register value you don't know. In this example, if `Z` is unknown, `registers()` reports the write to `sp` as conditional.

## Assembling text at runtime

Each call to `append_text` has its own labels. In Thumb code, an IT block can begin in one call and continue in the next.

```rust
use niceasm::aarch32::{text, Isa};

let mut block = text::parse(Isa::T32, "ite eq").unwrap();
block.append_text("moveq r0, #1\nmovne r0, #0\nbx lr").unwrap();
let (bytes, _) = block.encode(0x1000).unwrap();
assert_eq!(bytes, [0x0c, 0xbf, 0x01, 0x20, 0x00, 0x20, 0x70, 0x47]);
```

Some errors, such as an out-of-range branch, depend on the final instruction addresses. For statements added as text, `BlockError::location` identifies the original fragment, line and byte column.

In Intel syntax, `[rip + 8]` refers to an address eight bytes past the end of the instruction. `[rip + . + 8]` counts from its start. Use `Formatter::with_ip(start)` for the second form when reassembly at the same address might change the instruction length.

## Building from a Git checkout

The crates.io package includes generated Rust sources. A Git checkout needs Python, Clang and Rust with `rustfmt` to generate them from the revisions in `sources.json`.

```sh
python prepare.py
cargo build
```

`python prepare.py --update` selects new upstream revisions and regenerates the sources.
