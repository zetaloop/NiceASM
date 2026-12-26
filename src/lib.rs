#![no_std]

//! Decode, edit, assemble and relocate x86 and Arm machine code.
//!
//! The `x86`, `aarch32` (A32 and Thumb) and `aarch64` backends work independently of the host. Only blocks, relocation, assembly macros, text parsing and owned buffers require `alloc`.
//!
//! ## Editing and relocating instructions
//!
//! Use `Decoder::decode_record` for an in-place edit. `Record::edit` leaves the record unchanged if the replacement doesn't fit. If a branch may need more space, pass the `Instruction` returned by `Decoder::decode` to `Block::push`.
//!
//! `Block::from_entries` updates direct branches between entries in the same slice. To move several blocks with branches between them, pass them together to `relocate_blocks`.
//!
//! ## Hardware support and execution state
//!
//! `requirements()` describes which CPUs support an encoding. An instruction can still require a higher privilege level than the current one. Use `effects()` with the known execution state to find out which registers and memory locations the instruction may access.

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(feature = "aarch32", feature = "aarch64"))]
mod arm;
mod flow;
#[cfg(any(feature = "aarch32", feature = "aarch64", feature = "x86"))]
mod format;
#[cfg(any(feature = "aarch32", feature = "aarch64", feature = "x86"))]
pub use format::Symbol;
#[cfg(all(
    feature = "alloc",
    any(feature = "aarch32", feature = "aarch64", feature = "x86")
))]
mod label;
#[cfg(any(feature = "aarch32", feature = "aarch64", feature = "x86"))]
#[macro_use]
mod macros;
#[cfg(all(
    feature = "alloc",
    any(feature = "aarch32", feature = "aarch64", feature = "x86")
))]
#[doc(hidden)]
pub use macros::assembly as __niceasm;
#[cfg(any(feature = "aarch32", feature = "aarch64", feature = "x86"))]
mod names;
mod runs;
#[cfg(all(
    feature = "alloc",
    any(feature = "aarch32", feature = "aarch64", feature = "x86")
))]
mod text;
pub use flow::{Flow, FlowKind};
pub use runs::Runs;
#[cfg(all(
    feature = "alloc",
    any(feature = "aarch32", feature = "aarch64", feature = "x86")
))]
pub use text::SourceLocation;

#[cfg(feature = "aarch32")]
pub mod aarch32;
#[cfg(feature = "aarch64")]
pub mod aarch64;
#[cfg(feature = "x86")]
pub mod x86;
