//! 16-, 32- and 64-bit x86. Stream positions wrap at the code width unless [`CodeMode::Bits16Wide`] selects 32-bit offsets for 16-bit code.
//!
//! A [`Code`] selects an encoding. To let the assembler choose among encodings, pass a mnemonic to [`assemble`].
//!
//! [`Formatter::with_ip`] measures IP-relative addresses from the start of the instruction. [`Formatter::with_next_ip`] measures them from the end. If reassembly changes the instruction length at the same address, only the first form preserves the target.
//!
//! [`Instruction::effects`] accepts a [`Bitness`] for queries that need only the code size. Supply an [`Environment`] to specify additional facts such as the stack address size.

macro_rules! need {
    ($e:expr, $err:ident) => {
        match $e {
            Some(v) => v,
            None => return Err($crate::x86::EncodeError::$err),
        }
    };
}

mod address;
mod assembler;
#[cfg(feature = "alloc")]
mod block;
pub mod cpu;
mod decoder;
mod effects;
mod encoder;
mod environment;
mod evex;
mod far;
mod flags;
mod formatter;
mod generated;
mod instruction;
#[cfg(feature = "alloc")]
mod macros;
mod memory;
mod metadata;
mod stack;
mod state;
#[cfg(feature = "alloc")]
pub mod text;
mod vex;

pub use crate::{Runs, Symbol};
crate::format::mnemonic_display!();
pub use address::Address;
pub use assembler::{AssembleError, Assembly, AssemblyTarget, assemble};
#[doc(hidden)]
#[cfg(feature = "alloc")]
pub use block::Binding;
#[cfg(feature = "alloc")]
pub use block::{
    Block, BlockEntry, BlockError, BlockErrorKind, BlockInput, BlockLayout, EntryMap, FarBranch,
    Label, Target, encode_blocks, relocate, relocate_blocks, relocate_into,
};
pub use cpu::Requirements;
pub use decoder::{
    Cet, ConstantOffsets, DecodeError, Decoder, DecoderOptions, EditError, EncodingField,
    FieldKind, PrefetchMode, Record,
};
pub use effects::{RegisterAccess, RegisterBits};
#[cfg(feature = "alloc")]
pub use encoder::encode_into;
pub use encoder::{EncodeError, Encoded, encode};
pub use environment::{Environment, Mode, ShadowStacks};
pub use far::{FarTarget, GateCode};
pub use flags::FlagEffects;
pub use formatter::{Formatted, Formatter, SymbolKind, Syntax};
pub use generated::cpu::Feature;
pub use generated::{Code, IsaSet, Mnemonic, Register, RegisterClass};
#[doc(hidden)]
pub use instruction::AddressTerm;
pub use instruction::{
    Broadcast, Effects, Error, Instruction, Memory, Modifiers, Operand, RegisterInput,
    RegisterValues, Repeat, Rounding, Snapshot,
};
pub use memory::{
    AddressState, ControlValue, MaskLayout, MemoryAccess, MemoryAddress, MemoryRange, MemorySpace,
};
pub use metadata::{
    Access, Bitness, CodeMode, Condition, Encoding, FlowControl, Opcode, OperandInfo, OperandKind,
    OperandSpec,
};
pub use state::{ComponentMask, ContextSwitch, StateAccess, StateIndex, StateResource, StateTable};

impl core::fmt::Display for Register {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}
