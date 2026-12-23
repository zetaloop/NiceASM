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
mod macros;
mod memory;
mod metadata;
mod stack;
mod state;
pub mod text;
mod vex;

pub use crate::Runs;
pub use address::Address;
pub use assembler::{AssembleError, Assembly, AssemblyTarget, assemble, assemble_with};
#[doc(hidden)]
pub use block::Binding;
pub use block::{
    Block, BlockEntry, BlockError, BlockErrorKind, BlockInput, BlockLayout, EntryMap, FarBranch,
    Label, Target, encode_blocks, relocate, relocate_blocks, relocate_into,
};
pub use cpu::Requirements;
pub use decoder::{
    ConstantOffsets, DecodeError, Decoder, DecoderOptions, EditError, EncodingField, FieldKind,
    Record,
};
pub use effects::{RegisterAccess, RegisterBits};
pub use encoder::{EncodeError, encode};
pub use environment::{Environment, Mode, ShadowStacks};
pub use far::{FarTarget, GateCode};
pub use flags::FlagEffects;
pub use formatter::{Formatted, Formatter, Symbol, SymbolKind, Syntax};
pub use generated::cpu::Feature;
pub use generated::{Code, IsaSet, Mnemonic, Register, RegisterClass};
pub use instruction::{
    AddressTerm, Broadcast, Effects, Error, Instruction, Memory, Modifiers, Operand, RegisterInput,
    RegisterValues, Repeat, Rounding, Snapshot,
};
pub use memory::{
    AddressState, ControlValue, MaskLayout, MemoryAccess, MemoryAddress, MemoryRange, MemorySpace,
};
pub use metadata::{
    Access, Bitness, Condition, Encoding, FlowControl, Opcode, OperandInfo, OperandKind,
    OperandSpec,
};
pub use state::{ComponentMask, ContextSwitch, StateAccess, StateIndex, StateResource, StateTable};
