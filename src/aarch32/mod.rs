//! A32 and Thumb (T32), selected by [`Isa`].
//!
//! Use [`Decoder::thumb`] to resume decoding in an IT block. [`Record::it_state`] gives the state on entry, while [`Decoder::it_state`] gives the state for the next instruction.
//!
//! [`Instruction::operand`] uses the operand order of the base encoding. Use [`Instruction::preferred`] for the mnemonic and operands shown in assembly.

mod alias;
#[cfg(feature = "alloc")]
mod block;
pub mod cpu;
mod effects;
mod formatter;
mod generated;
mod immediate;
mod it;
#[cfg(feature = "alloc")]
mod macros;
mod memory;
mod operand;
mod record;
mod relative;
mod system;
#[cfg(feature = "alloc")]
pub mod text;

pub use crate::arm::barrier::{
    BarrierAccess, BarrierCondition, BarrierEffect, BarrierKind, MaintenanceScope,
};
pub use crate::arm::state::{StateAccess, StateOperation, StateResource};
pub use crate::arm::{
    Access, Condition, Feature, Flag, FloatImm, Imm, MemoryDirection, MemoryOrder,
};
pub use crate::{Flow, FlowKind, Runs, Symbol};
crate::format::mnemonic_display!();
use alias::Binding;
pub use alias::{Assembly, AssemblyTarget, Preferred, ThumbWidth, assemble};
#[cfg(feature = "alloc")]
pub use block::{
    Block, BlockEntry, BlockError, BlockErrorKind, BlockInput, BlockLayout, EntryMap, EntryState,
    Label, Target, encode_blocks, relocate, relocate_blocks, relocate_into,
};
use core::fmt;
pub use cpu::Requirements;
pub use effects::{
    A64SysReg, Effects, Environment, FlagEffects, MemoryAccess, MemoryAddress, MemoryOperation,
    MemoryRange, Mode, RegisterAccess, RegisterInput, RegisterValues, Snapshot, Storage,
};
pub use formatter::{Formatted, Formatter, SymbolKind};
use immediate::Expansion;
pub use it::{ItSlot, ItState};
use memory::{AddressForm, Direction, IndexShift};
pub use memory::{Memory, Offset, Writeback};
pub use operand::{
    BankedReg, Barrier, BitRange, Operand, Psr, RegList, Register, Shift, ShiftKind, VReg,
};
use operand::{Base, Field, Slot, Structure};
pub use record::{Decoder, Encoded, Record, encode};
use relative::{OffsetKind, Relative};
pub use system::SysReg;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Isa {
    A32,
    T32,
}

impl Isa {
    fn pc(self, ip: u32) -> u32 {
        ip.wrapping_add(match self {
            Self::A32 => 8,
            Self::T32 => 4,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    NoMoreBytes,
    UnknownInstruction,
    UnsupportedTarget,
    OperandCount,
    Operand,
    Condition,
    Alignment,
    Displacement,
    Layout,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoMoreBytes => "incomplete instruction",
            Self::UnknownInstruction => "unrecognized instruction",
            Self::UnsupportedTarget => "instruction not supported by the target",
            Self::OperandCount => "incorrect operand count",
            Self::Operand => "invalid operand",
            Self::Condition => "incompatible condition or IT slot",
            Self::Alignment => "misaligned target",
            Self::Displacement => "target out of range",
            Self::Layout => "incompatible instruction layout",
        })
    }
}

impl core::error::Error for Error {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Code(u16);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mnemonic(u16);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Arm,
    Narrow,
    Wide,
}
impl Encoding {
    fn thumb(first: u32) -> Self {
        if first >= 0xe800 {
            Self::Wide
        } else {
            Self::Narrow
        }
    }
    fn byte_len(self) -> usize {
        if self == Self::Narrow { 2 } else { 4 }
    }
}
enum Predicate {
    Always,
    It,
    Field(u8),
}
struct Form {
    encoding: Encoding,
    transform: u8,
    value: u32,
    mnemonic: Mnemonic,
    predicate: Predicate,
    has_flags: bool,
    constrained_condition: bool,
}

impl Code {
    fn canonical(self, word: u32) -> u32 {
        let word = word & !self.reserved() | self.form().value;
        if self.copied_source() {
            word & !0xf0000 | (word & 15) << 16
        } else {
            word
        }
    }

    fn form(self) -> &'static Form {
        &generated::FORMS[self.0 as usize]
    }

    fn fields(self) -> &'static [Field] {
        generated::LAYOUTS[self.0 as usize].fields()
    }

    fn slot(self, index: usize) -> Option<&'static Slot> {
        self.fields().get(index).map(Field::slot)
    }

    pub fn isa(self) -> Isa {
        match self.form().encoding {
            Encoding::Arm => Isa::A32,
            _ => Isa::T32,
        }
    }

    pub fn byte_len(self) -> usize {
        self.form().encoding.byte_len()
    }

    pub fn mnemonic(self) -> Mnemonic {
        self.form().mnemonic
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Instruction {
    fields: u32,
    target: u32,
    code: Code,
    slot: ItSlot,
}

impl Instruction {
    /// Constructs a fixed encoding. An omitted condition inherits the current IT slot.
    pub fn new(
        code: Code,
        slot: ItSlot,
        condition: Option<Condition>,
        operands: &[Operand],
    ) -> Result<Self, Error> {
        Self::from_operands(code, slot, operands)?.with_condition(condition)
    }

    fn from_operands(code: Code, slot: ItSlot, operands: &[Operand]) -> Result<Self, Error> {
        if operands.len() != code.fields().len() {
            return Err(Error::OperandCount);
        }
        let inst = Self::build(code, slot, |i| operands[i])?;
        inst.check_base(operands.first().copied())?;
        Ok(inst)
    }

    fn check_base(&self, requested: Option<Operand>) -> Result<(), Error> {
        if self.code == Code::LDM_T1 && self.operand(0) != requested {
            return Err(Error::Operand);
        }
        Ok(())
    }

    fn build(code: Code, slot: ItSlot, operand: impl Fn(usize) -> Operand) -> Result<Self, Error> {
        let mut inst = Self {
            code,
            slot,
            fields: code.form().value,
            target: 0,
        };
        for (i, field) in code.fields().iter().enumerate() {
            field.slot().put(&mut inst, operand(i))?;
        }
        inst.fields = code.canonical(inst.fields);
        if generated::identify(code.form().encoding, inst.fields) != Some(code) {
            return Err(Error::Operand);
        }
        Ok(inst)
    }

    // Variable condition fields are disjoint from operand bits. EQ is valid in both ISAs.
    fn with_condition(mut self, condition: Option<Condition>) -> Result<Self, Error> {
        if self.code.isa() == Isa::A32 && self.slot != ItSlot::Outside {
            return Err(Error::Condition);
        }
        match self.code.form().predicate {
            Predicate::Field(pos) => {
                let c = condition.unwrap_or(Condition::Al);
                if c == Condition::Nv || (c == Condition::Al && self.code.isa() == Isa::T32) {
                    return Err(Error::Condition);
                }
                self.fields |= (c as u32) << pos;
            }
            _ if condition.is_some_and(|c| c != self.condition().unwrap_or(Condition::Al)) => {
                return Err(Error::Condition);
            }
            _ => {}
        }
        Ok(self)
    }

    pub const fn code(&self) -> Code {
        self.code
    }

    pub const fn it_slot(&self) -> ItSlot {
        self.slot
    }

    pub fn mnemonic(&self) -> Mnemonic {
        if self.slot == ItSlot::Outside {
            self.code.outside()
        } else {
            self.code.mnemonic()
        }
    }

    pub fn condition(&self) -> Option<Condition> {
        match self.code.form().predicate {
            Predicate::Always => None,
            Predicate::It => self.slot.condition(),
            Predicate::Field(pos) => Some(Condition::ALL[(self.fields >> pos & 15) as usize]),
        }
    }

    /// Includes transfers selected by the destination register or register list and the current IT slot.
    pub fn flow(&self) -> Flow {
        self.code.control(self)
    }

    fn adr_pc(&self) -> bool {
        matches!(self.code, Code::ADR_A1 | Code::ADR_A2) && self.fields >> 12 & 15 == 15
    }

    fn bx_pc(&self) -> bool {
        self.mnemonic() == Mnemonic::BX && self.operand(0) == Some(Register::PC.into())
    }

    /// Instruction set entered when the transfer is taken, if statically known.
    pub fn branch_isa(&self) -> Option<Isa> {
        if self.adr_pc() {
            return Some(if self.target & 1 != 0 {
                Isa::T32
            } else {
                Isa::A32
            });
        }
        if self.bx_pc() {
            return Some(Isa::A32);
        }
        self.code.relative()?.is_branch().then(|| match self.code {
            Code::BL_I_A2 => Isa::T32,
            Code::BL_I_T2 => Isa::A32,
            _ => self.code.isa(),
        })
    }

    /// Unambiguous destination byte address. The Thumb state bit is separate.
    pub fn branch_target(&self) -> Option<u32> {
        if self.adr_pc() {
            return (self.target & 3 != 2).then_some(self.target & !1);
        }
        self.code.relative()?.is_branch().then_some(self.target)
    }

    fn branch_at(&self, ip: u32) -> Option<u32> {
        if self.bx_pc() {
            let pc = self.code.isa().pc(ip);
            (pc & 3 == 0).then_some(pc)
        } else {
            self.branch_target()
        }
    }

    pub fn unpredictable(&self) -> bool {
        self.invalid_operands() || self.code.execution_constraint(self)
    }

    fn invalid_operands(&self) -> bool {
        self.code.constrained(self) || self.adr_pc() && self.target & 3 == 2
    }

    fn writeback_listed(&self) -> bool {
        self.fields & (1 << 21) != 0 && self.fields & (1 << (self.fields >> 16 & 15)) != 0
    }

    fn list(&self) -> RegList {
        let index = usize::from(!matches!(self.code.slot(0), Some(Slot::Structure(..))));
        match self.operand(index) {
            Some(Operand::Vectors(list) | Operand::Broadcast(list) | Operand::Lanes(list, _)) => {
                list
            }
            _ => unreachable!(),
        }
    }

    pub fn operand(&self, index: usize) -> Option<Operand> {
        self.code.fields().get(index).map(|s| s.read(self))
    }

    pub fn operands(&self) -> impl ExactSizeIterator<Item = Operand> + DoubleEndedIterator + '_ {
        self.code.fields().iter().map(|s| s.read(self))
    }

    /// Changes operands that share encoding fields in a single operation.
    pub fn set_operands(&mut self, operands: &[Operand]) -> Result<(), Error> {
        *self = Self::new(self.code, self.slot, self.condition(), operands)?;
        Ok(())
    }

    pub fn set_operand(&mut self, index: usize, operand: Operand) -> Result<(), Error> {
        let fields = self.code.fields();
        if index >= fields.len() {
            return Err(Error::OperandCount);
        }
        let updated = Self::build(self.code, self.slot, |i| {
            if i == index {
                operand
            } else {
                fields[i].read(self)
            }
        })?;
        if index == 0 {
            updated.check_base(Some(operand))?;
        }
        *self = updated.with_condition(self.condition())?;
        Ok(())
    }
}
