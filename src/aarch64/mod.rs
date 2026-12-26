//! A64 instructions, decoded from a word with [`decode`] or from a byte stream with [`Decoder`].
//!
//! [`Instruction::operand`] and [`Instruction::set_operand`] use positions in the base encoding. For example, `cmp x0, x1` is encoded as `subs xzr, x0, x1`. Operand zero is `xzr` on the instruction and `x0` on the alias returned by [`Instruction::preferred`].
//!
//! [`encode`] recomputes PC-relative fields at the new instruction address. For `ADRP` the target is a page address. Use `Block::push_lo12` to refer to the same label in the `ADD` or memory instruction that supplies the offset within that page.

macro_rules! field {
    ($e:expr) => {
        match $e {
            Some(v) => v,
            None => return Err(Error::Operand),
        }
    };
}

macro_rules! locate {
    ($list:expr, |$v:ident| $cond:expr) => {{
        let mut n = 0;
        loop {
            if n == $list.len() {
                return Err(Error::Operand);
            }
            let $v = &$list[n];
            if $cond {
                break n;
            }
            n += 1;
        }
    }};
}

mod alias;
#[cfg(feature = "alloc")]
mod block;
pub mod cpu;
mod effects;
mod formatter;
mod generated;
mod immediate;
#[cfg(feature = "alloc")]
mod macros;
mod matrix;
mod memory;
mod operand;
mod record;
mod register;
mod relative;
mod selector;
mod system;
#[cfg(feature = "alloc")]
pub mod text;
mod vector;

use core::fmt;

pub use crate::arm::{Condition, Feature, Flag, FloatImm, Imm};
pub use crate::{Flow, FlowKind, Runs, Symbol};
crate::format::mnemonic_display!();
use alias::Spelling;
pub use alias::{AssemblyRequest, Preferred, assemble};
#[cfg(feature = "alloc")]
pub use block::{
    Block, BlockEntry, BlockError, BlockErrorKind, BlockInput, BlockLayout, EntryMap, Label,
    Target, encode_blocks, relocate, relocate_blocks, relocate_into,
};
pub use cpu::Requirements;
pub use effects::{
    Access, BarrierAccess, BarrierCondition, BarrierEffect, BarrierKind, BlockSize, Effects,
    Environment, ExceptionLevel, FlagEffects, MaintenanceScope, MemoryAccess, MemoryAddress,
    MemoryDirection, MemoryOperation, MemoryOrder, MemoryRange, MopsCursor, MopsProgress,
    MopsRegion, MopsStage, RegisterAccess, RegisterInput, RegisterValues, Selection, Snapshot,
    StateAccess, StateOperation, StateResource, Storage, TransitionEntry, TransitionTable,
    TransitionTarget, VectorLengths, VectorUnit,
};
pub use formatter::{Formatted, Formatter, SymbolKind};
pub use generated::system::PstateField;
pub use matrix::{ArraySlice, SliceDirection, Tile, TileMask, TileSlice, Zt0};
use memory::AddressForm;
pub use memory::{Memory, Offset, Writeback};
pub use operand::{ImmShift, Operand, ShiftedImm};
use operand::{Slot, extract};
pub use record::{Record, decode_record};
use register::RegisterForm;
pub use register::{
    Arrangement, Modifier, ModifierKind, PredicateSlice, Predication, RegOperand, Register,
    RegisterClass,
};
use relative::Relative;
use selector::Selector;
pub use selector::{Barrier, Hint, PredicatePattern, Prefetch, VectorCount};
pub use system::{SysOp, SysReg};
pub use vector::RegList;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Code(u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mnemonic(u16);

impl Mnemonic {
    #[doc(hidden)]
    pub const fn resolve_address(self, operands: &mut [Operand]) {
        if self.takes_target()
            && let Some(last) = operands.last_mut()
            && let Operand::Immediate(address) = *last
        {
            *last = Operand::Address(address);
        }
    }
}

struct Form {
    value: u32,
    mask: u32,
    flow: Flow,
    upper: bool,
    first: u8,
}

impl Code {
    const fn form(self) -> &'static Form {
        &generated::FORMS[self.0 as usize]
    }

    pub const fn mnemonic(self) -> Mnemonic {
        generated::MNEMONICS[self.0 as usize]
    }

    pub const fn flow(self) -> Flow {
        self.form().flow
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    UnknownInstruction,
    NoMoreBytes,
    OperandCount,
    Operand,
    UnsupportedTarget,
    Alignment,
    Displacement,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::UnknownInstruction => "unrecognized instruction",
            Self::NoMoreBytes => "incomplete instruction",
            Self::OperandCount => "incorrect operand count",
            Self::Operand => "invalid operand",
            Self::UnsupportedTarget => "no encoding known to be supported by the target CPU",
            Self::Alignment => "misaligned target",
            Self::Displacement => "target out of range",
        })
    }
}

impl core::error::Error for Error {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Instruction {
    target: u64,
    fields: u32,
    code: Code,
}

impl Instruction {
    pub const fn new(code: Code, operands: &[Operand]) -> Result<Self, Error> {
        pass!(Self::from_operands(code, operands)).checked()
    }

    const fn from_operands(code: Code, operands: &[Operand]) -> Result<Self, Error> {
        let slots = code.slots();
        if operands.len() != slots.len() {
            return Err(Error::OperandCount);
        }
        let (mut result, mut assigned) = Self::blank(code);
        let mut i = code.form().first as usize;
        let mut remaining = slots.len();
        while remaining != 0 {
            pass!(result.put(slots[i], operands[i], &mut assigned));
            i += 1;
            if i == slots.len() {
                i = 0;
            }
            remaining -= 1;
        }
        Ok(result)
    }

    const fn blank(code: Code) -> (Self, u32) {
        let form = code.form();
        (
            Self {
                code,
                fields: form.value,
                target: 0,
            },
            form.mask,
        )
    }

    const fn put(&mut self, slot: Slot, op: Operand, assigned: &mut u32) -> Result<(), Error> {
        if let (Slot::Address, Operand::Address(target)) = (slot, op) {
            self.target = target;
            return Ok(());
        }
        let (bits, mask) = pass!(slot.encode(op, self.fields));
        if (bits ^ self.fields) & *assigned & mask != 0 {
            return Err(Error::Operand);
        }
        self.fields |= bits;
        *assigned |= mask;
        Ok(())
    }

    const fn checked(self) -> Result<Self, Error> {
        if generated::accepts(self.code, self.fields) {
            Ok(self)
        } else {
            Err(Error::Operand)
        }
    }

    pub const fn code(&self) -> Code {
        self.code
    }

    pub const fn mnemonic(&self) -> Mnemonic {
        self.spell(self.code.mnemonic())
    }

    pub const fn flow(&self) -> Flow {
        self.code.flow()
    }

    const fn spell(&self, base: Mnemonic) -> Mnemonic {
        Mnemonic(base.0 + (self.code.form().upper as u16 & (self.fields >> 30) as u16))
    }

    #[inline(always)]
    pub fn operand(&self, index: usize) -> Option<Operand> {
        self.code.slots().get(index).map(|slot| slot.read(self))
    }

    pub fn operands(&self) -> impl ExactSizeIterator<Item = Operand> + DoubleEndedIterator + '_ {
        self.code.slots().iter().map(|s| s.read(self))
    }

    /// Changes operands that share encoding fields in a single operation.
    pub fn set_operands(&mut self, operands: &[Operand]) -> Result<(), Error> {
        *self = Self::new(self.code, operands)?;
        Ok(())
    }

    pub fn set_operand(&mut self, index: usize, operand: Operand) -> Result<(), Error> {
        let slots = self.code.slots();
        if index >= slots.len() {
            return Err(Error::OperandCount);
        }
        let (mut updated, mut assigned) = Self::blank(self.code);
        let first = usize::from(self.code.form().first);
        for i in (first..slots.len()).chain(0..first) {
            let slot = slots[i];
            updated.put(
                slot,
                if i == index { operand } else { slot.read(self) },
                &mut assigned,
            )?;
        }
        *self = updated.checked()?;
        Ok(())
    }

    /// The explicitly addressed destination of a direct control transfer.
    pub fn branch_target(&self) -> Option<u64> {
        matches!(
            self.flow().kind,
            FlowKind::DirectJump | FlowKind::DirectCall
        )
        .then_some(self.target)
    }

    /// The NZCV condition of the base encoding, before preferred-alias inversion.
    pub fn condition(&self) -> Option<Condition> {
        self.code.condition(self)
    }

    /// Whether the architecture leaves the execution of this operand combination constrained unpredictable.
    pub fn unpredictable(&self) -> bool {
        generated::unpredictable(self.code, self.fields)
    }
}

/// Decodes an A64 word at the address of its first byte.
#[inline]
pub fn decode(word: u32, ip: u64) -> Result<Instruction, Error> {
    let (code, word) = generated::identify(word).ok_or(Error::UnknownInstruction)?;
    let (fields, target) = match code.relative() {
        Some(rule) => {
            let (raw, mask) = extract(rule.wire, word);
            (word & !mask, rule.base(ip).wrapping_add(rule.offset(raw)))
        }
        None => (word, 0),
    };
    Ok(Instruction {
        code,
        fields,
        target,
    })
}

pub fn encode(instruction: &Instruction, ip: u64) -> Result<u32, Error> {
    encode_word(instruction, instruction.fields, ip)
}

fn encode_word(instruction: &Instruction, word: u32, ip: u64) -> Result<u32, Error> {
    let Some(rule) = instruction.code.relative() else {
        return Ok(word);
    };
    rule.encode(word, ip, instruction.target)
}

#[derive(Clone)]
pub struct Decoder<'a> {
    data: &'a [u8],
    start: u64,
    position: usize,
}

impl<'a> Decoder<'a> {
    pub const fn new(data: &'a [u8], ip: u64) -> Self {
        Self {
            data,
            start: ip,
            position: 0,
        }
    }

    pub const fn position(&self) -> usize {
        self.position
    }

    pub const fn ip(&self) -> u64 {
        self.start.wrapping_add(self.position as u64)
    }

    pub fn decode(&mut self) -> Result<Instruction, Error> {
        let ip = self.ip();
        decode(self.word()?, ip)
    }

    fn word(&mut self) -> Result<u32, Error> {
        let Some(bytes) = self.data[self.position..].first_chunk::<4>() else {
            self.position = self.data.len();
            return Err(Error::NoMoreBytes);
        };
        self.position += 4;
        Ok(u32::from_le_bytes(*bytes))
    }
}

impl Decoder<'_> {
    pub fn records(mut self) -> impl core::iter::FusedIterator<Item = Result<Record, Error>> {
        core::iter::from_fn(move || (self.position < self.data.len()).then(|| self.decode_record()))
            .fuse()
    }
}

impl Iterator for Decoder<'_> {
    type Item = Result<Instruction, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        (self.position < self.data.len()).then(|| self.decode())
    }
}

impl core::iter::FusedIterator for Decoder<'_> {}
