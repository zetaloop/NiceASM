mod alias;
mod block;
pub mod cpu;
mod effects;
mod generated;
mod immediate;
mod it;
mod macros;
mod memory;
mod operand;
mod record;
mod relative;
mod system;
pub mod text;

pub use crate::Runs;
pub use crate::arm::barrier::{
    BarrierAccess, BarrierCondition, BarrierEffect, BarrierKind, MaintenanceScope,
};
pub use crate::arm::state::{StateAccess, StateOperation, StateResource};
pub use crate::arm::{
    Access, Condition, Feature, Flag, FloatImm, Imm, MemoryDirection, MemoryOrder,
};
use alias::Binding;
pub use alias::{Assembly, AssemblyTarget, Preferred, ThumbWidth, assemble};
use alloc::string::String;
pub use block::{
    Block, BlockEntry, BlockError, BlockErrorKind, BlockInput, BlockLayout, EntryMap, Label,
    Target, encode_blocks, relocate, relocate_blocks, relocate_into,
};
use core::fmt;
pub use cpu::Requirements;
pub use effects::{
    A64SysReg, Effects, Environment, FlagEffects, MemoryAccess, MemoryAddress, MemoryOperation,
    MemoryRange, Mode, RegisterAccess, RegisterInput, RegisterValues, Snapshot, Storage,
};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Code(u16);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mnemonic(u16);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Arm,
    Narrow,
    Wide,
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
        if self.form().encoding == Encoding::Narrow {
            2
        } else {
            4
        }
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
        if operands.len() != code.fields().len() {
            return Err(Error::OperandCount);
        }
        let inst = Self::build(code, slot, condition, |i| operands[i])?;
        inst.check_base(operands.first().copied())?;
        Ok(inst)
    }

    fn check_base(&self, requested: Option<Operand>) -> Result<(), Error> {
        if self.code == Code::LDM_T1 && self.operand(0) != requested {
            return Err(Error::Operand);
        }
        Ok(())
    }

    fn build(
        code: Code,
        slot: ItSlot,
        condition: Option<Condition>,
        operand: impl Fn(usize) -> Operand,
    ) -> Result<Self, Error> {
        let mut inst = Self {
            code,
            slot,
            fields: code.form().value,
            target: 0,
        };
        if code.isa() == Isa::A32 && slot != ItSlot::Outside {
            return Err(Error::Condition);
        }
        match code.form().predicate {
            Predicate::Field(pos) => {
                let c = condition.unwrap_or(Condition::Al);
                if c == Condition::Nv || (c == Condition::Al && code.isa() == Isa::T32) {
                    return Err(Error::Condition);
                }
                inst.fields |= (c as u32) << pos;
            }
            _ if condition.is_some_and(|c| c != inst.condition().unwrap_or(Condition::Al)) => {
                return Err(Error::Condition);
            }
            _ => {}
        }
        for (i, field) in code.fields().iter().enumerate() {
            field.slot().put(&mut inst, operand(i))?;
        }
        inst.fields = code.canonical(inst.fields);
        if generated::identify(code.form().encoding, inst.fields) != Some(code) {
            return Err(Error::Operand);
        }
        Ok(inst)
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
        self.code.constrained(self)
            || self.code.execution_constraint(self)
            || self.adr_pc() && self.target & 3 == 2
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

    pub fn set_operand(&mut self, index: usize, value: Operand) -> Result<(), Error> {
        let fields = self.code.fields();
        if index >= fields.len() {
            return Err(Error::OperandCount);
        }
        let updated = Self::build(self.code, self.slot, self.condition(), |i| {
            if i == index {
                value
            } else {
                fields[i].read(self)
            }
        })?;
        if index == 0 {
            updated.check_base(Some(value))?;
        }
        *self = updated;
        Ok(())
    }
}

impl fmt::Display for Instruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Formatter::new().write(self, f)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Formatter;

impl Formatter {
    pub const fn new() -> Self {
        Self
    }

    #[inline]
    pub fn format(&self, instruction: &Instruction) -> String {
        let mut out = String::with_capacity(32);
        self.write(instruction, &mut out).unwrap();
        out
    }

    pub fn write(&self, instruction: &Instruction, f: &mut impl fmt::Write) -> fmt::Result {
        let preferred = instruction.preferred();
        let unnamed = match instruction.mnemonic() {
            Mnemonic::MRS | Mnemonic::VMRS => instruction.operand(1),
            Mnemonic::MSR | Mnemonic::VMSR => instruction.operand(0),
            _ => None,
        }
        .is_some_and(|op| match op {
            Operand::Psr(psr) => psr.mask == Some(0),
            Operand::Banked(reg) => reg.name().is_none(),
            Operand::System(reg) => reg.name().is_none(),
            _ => false,
        });
        if unnamed
            || matches!(
                (instruction.code.slot(0), instruction.code.slot(1)),
                (Some(Slot::Structure(..)), _) | (_, Some(Slot::Vectors { .. }))
            ) && {
                let list = instruction.list();
                list.count == 0 || list.registers().is_none()
            }
            || preferred.invalid_bits()
            || matches!(instruction.code.binding(), Binding::Repeated)
                && matches!(instruction.operand(1), Some(Operand::Immediate(n)) if (n.value() as i64) < 0)
            || matches!(instruction.code.binding(), Binding::Singles)
                && preferred.operands().len() == 3
        {
            let suffix = if instruction.code.isa() == Isa::T32 {
                ".w"
            } else {
                ""
            };
            return write!(f, ".inst{suffix} {:#010x}", instruction.fields);
        }
        let mnemonic = preferred.mnemonic();
        let name = mnemonic.name();
        let (stem, suffix) = name.split_at(name.find('.').unwrap_or(name.len()));
        f.write_str(stem)?;
        if mnemonic == Mnemonic::IT
            && let Some(Operand::It(state)) = instruction.operand(0)
        {
            let c = state.slot().condition().unwrap();
            let mut tail = state.advance();
            while let Some(next) = tail.slot().condition() {
                f.write_str(if next == c { "t" } else { "e" })?;
                tail = tail.advance();
            }
            f.write_str(" ")?;
            return f.write_str(Condition::NAMES[c as usize]);
        }
        if let Some(c) = instruction.condition()
            && c != Condition::Al
        {
            f.write_str(Condition::NAMES[c as usize])?;
        }
        if preferred.wide_suffix() {
            f.write_str(".w")?;
        }
        f.write_str(suffix)?;
        if mnemonic == Mnemonic::TSB {
            return f.write_str(" csync");
        }
        for (i, op) in preferred.operands().enumerate() {
            f.write_str(if i == 0 { " " } else { ", " })?;
            match op {
                Operand::Register(r) => f.write_str(r.spelling())?,
                Operand::Vector(r) => f.write_str(r.name())?,
                Operand::Lane(r, n) => write!(f, "{}[{n}]", r.name())?,
                Operand::Vectors(list) | Operand::Lanes(list, _) | Operand::Broadcast(list) => {
                    f.write_str("{")?;
                    for (i, reg) in list.registers().unwrap().enumerate() {
                        if i != 0 {
                            f.write_str(", ")?;
                        }
                        f.write_str(reg.name())?;
                        match op {
                            Operand::Lanes(_, index) => write!(f, "[{index}]")?,
                            Operand::Broadcast(_) => f.write_str("[]")?,
                            _ => {}
                        }
                    }
                    f.write_str("}")?;
                }
                Operand::Address(_)
                    if matches!(instruction.code.slot(1), Some(Slot::Vectors { .. })) =>
                {
                    f.write_str("pc")?
                }
                Operand::Writeback(r) => {
                    f.write_str(r.spelling())?;
                    f.write_str("!")?
                }
                Operand::Barrier(option) => f.write_str(option.name().unwrap())?,
                Operand::Psr(psr) => psr.write(f)?,
                Operand::Banked(reg) => f.write_str(reg.name().unwrap())?,
                Operand::ApsrNzcv => f.write_str("apsr_nzcv")?,
                Operand::Coprocessor(cp) => write!(f, "p{cp}")?,
                Operand::CpRegister(cr) => write!(f, "c{cr}")?,
                Operand::System(reg) => f.write_str(reg.name().unwrap())?,
                Operand::Memory(m) => m.write(f)?,
                Operand::Shift(s) => s.write(f)?,
                Operand::BigEndian(big) => f.write_str(if big { "be" } else { "le" })?,
                Operand::Interrupts(mask) => {
                    for (flag, ch) in [(4, "a"), (2, "i"), (1, "f")] {
                        if mask & flag != 0 {
                            f.write_str(ch)?;
                        }
                    }
                }
                Operand::Immediate(v) if matches!(mnemonic, Mnemonic::LDC | Mnemonic::STC) => {
                    write!(f, "{{{}}}", v.value())?
                }
                Operand::Float(v) => write!(f, "#{:?}", v.value())?,
                Operand::Immediate(v) => write!(f, "#{}", v.value())?,
                Operand::RotatedImmediate(_) => write!(
                    f,
                    "#{}, #{}",
                    instruction.fields & 255,
                    (instruction.fields >> 8 & 15) * 2
                )?,
                Operand::Address(_)
                    if matches!(mnemonic, Mnemonic::LDC | Mnemonic::STC)
                        && preferred.operands().len() == 4 =>
                {
                    f.write_str("[pc]")?
                }
                Operand::Address(a) => write!(f, "{a:#x}")?,
                Operand::List(mask) | Operand::UserList(mask) | Operand::ExceptionReturn(mask) => {
                    f.write_str("{")?;
                    let mut sep = "";
                    for r in Register::ALL {
                        if mask & (1 << r as u8) != 0 {
                            f.write_str(sep)?;
                            f.write_str(r.spelling())?;
                            sep = ", ";
                        }
                    }
                    f.write_str(if matches!(op, Operand::List(_)) {
                        "}"
                    } else {
                        "}^"
                    })?;
                }
                Operand::It(_) | Operand::Bits(_) => unreachable!(),
            }
        }
        Ok(())
    }
}
