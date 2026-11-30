use std::fmt;

use super::generated::decode::State;
use super::generated::{REGISTER_SLOTS, VALUE_SLOTS};
use super::metadata::{OperandLayout, Slot};
use super::{Bitness, Code, OperandKind, Register};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Repeat {
    #[default]
    None,
    Rep,
    Repne,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rounding {
    Nearest,
    Down,
    Up,
    Zero,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Modifiers {
    pub lock: bool,
    pub repeat: Repeat,
    pub mask: Option<Register>,
    pub zeroing: bool,
    pub broadcast: bool,
    pub suppress_exceptions: bool,
    pub rounding: Option<Rounding>,
    pub no_flags: bool,
    pub default_flags: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Memory {
    pub base: Register,
    pub index: Register,
    pub scale: u8,
    /// RIP/EIP-relative operands store the absolute target.
    pub displacement: i64,
    pub segment: Register,
    pub address_size: Option<Bitness>,
    pub displacement_size: u8,
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            base: Register::INVALID,
            index: Register::INVALID,
            scale: 1,
            displacement: 0,
            segment: Register::INVALID,
            address_size: None,
            displacement_size: 0,
        }
    }
}

impl Memory {
    pub fn new(base: Register, displacement: i64) -> Self {
        Self {
            base,
            displacement,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operand {
    Register(Register),
    Memory(Memory),
    Immediate(u64),
    Branch(u64),
    FarBranch { segment: u16, offset: u32 },
}

impl Operand {
    #[inline]
    pub const fn kind(self) -> OperandKind {
        match self {
            Self::Register(_) => OperandKind::Register,
            Self::Memory(_) => OperandKind::Memory,
            Self::Immediate(_) => OperandKind::Immediate,
            Self::Branch(_) => OperandKind::Branch,
            Self::FarBranch { .. } => OperandKind::FarBranch,
        }
    }
}

impl From<Register> for Operand {
    fn from(value: Register) -> Self {
        Self::Register(value)
    }
}

impl From<Memory> for Operand {
    fn from(value: Memory) -> Self {
        Self::Memory(value)
    }
}

macro_rules! immediates {
    ($($kind:ty),*) => {
        $(impl From<$kind> for Operand {
            fn from(value: $kind) -> Self {
                Self::Immediate(value as u64)
            }
        })*
    };
}

immediates!(u8, u16, u32, u64, i8, i16, i32, i64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    OperandCount,
    OperandIndex,
    OperandKind,
    Scale,
    DisplacementSize,
    Segment,
    Mask,
    DefaultFlags,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::OperandCount => "incorrect operand count",
            Self::OperandIndex => "operand index out of bounds",
            Self::OperandKind => "incorrect operand kind",
            Self::Scale => "invalid index scale",
            Self::DisplacementSize => "invalid displacement size",
            Self::Segment => "invalid segment register",
            Self::Mask => "invalid mask register",
            Self::DefaultFlags => "default flags exceed four bits",
        })
    }
}

impl std::error::Error for Error {}

const LOCK: u32 = 1;
const REPEAT: u32 = 1;
const MASK: u32 = 3;
const ZEROING: u32 = 7;
const BROADCAST: u32 = 8;
const SAE: u32 = 9;
const ROUNDING: u32 = 10;
const NO_FLAGS: u32 = 13;
const DEFAULT_FLAGS: u32 = 14;
const SCALE: u32 = 18;
const ADDRESS_SIZE: u32 = 20;
const DISPLACEMENT_SIZE: u32 = 22;
const SEGMENT: u32 = 26;
const MEMORY_FLAGS: u32 = 0x1ffc_0000;
const MEMORY_SLOT: usize = VALUE_SLOTS - 1;
const SEGMENTS: [Register; 7] = [
    Register::INVALID,
    Register::CS,
    Register::DS,
    Register::ES,
    Register::FS,
    Register::GS,
    Register::SS,
];
const MASKS: [Register; 8] = [
    Register::K0,
    Register::K1,
    Register::K2,
    Register::K3,
    Register::K4,
    Register::K5,
    Register::K6,
    Register::K7,
];

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct Header {
    pub code: Code,
    pub layout: OperandLayout,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Instruction {
    pub(super) values: [u64; VALUE_SLOTS],
    pub(super) registers: [Register; REGISTER_SLOTS],
    base: Register,
    pub(super) index: Register,
    flags: u32,
    pub(super) header: Header,
}

#[derive(Clone, Copy)]
pub(crate) struct VectorControl {
    pub scale: u8,
    modifiers: u8,
}

impl VectorControl {
    pub(crate) const fn new(scale: u8, broadcast: bool, sae: bool, rounding: bool) -> Self {
        Self {
            scale,
            modifiers: broadcast as u8 | ((sae as u8) << 1) | ((rounding as u8) << 2),
        }
    }
}

impl State {
    #[inline]
    pub(super) fn mask_flags(&self) -> u32 {
        (u32::from(self.mask + u8::from(self.mask != 0)) << MASK)
            | (u32::from(self.zeroing) << ZEROING)
    }

    #[inline]
    pub(super) fn broadcast_flag(&self) -> u32 {
        u32::from(self.bcast != 0 && self.bcrc != 0 && self.r#mod != 3) << BROADCAST
    }

    #[inline]
    pub(super) fn rounding_flags(&self) -> u32 {
        (u32::from(self.sae != 0) << SAE) | (u32::from(self.roundc) << ROUNDING)
    }

    #[inline]
    pub(super) fn apx_flags(&self) -> u32 {
        (u32::from(self.nf != 0 && self.evvspace == 1) << NO_FLAGS)
            | (u32::from(self.dfv) << DEFAULT_FLAGS)
    }
}

impl Instruction {
    #[inline]
    pub(super) fn decoded(&mut self, code: Code, layout: OperandLayout, flags: u32) {
        self.header = Header { code, layout };
        self.flags |= flags;
    }

    #[inline]
    pub(super) fn memory_operand(&self, index: usize) -> bool {
        self.header.layout.slots[index] == Slot::Memory
    }

    #[inline]
    pub(super) fn set_memory_operand(&mut self, index: usize, memory: bool) {
        self.header.layout.slots[index] = if memory { Slot::Memory } else { Slot::Register };
    }

    #[inline]
    pub(super) fn decoded_address(
        &mut self,
        base: Register,
        index: Register,
        scale: u8,
        bytes: u8,
        displacement: i64,
    ) {
        self.base = base;
        self.index = index;
        self.values[MEMORY_SLOT] = displacement as u64;
        self.flags |= (u32::from(scale) << SCALE) | (u32::from(bytes) << DISPLACEMENT_SIZE);
    }

    #[inline]
    pub(super) fn decoded_vector(
        &mut self,
        state: &State,
        code: Code,
        layout: OperandLayout,
        control: VectorControl,
    ) {
        let rounding = if control.modifiers & 4 != 0 {
            state.llrc + 1
        } else {
            0
        };
        self.decoded(
            code,
            layout,
            state.mask_flags()
                | (u32::from(control.modifiers & 3) << BROADCAST)
                | (u32::from(rounding) << ROUNDING),
        );
    }

    /// Constructs a fixed encoding form from its explicit operands.
    #[inline]
    pub fn new(code: Code, operands: &[Operand]) -> Result<Self, Error> {
        super::generated::construct(code, operands)
    }

    pub const fn code(&self) -> Code {
        self.header.code
    }

    /// Returns the target of a direct near branch or call, or the fallback address of `XBEGIN`.
    #[inline]
    pub const fn near_branch_target(&self) -> Option<u64> {
        match self.header.layout.slots[0] {
            Slot::Branch => Some(self.values[0]),
            _ => None,
        }
    }

    /// Returns the effective address of a RIP- or EIP-relative operand, before adding the segment base.
    /// For an indirect branch or call, the operand locates the target pointer.
    #[inline]
    pub const fn ip_relative_memory_address(&self) -> Option<u64> {
        match self.base {
            Register::RIP | Register::EIP => Some(self.values[MEMORY_SLOT]),
            _ => None,
        }
    }

    #[inline]
    pub fn operands(&self) -> impl ExactSizeIterator<Item = Operand> + '_ {
        (0..usize::from(self.header.layout.count))
            .map(|i| self.get_operand(i, self.header.layout.slots[i]))
    }

    #[inline]
    pub fn operand(&self, index: usize) -> Option<Operand> {
        (index < usize::from(self.header.layout.count))
            .then(|| self.get_operand(index, self.header.layout.slots[index]))
    }

    #[inline]
    pub fn set_operand(&mut self, index: usize, operand: Operand) -> Result<(), Error> {
        if index >= usize::from(self.header.layout.count) {
            return Err(Error::OperandIndex);
        }
        let slot = self.header.layout.slots[index];
        match (slot, operand) {
            (Slot::Register, Operand::Memory(_)) | (Slot::Memory, Operand::Register(_)) => {
                let memory = matches!(operand, Operand::Memory(_));
                let layout = self.header.code.forms()[usize::from(memory)];
                self.store_operand(index, layout.slots[index], operand)?;
                self.header.layout = layout;
                if memory {
                    self.registers[index] = Register::INVALID;
                } else {
                    self.base = Register::INVALID;
                    self.index = Register::INVALID;
                    self.values[MEMORY_SLOT] = 0;
                    self.flags &= !((3 << SCALE) | (15 << DISPLACEMENT_SIZE));
                }
                Ok(())
            }
            _ => self.store_operand(index, slot, operand),
        }
    }

    #[inline]
    fn get_operand(&self, index: usize, slot: Slot) -> Operand {
        match slot {
            Slot::Register => Operand::Register(self.registers[index]),
            Slot::Memory => Operand::Memory(self.memory()),
            Slot::Immediate => Operand::Immediate(self.values[0]),
            Slot::Immediate2 => Operand::Immediate(self.values[1]),
            Slot::Branch => Operand::Branch(self.values[0]),
            Slot::FarBranch => Operand::FarBranch {
                segment: (self.values[0] >> 32) as u16,
                offset: self.values[0] as u32,
            },
        }
    }

    #[inline]
    fn store_operand(&mut self, index: usize, slot: Slot, operand: Operand) -> Result<(), Error> {
        match (slot, operand) {
            (Slot::Register, Operand::Register(reg)) => self.registers[index] = reg,
            (Slot::Memory, Operand::Memory(memory)) => self.set_memory(memory)?,
            (Slot::Immediate, Operand::Immediate(value))
            | (Slot::Branch, Operand::Branch(value)) => self.values[0] = value,
            (Slot::Immediate2, Operand::Immediate(value)) => self.values[1] = value,
            (Slot::FarBranch, Operand::FarBranch { segment, offset }) => {
                self.values[0] = u64::from(offset) | (u64::from(segment) << 32);
            }
            _ => return Err(Error::OperandKind),
        }
        Ok(())
    }

    pub(super) const fn has_lock(&self) -> bool {
        self.flags & LOCK != 0
    }

    pub(super) const fn has_evex_modifiers(&self) -> bool {
        self.flags & 0x0003_fff8 != 0
    }

    pub(super) const fn has_any_modifiers(&self) -> bool {
        self.flags & 0x0003_ffff != 0
    }

    pub(super) fn set_lock(&mut self) {
        self.flags |= LOCK;
    }

    pub(super) const fn repeat_prefix(&self) -> u8 {
        ((self.flags >> REPEAT) & 3) as u8
    }

    pub(super) fn set_repeat_prefix(&mut self, prefix: u8) {
        self.flags = (self.flags & !(3 << REPEAT)) | (u32::from(prefix) << REPEAT);
    }

    pub fn modifiers(&self) -> Modifiers {
        let repeat = match self.repeat_prefix() {
            3 => Repeat::Rep,
            2 => Repeat::Repne,
            _ => Repeat::None,
        };
        let mask = ((self.flags >> MASK) & 15) as usize;
        let rounding = match (self.flags >> ROUNDING) & 7 {
            1 => Some(Rounding::Nearest),
            2 => Some(Rounding::Down),
            3 => Some(Rounding::Up),
            4 => Some(Rounding::Zero),
            _ => None,
        };
        Modifiers {
            lock: self.has_lock(),
            repeat,
            mask: mask.checked_sub(1).map(|index| MASKS[index]),
            zeroing: self.flags & (1 << ZEROING) != 0,
            broadcast: self.flags & (1 << BROADCAST) != 0,
            suppress_exceptions: self.flags & (1 << SAE) != 0,
            rounding,
            no_flags: self.flags & (1 << NO_FLAGS) != 0,
            default_flags: ((self.flags >> DEFAULT_FLAGS) & 15) as u8,
        }
    }

    pub fn set_modifiers(&mut self, modifiers: Modifiers) -> Result<(), Error> {
        let mask = match modifiers.mask {
            Some(register) => MASKS
                .iter()
                .position(|&candidate| candidate == register)
                .map(|index| index as u32 + 1)
                .ok_or(Error::Mask)?,
            None => 0,
        };
        if modifiers.default_flags > 15 {
            return Err(Error::DefaultFlags);
        }
        let repeat = match modifiers.repeat {
            Repeat::None => 0,
            Repeat::Rep => 3,
            Repeat::Repne => 2,
        };
        let rounding = modifiers.rounding.map_or(0, |rounding| rounding as u32 + 1);
        self.flags = (self.flags & MEMORY_FLAGS)
            | u32::from(modifiers.lock)
            | (repeat << REPEAT)
            | (mask << MASK)
            | (u32::from(modifiers.zeroing) << ZEROING)
            | (u32::from(modifiers.broadcast) << BROADCAST)
            | (u32::from(modifiers.suppress_exceptions) << SAE)
            | (rounding << ROUNDING)
            | (u32::from(modifiers.no_flags) << NO_FLAGS)
            | (u32::from(modifiers.default_flags) << DEFAULT_FLAGS);
        Ok(())
    }

    pub const fn address_size(&self) -> Option<Bitness> {
        match (self.flags >> ADDRESS_SIZE) & 3 {
            1 => Some(Bitness::Bits16),
            2 => Some(Bitness::Bits32),
            3 => Some(Bitness::Bits64),
            _ => None,
        }
    }

    pub fn set_address_size(&mut self, size: Option<Bitness>) {
        self.set_address_size_bits(size.map_or(0, |size| size as u8 + 1));
    }

    pub(super) fn set_address_size_bits(&mut self, value: u8) {
        self.flags = (self.flags & !(3 << ADDRESS_SIZE)) | (u32::from(value) << ADDRESS_SIZE);
    }

    pub const fn segment(&self) -> Register {
        SEGMENTS[self.segment_index() as usize]
    }

    pub(super) const fn segment_index(&self) -> u8 {
        ((self.flags >> SEGMENT) & 7) as u8
    }

    pub(super) fn set_segment_index(&mut self, index: u8) {
        self.flags = (self.flags & !(7 << SEGMENT)) | (u32::from(index) << SEGMENT);
    }

    pub fn set_segment(&mut self, segment: Register) -> Result<(), Error> {
        let value = SEGMENTS
            .iter()
            .position(|&register| register == segment)
            .ok_or(Error::Segment)?;
        self.set_segment_index(value as u8);
        Ok(())
    }

    pub(super) fn memory(&self) -> Memory {
        Memory {
            base: self.base,
            index: self.index,
            scale: 1 << ((self.flags >> SCALE) & 3),
            displacement: self.values[MEMORY_SLOT] as i64,
            segment: self.segment(),
            address_size: self.address_size(),
            displacement_size: ((self.flags >> DISPLACEMENT_SIZE) & 15) as u8,
        }
    }

    pub(super) fn set_memory(&mut self, memory: Memory) -> Result<(), Error> {
        if !matches!(memory.scale, 1 | 2 | 4 | 8) {
            return Err(Error::Scale);
        }
        if !matches!(memory.displacement_size, 0 | 1 | 2 | 4 | 8) {
            return Err(Error::DisplacementSize);
        }
        self.set_segment(memory.segment)?;
        self.set_address_size(memory.address_size);
        self.flags = (self.flags & !((3 << SCALE) | (15 << DISPLACEMENT_SIZE)))
            | (memory.scale.ilog2() << SCALE)
            | (u32::from(memory.displacement_size) << DISPLACEMENT_SIZE);
        self.base = memory.base;
        self.index = memory.index;
        self.values[MEMORY_SLOT] = memory.displacement as u64;
        Ok(())
    }
}
