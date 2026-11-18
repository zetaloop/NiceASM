use std::fmt;

use super::generated::decode::State;
use super::generated::{OPERAND_SLOTS, REGISTER_SLOTS, VALUE_SLOTS};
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
const REGISTER_KIND: u8 = OperandKind::Register as u8;
const MEMORY_KIND: u8 = OperandKind::Memory as u8;
const IMMEDIATE_KIND: u8 = OperandKind::Immediate as u8;
const BRANCH_KIND: u8 = OperandKind::Branch as u8;
const FAR_BRANCH_KIND: u8 = OperandKind::FarBranch as u8;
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Instruction {
    pub(super) values: [u64; VALUE_SLOTS],
    pub(super) registers: [Register; REGISTER_SLOTS],
    base: Register,
    index: Register,
    flags: u32,
    code: Code,
    kinds: [u8; OPERAND_SLOTS],
    count: u8,
}

pub(super) struct Layout {
    kinds: [u8; OPERAND_SLOTS],
    count: u8,
    memory: Option<usize>,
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

impl Layout {
    pub(super) const fn new(operands: &[OperandKind]) -> Self {
        let mut kinds = [0; OPERAND_SLOTS];
        let mut memory = None;
        let mut slot = 0;
        let mut i = 0;
        while i < operands.len() {
            let kind = operands[i];
            kinds[i] = kind as u8;
            if !matches!(kind, OperandKind::Register) {
                if matches!(kind, OperandKind::Memory) {
                    assert!(memory.is_none(), "multiple explicit memory operands");
                    memory = Some(slot);
                }
                kinds[i] |= (slot as u8) << 3;
                slot += 1;
            }
            i += 1;
        }
        Self {
            kinds,
            count: i as u8,
            memory,
        }
    }
}

impl State {
    #[inline]
    fn prefix_flags(&self, rep: u8) -> u32 {
        let segment = match self.hint {
            3 => 1,
            4 | 5 => 2,
            _ => self.seg_ovd,
        };
        let repeat = match rep {
            3 => Repeat::Rep,
            2 => Repeat::Repne,
            _ => Repeat::None,
        };
        u32::from(self.lock)
            | ((repeat as u32) << REPEAT)
            | (u32::from(self.easz) << ADDRESS_SIZE)
            | (u32::from(segment) << SEGMENT)
    }

    pub(super) fn finish(
        &self,
        instruction: &mut Instruction,
        code: Code,
        layout: &Layout,
        ip: u64,
    ) {
        let mut flags = self.prefix_flags(self.rep)
            | (u32::from(self.mask + u8::from(self.mask != 0)) << MASK)
            | (u32::from(self.zeroing) << ZEROING)
            | (u32::from(self.bcast != 0 && self.bcrc != 0 && self.r#mod != 3) << BROADCAST)
            | (u32::from(self.sae != 0) << SAE)
            | (u32::from(self.roundc) << ROUNDING)
            | (u32::from(self.nf != 0 && self.evvspace == 1) << NO_FLAGS)
            | (u32::from(self.dfv) << DEFAULT_FLAGS);
        if let Some(slot) = layout.memory {
            let (base, displacement) = self.memory(ip);
            instruction.values[slot] = displacement as u64;
            instruction.base = base;
            instruction.index = self.index;
            flags |= (self.scale.ilog2() << SCALE)
                | (u32::from(self.disp_width / 8) << DISPLACEMENT_SIZE);
        }
        instruction.flags = flags;
        instruction.code = code;
        instruction.kinds = layout.kinds;
        instruction.count = layout.count;
    }
}

impl Instruction {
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
        self.values[0] = displacement as u64;
        self.flags = (u32::from(scale) << SCALE) | (u32::from(bytes) << DISPLACEMENT_SIZE);
    }

    #[inline]
    pub(super) fn decoded_integer(&mut self, state: &State, code: Code, memory: bool, rep: u8) {
        self.count = 2;
        self.code = code;
        self.kinds[0] = if memory { MEMORY_KIND } else { REGISTER_KIND };
        self.kinds[1] = REGISTER_KIND;
        self.flags |= state.prefix_flags(rep);
    }

    #[inline]
    pub(super) fn decoded_vector(
        &mut self,
        state: &State,
        code: Code,
        memory: bool,
        control: VectorControl,
    ) {
        self.count = 3;
        self.code = code;
        self.kinds[0] = REGISTER_KIND;
        self.kinds[1] = REGISTER_KIND;
        self.kinds[2] = if memory { MEMORY_KIND } else { REGISTER_KIND };
        let rounding = if control.modifiers & 4 != 0 {
            state.llrc + 1
        } else {
            0
        };
        self.flags |= state.prefix_flags(0)
            | (u32::from(state.mask + u8::from(state.mask != 0)) << MASK)
            | (u32::from(state.zeroing) << ZEROING)
            | (u32::from(control.modifiers & 3) << BROADCAST)
            | (u32::from(rounding) << ROUNDING);
    }

    #[inline(always)]
    pub fn new(code: Code, operands: &[Operand]) -> Result<Self, Error> {
        if operands.len() > OPERAND_SLOTS {
            return Err(Error::OperandCount);
        }
        let mut instruction = Self {
            code,
            flags: u32::from(code.data().repeat) << REPEAT,
            count: operands.len() as u8,
            ..Self::default()
        };
        let mut value_slot = 0;
        let mut has_memory = false;
        for (index, &operand) in operands.iter().enumerate() {
            let kind = operand.kind() as u8;
            if kind == REGISTER_KIND {
                if index >= REGISTER_SLOTS {
                    return Err(Error::OperandCount);
                }
                instruction.kinds[index] = kind;
            } else {
                if value_slot == VALUE_SLOTS {
                    return Err(Error::OperandCount);
                }
                if kind == MEMORY_KIND {
                    if has_memory {
                        return Err(Error::OperandKind);
                    }
                    has_memory = true;
                }
                instruction.kinds[index] = kind | ((value_slot as u8) << 3);
                value_slot += 1;
            }
            instruction.store_operand(index, operand)?;
        }
        Ok(instruction)
    }

    pub const fn code(&self) -> Code {
        self.code
    }

    #[inline]
    pub fn operands(&self) -> impl ExactSizeIterator<Item = Operand> + '_ {
        (0..self.count as usize).map(|index| self.get_operand(index))
    }

    #[inline]
    pub fn operand(&self, index: usize) -> Option<Operand> {
        (index < self.count as usize).then(|| self.get_operand(index))
    }

    #[inline]
    pub fn set_operand(&mut self, index: usize, operand: Operand) -> Result<(), Error> {
        if index >= self.count as usize {
            return Err(Error::OperandIndex);
        }
        if self.kinds[index] & 7 != operand.kind() as u8 {
            return Err(Error::OperandKind);
        }
        self.store_operand(index, operand)
    }

    #[inline]
    fn get_operand(&self, index: usize) -> Operand {
        let kind = self.kinds[index];
        let slot = (kind >> 3) as usize;
        match kind & 7 {
            REGISTER_KIND => Operand::Register(self.registers[index]),
            MEMORY_KIND => Operand::Memory(self.memory(slot)),
            IMMEDIATE_KIND => Operand::Immediate(self.values[slot]),
            BRANCH_KIND => Operand::Branch(self.values[slot]),
            FAR_BRANCH_KIND => Operand::FarBranch {
                segment: (self.values[slot] >> 32) as u16,
                offset: self.values[slot] as u32,
            },
            _ => unreachable!("invalid operand kind"),
        }
    }

    #[inline]
    fn store_operand(&mut self, index: usize, operand: Operand) -> Result<(), Error> {
        let slot = (self.kinds[index] >> 3) as usize;
        match operand {
            Operand::Register(register) => self.registers[index] = register,
            Operand::Memory(memory) => {
                self.set_memory(slot, memory)?;
            }
            Operand::Immediate(value) | Operand::Branch(value) => self.values[slot] = value,
            Operand::FarBranch { segment, offset } => {
                self.values[slot] = u64::from(offset) | (u64::from(segment) << 32);
            }
        }
        Ok(())
    }

    pub fn modifiers(&self) -> Modifiers {
        let repeat = match (self.flags >> REPEAT) & 3 {
            1 => Repeat::Rep,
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
            lock: self.flags & LOCK != 0,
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
        let rounding = modifiers.rounding.map_or(0, |rounding| rounding as u32 + 1);
        self.flags = (self.flags & MEMORY_FLAGS)
            | u32::from(modifiers.lock)
            | ((modifiers.repeat as u32) << REPEAT)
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
        let value = size.map_or(0, |size| size as u32 + 1);
        self.flags = (self.flags & !(3 << ADDRESS_SIZE)) | (value << ADDRESS_SIZE);
    }

    pub const fn segment(&self) -> Register {
        SEGMENTS[((self.flags >> SEGMENT) & 7) as usize]
    }

    pub fn set_segment(&mut self, segment: Register) -> Result<(), Error> {
        let value = SEGMENTS
            .iter()
            .position(|&register| register == segment)
            .ok_or(Error::Segment)? as u32;
        self.flags = (self.flags & !(7 << SEGMENT)) | (value << SEGMENT);
        Ok(())
    }

    fn memory(&self, slot: usize) -> Memory {
        Memory {
            base: self.base,
            index: self.index,
            scale: 1 << ((self.flags >> SCALE) & 3),
            displacement: self.values[slot] as i64,
            segment: self.segment(),
            address_size: self.address_size(),
            displacement_size: ((self.flags >> DISPLACEMENT_SIZE) & 15) as u8,
        }
    }

    fn set_memory(&mut self, slot: usize, memory: Memory) -> Result<(), Error> {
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
        self.values[slot] = memory.displacement as u64;
        Ok(())
    }
}
