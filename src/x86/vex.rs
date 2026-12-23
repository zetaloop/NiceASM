use super::generated::vex::BANKS;
use super::{DecodeError, Instruction, Register};

pub(crate) struct Fields {
    pub r: u8,
    pub n: u8,
    pub b: u8,
    pub suffix: u32,
    pub memory: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct Head(pub u16);

pub(crate) struct Form {
    pub banks: u16,
    pub index: u8,
    pub shape: u8,
    pub tail: u8,
    pub prefix: u8,
    pub group: u8,
    pub flags: u8,
}

impl Form {
    pub(crate) const MODRM: u8 = 1;
    pub(crate) const SIB: u8 = 2;
    pub(crate) const DISTINCT: u8 = 4;
    pub(crate) const IMMEDIATE: u8 = 8;

    #[inline(always)]
    pub(crate) const fn bank(&self, slot: usize) -> Register {
        BANKS[((self.banks >> (slot << 2)) & 7) as usize]
    }

    #[inline(always)]
    pub(crate) const fn index_bank(&self) -> Register {
        BANKS[(self.index & 7) as usize]
    }

    pub(crate) const fn distinct(&self, instruction: &Instruction) -> bool {
        if self.flags & Self::DISTINCT == 0 {
            return true;
        }
        let [a, b, c, ..] = instruction.registers;
        let b = if instruction.memory_operand(1) {
            instruction.index
        } else {
            b
        };
        let (a, b, c) = (a.vector_root().0, b.vector_root().0, c.vector_root().0);
        a != b && a != c && b != c
    }
}

pub(crate) fn low(n: u8) -> Result<u8, DecodeError> {
    if n < 8 {
        Ok(n)
    } else {
        Err(DecodeError::InvalidInstruction)
    }
}
