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
    pub(crate) fn bank(&self, slot: usize) -> Register {
        BANKS[usize::from((self.banks >> (slot << 2)) & 7)]
    }

    #[inline(always)]
    pub(crate) fn index_bank(&self) -> Register {
        BANKS[usize::from(self.index & 7)]
    }

    pub(crate) fn distinct(&self, instruction: &Instruction) -> bool {
        if self.flags & Self::DISTINCT == 0 {
            return true;
        }
        let [a, b, c, ..] = instruction.registers;
        let b = if instruction.memory_operand(1) {
            instruction.index
        } else {
            b
        };
        let [a, b, c] = [a, b, c].map(Register::vector_root);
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
