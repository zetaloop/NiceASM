use super::generated::{OPERAND_SLOTS, vex::BANKS};
use super::{Bitness, DecodeError, Instruction, Operand, Register};

#[derive(Clone, Copy)]
pub(crate) enum Field {
    R,
    N,
    B,
    Rm,
    S,
    Memory,
    Imm,
    Fixed,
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

    pub(crate) fn distinct(&self, instruction: &Instruction, bits: Bitness) -> bool {
        if self.flags & Self::DISTINCT == 0 {
            return true;
        }
        let mut used = [Register::INVALID; OPERAND_SLOTS];
        for (i, operand) in instruction.operands().enumerate() {
            let reg = match operand {
                Operand::Register(reg) => reg,
                Operand::Memory(m) => m.index,
                _ => continue,
            }
            .enclosing(bits);
            if used[..i].contains(&reg) {
                return false;
            }
            used[i] = reg;
        }
        true
    }
}

pub(crate) fn low(n: u8) -> Result<u8, DecodeError> {
    if n < 8 {
        Ok(n)
    } else {
        Err(DecodeError::InvalidInstruction)
    }
}
