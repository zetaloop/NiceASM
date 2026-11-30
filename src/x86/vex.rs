use super::decoder::State;
use super::generated::{
    OPERAND_SLOTS,
    vex::{BANKS, DECISIONS, EDGES, FORMS, LEAF_CODES, LEAF_FORMS},
};
use super::{Bitness, Code, DecodeError, Instruction, Operand, Register};

#[derive(Clone, Copy)]
pub(crate) enum Field {
    R,
    N,
    B,
    Rm,
    S,
    Memory,
    Imm,
    Imm4,
    Fixed,
}

pub(crate) enum Axis {
    Mode,
    Memory,
    Reg,
    Rm,
    Reserved,
    R,
    Addr16,
}

pub(crate) struct Decision {
    pub axis: Axis,
    pub start: u16,
}

#[derive(Clone, Copy)]
pub(crate) struct Head(pub u16);

impl Head {
    #[inline]
    pub(crate) fn identify(self, state: &State) -> Result<(Code, &'static Form), DecodeError> {
        let mut id = usize::from(self.0 & 0x7fff);
        while id > LEAF_CODES.len() {
            let test = &DECISIONS[id - LEAF_CODES.len() - 1];
            let n = match test.axis {
                Axis::Mode => state.mode,
                Axis::Memory => u8::from(state.r#mod != 3),
                Axis::Reg => state.reg,
                Axis::Rm => state.rm,
                Axis::Reserved => u8::from(state.vvvv == 0),
                Axis::R => state.reg_ext >> 3,
                Axis::Addr16 => u8::from(state.easz == 1),
            };
            id = usize::from(EDGES[usize::from(test.start) + usize::from(n)]);
        }
        let leaf = id.checked_sub(1).ok_or(DecodeError::InvalidInstruction)?;
        Ok((LEAF_CODES[leaf], &FORMS[usize::from(LEAF_FORMS[leaf])]))
    }
}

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
