use super::generated::{
    OPERAND_SLOTS,
    decode::State,
    vex::{DECISIONS, EDGES, FORMS, PAGES},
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
pub(crate) struct Head {
    pub page: u16,
    pub modrm: bool,
}

impl Head {
    #[inline]
    pub(crate) fn identify(self, state: &State) -> Result<&'static Form, DecodeError> {
        let key = (state.pp << 2) | (state.vl << 1) | state.rexw;
        let mut id = usize::from(PAGES[usize::from(self.page)][usize::from(key)]);
        while id > FORMS.len() {
            let test = &DECISIONS[id - FORMS.len() - 1];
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
        id.checked_sub(1)
            .map(|i| &FORMS[i])
            .ok_or(DecodeError::InvalidInstruction)
    }
}

pub(crate) struct Form {
    pub code: Code,
    pub banks: [Register; 4],
    pub shape: u8,
    pub tail: u8,
    pub prefix: u8,
    pub group: u8,
    pub flags: u8,
    pub index: Register,
}

impl Form {
    pub(crate) const MODRM: u8 = 1;
    pub(crate) const SIB: u8 = 2;
    pub(crate) const DISTINCT: u8 = 4;
    pub(crate) const IMMEDIATE: u8 = 8;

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

pub(crate) struct Number {
    pub reg: u8,
    pub vvvv: u8,
    pub rm: u8,
    pub suffix: u8,
    pub long: bool,
}

impl Number {
    pub(crate) fn low(n: u8) -> Result<u8, DecodeError> {
        if n < 8 {
            Ok(n)
        } else {
            Err(DecodeError::InvalidInstruction)
        }
    }
}
