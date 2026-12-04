use super::decoder::State;
use super::generated::evex::{BANKS, DECISIONS, EDGES, FORMS, LEAF_CODES, LEAF_FORMS};
use super::instruction::{BROADCAST, DEFAULT_FLAGS, MASK, NO_FLAGS, ROUNDING, SAE, ZEROING};
use super::{Bitness, Code, DecodeError, Instruction, Register};

#[derive(Clone, Copy)]
pub(crate) enum Field {
    R,
    RCheck,
    AddrR,
    N,
    NNoRsp,
    VecB,
    VecBCheck,
    VecRm,
    GprB,
    GprBNoRsp,
    GprRm,
    MaskB,
    MaskRm,
    Memory,
    Fixed,
    Imm,
    ImmOne,
}

pub(crate) enum Axis {
    Mode,
    Reg,
    Memory,
    Vl,
    B,
    Nf,
    Scc,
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
        let mut id = usize::from(self.0);
        while id > LEAF_CODES.len() {
            let test = &DECISIONS[id - LEAF_CODES.len() - 1];
            let n = match test.axis {
                Axis::Mode => state.mode,
                Axis::Reg => state.reg,
                Axis::Memory => u8::from(state.r#mod != 3),
                Axis::Vl => state.vl,
                Axis::B => (state.p2 >> 4) & 1,
                Axis::Nf => (state.p2 >> 2) & 1,
                Axis::Scc => state.p2 & 15,
            };
            id = usize::from(EDGES[usize::from(test.start) + usize::from(n)]);
        }
        let leaf = id.checked_sub(1).ok_or(DecodeError::InvalidInstruction)?;
        Ok((LEAF_CODES[leaf], &FORMS[usize::from(LEAF_FORMS[leaf])]))
    }
}

pub(crate) struct Form {
    pub flags: u16,
    pub banks: u16,
    pub index: u8,
    pub scales: u8,
    pub shape: u8,
    pub prefix: u8,
    pub group: u8,
    pub ctrl: u8,
}

impl Form {
    pub(crate) const VVVV_ZERO: u16 = 1 << 3;
    pub(crate) const VVVV_VSIB: u16 = 1 << 4;
    pub(crate) const UBIT_ONE: u16 = 1 << 5;
    pub(crate) const SIB: u16 = 1 << 6;
    pub(crate) const NO_ADDR16: u16 = 1 << 7;
    pub(crate) const R_EXT_ZERO: u16 = 1 << 8;
    pub(crate) const R4_APX: u16 = 1 << 9;
    pub(crate) const GATHER: u16 = 1 << 10;
    pub(crate) const DISTINCT: u16 = 1 << 11;
    pub(crate) const APX: u16 = 1 << 12;
    pub(crate) const V4_APX: u16 = 1 << 13;

    #[inline(always)]
    pub(crate) fn bank(&self, slot: usize) -> Register {
        BANKS[usize::from((self.banks >> (slot << 2)) & 15)]
    }

    #[inline(always)]
    pub(crate) fn index_bank(&self) -> Register {
        BANKS[usize::from(self.index & 15)]
    }

    #[inline(always)]
    pub(crate) const fn scale(&self, b: u8) -> u8 {
        let s = (self.scales >> (b << 2)) & 15;
        if s == 0 { 0 } else { 1 << (s - 1) }
    }

    #[inline]
    pub(crate) const fn requires_apx(&self, r4: bool, v4: bool) -> bool {
        self.ctrl & 3 != 0
            || self.flags & Self::APX != 0
            || self.flags & Self::R4_APX != 0 && r4
            || self.flags & Self::V4_APX != 0 && v4
    }

    #[inline]
    pub(crate) fn check(&self, state: &State, apx: bool, memory: bool) -> Result<u32, DecodeError> {
        let flags = self.flags;
        if (flags & Self::VVVV_ZERO != 0 && state.vvvv != 0)
            || (flags & Self::VVVV_VSIB != 0 && state.vvvv & 15 != 0)
            || ((memory || flags & Self::UBIT_ONE != 0) && state.ubit == 0)
            || (flags & Self::R_EXT_ZERO != 0 && state.reg_ext != 0)
            || (!apx && self.requires_apx(state.reg_ext >= 16, state.vvvv >= 16))
            || (memory
                && ((flags & Self::SIB != 0 && state.rm != 4)
                    || (flags & Self::NO_ADDR16 != 0 && state.easz == 1)))
        {
            return Err(DecodeError::InvalidInstruction);
        }
        let z = state.p2 >> 7;
        let b = (state.p2 >> 4) & 1;
        let mask = state.p2 & 7;
        let ctrl = self.ctrl;
        let b1 = (ctrl >> 4) & 3;
        let reg_ok = (ctrl >> 6) & 1 != 0;
        match ctrl & 3 {
            0 => {
                let vl = (ctrl >> 2) & 3;
                match flags & 7 {
                    0 if mask != 0 || z != 0 => return Err(DecodeError::InvalidInstruction),
                    1 if z != 0 => return Err(DecodeError::InvalidInstruction),
                    2 if memory && z != 0 => return Err(DecodeError::InvalidInstruction),
                    4 if mask == 0 || z != 0 => return Err(DecodeError::InvalidInstruction),
                    _ => {}
                }
                let mods = (u32::from(mask) << MASK) | (u32::from(z) << ZEROING);
                if memory {
                    if self.scale(b) == 0 || (vl != 3 && state.vl != vl) {
                        return Err(DecodeError::InvalidInstruction);
                    }
                    Ok(mods | (u32::from(b) << BROADCAST))
                } else if b == 0 {
                    if !reg_ok || (vl != 3 && state.vl != vl) {
                        return Err(DecodeError::InvalidInstruction);
                    }
                    Ok(mods)
                } else {
                    match b1 {
                        1 => Ok(mods),
                        2 => Ok(mods | (1 << SAE)),
                        3 => Ok(mods | (1 << SAE) | (u32::from(state.vl + 1) << ROUNDING)),
                        _ => Err(DecodeError::InvalidInstruction),
                    }
                }
            }
            1 => {
                let nd = ctrl >> 7;
                let nf = mask >> 2;
                if z != 0
                    || state.vl != 0
                    || b != nd
                    || mask & 3 != 0
                    || (memory && self.scale(b) == 0)
                    || (!memory && !reg_ok)
                {
                    return Err(DecodeError::InvalidInstruction);
                }
                match b1 {
                    0 if nf == 0 => Ok(0),
                    1 if nf == 1 => Ok(0),
                    2 if nf == 1 => Ok(1 << NO_FLAGS),
                    3 => Ok(u32::from(nf) << NO_FLAGS),
                    _ => Err(DecodeError::InvalidInstruction),
                }
            }
            _ => {
                let nd = ctrl >> 7;
                if z != 0
                    || state.vl != 0
                    || b != nd
                    || (state.p2 & 15) != (self.group & 15)
                    || (memory && self.scale(b) == 0)
                    || (!memory && !reg_ok)
                {
                    return Err(DecodeError::InvalidInstruction);
                }
                Ok(u32::from(!state.vvvv & 15) << DEFAULT_FLAGS)
            }
        }
    }

    #[inline]
    pub(crate) fn distinct(&self, instruction: &Instruction, bits: Bitness) -> bool {
        if self.flags & Self::GATHER != 0 {
            let r0 = instruction.registers[0];
            if r0 != Register::INVALID && r0.enclosing(bits) == instruction.index.enclosing(bits) {
                return false;
            }
        }
        if self.flags & Self::DISTINCT != 0 {
            let regs = &instruction.registers;
            if regs[0] == regs[1] || (regs[2] != Register::INVALID && regs[0] == regs[2]) {
                return false;
            }
        }
        true
    }
}

#[inline]
pub(crate) fn no_rsp(n: u8) -> Result<u8, DecodeError> {
    if n != 4 {
        Ok(n)
    } else {
        Err(DecodeError::InvalidInstruction)
    }
}
