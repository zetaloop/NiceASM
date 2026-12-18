use super::{Code, Error, Instruction, Register};
use core::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Offset {
    Immediate(i32),
    Register(Register),
}

impl From<Register> for Offset {
    fn from(value: Register) -> Self {
        Self::Register(value)
    }
}

impl From<i32> for Offset {
    fn from(value: i32) -> Self {
        Self::Immediate(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Memory {
    pub base: Register,
    pub offset: Offset,
}

impl Memory {
    pub fn new(base: Register, offset: impl Into<Offset>) -> Self {
        Self {
            base,
            offset: offset.into(),
        }
    }
}

impl fmt::Display for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}", self.base)?;
        match self.offset {
            Offset::Immediate(0) => {}
            Offset::Immediate(n) => write!(f, ", #{n}")?,
            Offset::Register(r) => write!(f, ", {r}")?,
        }
        f.write_str("]")
    }
}

impl Instruction {
    /// Base register updated by the transfer, including implicit stack updates.
    pub fn writeback(&self) -> Option<Register> {
        match self.code {
            Code::PUSH_T1 | Code::POP_T1 => Some(Register::SP),
            Code::LDM_T1 | Code::STM_T1 => {
                let n = (self.fields >> 8 & 7) as usize;
                (self.code == Code::STM_T1 || self.fields & (1 << n) == 0)
                    .then_some(Register::ALL[n])
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum AddressForm {
    Stack,
    Indexed,
    Scaled(u8),
}

impl AddressForm {
    pub fn read(self, word: u32) -> Memory {
        let base = Register::ALL[(word >> 3 & 7) as usize];
        match self {
            Self::Stack => Memory::new(Register::SP, (word as i32 & 255) * 4),
            Self::Indexed => Memory::new(base, Register::ALL[(word >> 6 & 7) as usize]),
            Self::Scaled(shift) => Memory::new(base, (word as i32 >> 6 & 31) << shift),
        }
    }

    pub fn encode(self, mem: Memory) -> Result<u32, Error> {
        let base = mem.base as u32;
        match (self, mem.offset) {
            (Self::Stack, Offset::Immediate(n))
                if mem.base == Register::SP && n as u32 & !0x3fc == 0 =>
            {
                Ok(n as u32 >> 2)
            }
            (Self::Indexed, Offset::Register(r)) if base < 8 && (r as u32) < 8 => {
                Ok((r as u32) << 6 | base << 3)
            }
            (Self::Scaled(shift), Offset::Immediate(n))
                if base < 8 && n as u32 & !(31 << shift) == 0 =>
            {
                Ok((n as u32 >> shift) << 6 | base << 3)
            }
            _ => Err(Error::Operand),
        }
    }
}
