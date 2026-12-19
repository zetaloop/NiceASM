use super::super::{BankedRegister as Bank, Psr, Register, SysReg, VReg};

/// Processor mode, encoded as CPSR.M.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Mode {
    User = 0x10,
    Fiq = 0x11,
    Irq = 0x12,
    Supervisor = 0x13,
    Monitor = 0x16,
    Abort = 0x17,
    Hyp = 0x1a,
    Undefined = 0x1b,
    System = 0x1f,
}

/// An active register can alias a named bank until the processor mode is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Storage {
    Register(Register),
    Banked(Bank),
    /// The Q register containing the S, D or Q operand.
    Vector(VReg),
    Cpsr,
    Spsr,
    System(SysReg),
}

impl Register {
    pub fn storage(self, mode: impl Into<Option<Mode>>) -> Storage {
        use Mode::*;
        let Some(mode) = mode.into() else {
            return Storage::Register(self);
        };
        Storage::Banked(match self {
            Self::R8 | Self::R9 | Self::R10 | Self::R11 | Self::R12 => {
                let base = if mode == Fiq {
                    Bank::R8_FIQ
                } else {
                    Bank::R8_USR
                };
                Bank(base.bits() + self as u8 - Self::R8 as u8)
            }
            Self::SP => match mode {
                User | System => Bank::SP_USR,
                Fiq => Bank::SP_FIQ,
                Irq => Bank::SP_IRQ,
                Supervisor => Bank::SP_SVC,
                Monitor => Bank::SP_MON,
                Abort => Bank::SP_ABT,
                Hyp => Bank::SP_HYP,
                Undefined => Bank::SP_UND,
            },
            Self::LR => match mode {
                User | System | Hyp => Bank::LR_USR,
                Fiq => Bank::LR_FIQ,
                Irq => Bank::LR_IRQ,
                Supervisor => Bank::LR_SVC,
                Monitor => Bank::LR_MON,
                Abort => Bank::LR_ABT,
                Undefined => Bank::LR_UND,
            },
            _ => return Storage::Register(self),
        })
    }
}

impl Psr {
    /// User and System modes have no saved program status register.
    pub fn storage(self, mode: impl Into<Option<Mode>>) -> Option<Storage> {
        use Mode::*;
        if !self.saved {
            return Some(Storage::Cpsr);
        }
        let Some(mode) = mode.into() else {
            return Some(Storage::Spsr);
        };
        Some(Storage::Banked(match mode {
            User | System => return None,
            Fiq => Bank::SPSR_FIQ,
            Irq => Bank::SPSR_IRQ,
            Supervisor => Bank::SPSR_SVC,
            Monitor => Bank::SPSR_MON,
            Abort => Bank::SPSR_ABT,
            Hyp => Bank::SPSR_HYP,
            Undefined => Bank::SPSR_UND,
        }))
    }
}

impl VReg {
    const fn position(self) -> u16 {
        self.number() as u16 * self.bits() as u16
    }

    pub const fn storage(self) -> Storage {
        Storage::Vector(VReg(Self::Q0.0 + (self.position() / 128) as u8))
    }

    /// First bit of this register in its containing Q register.
    pub const fn bit_offset(self) -> u32 {
        self.position() as u32 % 128
    }
}

pub(in crate::aarch32) enum Return {
    Saved,
    Memory,
    Eret,
}

impl Return {
    pub(super) fn permitted(self, mode: Option<Mode>) -> Option<bool> {
        Some(match mode? {
            Mode::User => false,
            Mode::System => matches!(self, Self::Memory),
            Mode::Hyp => matches!(self, Self::Eret),
            _ => true,
        })
    }
}
