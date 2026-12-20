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

impl Mode {
    pub(super) const ALL: [Self; 9] = [
        Self::User,
        Self::Fiq,
        Self::Irq,
        Self::Supervisor,
        Self::Abort,
        Self::Undefined,
        Self::System,
        Self::Hyp,
        Self::Monitor,
    ];

    pub(super) fn from_bits(value: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|m| *m as u32 == value & 31)
    }
}

/// Execution state before the instruction. An omitted field is unknown.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Environment {
    pub mode: Option<Mode>,
    pub secure: Option<bool>,
    pub el1_aarch32: Option<bool>,
    /// Effective EL2 enablement for the current security state.
    pub el2_enabled: Option<bool>,
    pub el2_aarch32: Option<bool>,
    /// Whether EL3 is using AArch32 (`false` means AArch64).
    pub el3_aarch32: Option<bool>,
}

impl Environment {
    pub(super) fn effective(mut self) -> Self {
        use Mode::*;
        match self.mode {
            Some(Hyp) => {
                self.secure = Some(false);
                self.el2_enabled = Some(true);
                self.el2_aarch32 = Some(true);
            }
            Some(Monitor) => {
                self.secure = Some(true);
                self.el3_aarch32 = Some(true);
            }
            None if self.el1_aarch32 == Some(false) => self.mode = Some(User),
            _ => {}
        }
        if self.el3_aarch32 == Some(true) {
            self.el2_aarch32 = Some(true);
        }
        if self.el2_aarch32 == Some(true) || self.mode.is_some_and(|m| m != User) {
            self.el1_aarch32 = Some(true);
        }
        if self.el1_aarch32 == Some(false) {
            self.el2_aarch32 = Some(false);
        }
        if self.secure == Some(true) && self.mode != Some(Monitor) {
            if self.el2_aarch32 == Some(true) {
                self.el2_enabled = Some(false);
            } else if self.el2_enabled == Some(true) {
                self.el2_aarch32 = Some(false);
            }
        }
        if self.el2_aarch32 == Some(false) {
            self.el3_aarch32 = Some(false);
        }
        self
    }

    pub(super) fn modes(self) -> impl Iterator<Item = Mode> {
        Mode::ALL.into_iter().filter(move |&m| {
            self.mode.is_none_or(|expected| expected == m)
                && match m {
                    Mode::Hyp => {
                        self.secure != Some(true)
                            && self.el2_enabled != Some(false)
                            && self.el2_aarch32 != Some(false)
                    }
                    Mode::Monitor => self.secure != Some(false) && self.el3_aarch32 != Some(false),
                    _ => true,
                }
        })
    }

    pub(super) fn levels(self) -> u8 {
        self.modes().fold(0, |levels, mode| {
            levels
                | match mode {
                    Mode::User => 1,
                    Mode::Hyp => 4,
                    Mode::Monitor => 8,
                    _ if self.secure == Some(true) && self.el3_aarch32 == Some(true) => 8,
                    _ if self.secure == Some(false) || self.el3_aarch32 == Some(false) => 2,
                    _ => 2 | 8,
                }
        })
    }
}

impl From<Mode> for Environment {
    fn from(mode: Mode) -> Self {
        Self {
            mode: Some(mode),
            ..Self::default()
        }
    }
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
    /// A system access whose backing resource depends on the implementation or execution state.
    Selector(SysReg),
    /// The part of an exception register with no AArch32 mapping.
    Exception(super::ExceptionRegister),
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
    pub(super) const fn position(self) -> u16 {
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

pub(in crate::aarch32) enum Transfer {
    Saved { optional: bool },
    Memory,
    Eret,
    Hypervisor,
    Monitor,
}

impl Transfer {
    pub(super) fn permitted(self, env: Environment) -> Option<bool> {
        Some(match self {
            Self::Hypervisor => env.el2_enabled != Some(false) && env.levels() & 6 != 0,
            Self::Monitor => env.mode != Some(Mode::User),
            _ => match env.mode? {
                Mode::User => false,
                Mode::System => matches!(self, Self::Memory),
                Mode::Hyp => matches!(self, Self::Eret),
                _ if matches!(self, Self::Saved { optional: true }) => return None,
                _ => true,
            },
        })
    }
}
