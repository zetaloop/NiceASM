pub(super) mod input;

use super::{Instruction, Register, SysReg, generated};
pub use input::{RegisterInput, RegisterValues, Snapshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExceptionLevel {
    EL0,
    EL1,
    EL2,
    EL3,
}

/// Known execution state for resolving architectural register accesses.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mode {
    pub el: Option<ExceptionLevel>,
    pub spsel: Option<bool>,
}

/// Architectural storage shared by different operand spellings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Storage {
    Register(Register),
    Stack(ExceptionLevel),
    System(SysReg),
    Ffr,
    Za,
    Zt0,
}

impl Mode {
    pub const fn stack_pointer(self) -> Storage {
        match (self.el, self.spsel) {
            (Some(ExceptionLevel::EL0), _) | (_, Some(false)) => {
                Storage::Stack(ExceptionLevel::EL0)
            }
            (Some(el), Some(true)) => Storage::Stack(el),
            _ => Storage::Register(Register::SP),
        }
    }
}

impl Register {
    pub const fn storage(self, mode: Mode) -> Option<Storage> {
        match self.root() {
            Some(Self::SP) => Some(mode.stack_pointer()),
            Some(r) => Some(Storage::Register(r)),
            None => None,
        }
    }
}

impl SysReg {
    pub const fn storage(self) -> Storage {
        let register = if self.0 & 0x8000 != 0 {
            Self::lookup(self.0, 3)
        } else {
            self
        };
        match register {
            Self::SP_EL0 => Storage::Stack(ExceptionLevel::EL0),
            Self::SP_EL1 => Storage::Stack(ExceptionLevel::EL1),
            Self::SP_EL2 => Storage::Stack(ExceptionLevel::EL2),
            _ => Storage::System(register),
        }
    }
}

/// The execution effects of a concrete instruction.
#[derive(Debug, Clone, Copy)]
pub struct Effects<'a, V = ()> {
    instruction: &'a Instruction,
    values: V,
}

impl Instruction {
    pub const fn effects(&self) -> Effects<'_> {
        Effects {
            instruction: self,
            values: (),
        }
    }
}

/// NZCV register accesses, using the architectural bit positions [31:28].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlagEffects {
    /// Bits that may be read, including conditional reads.
    pub read: u32,
    /// Bits assigned during execution, including assignments of constant values.
    pub written: u32,
    /// Subset of `read` that can be skipped.
    pub conditional_read: u32,
}

impl<'a, V: RegisterValues> Effects<'a, V> {
    /// Supplies register inputs on demand. Return `None` for an unknown value.
    pub fn with_registers<F: Fn(RegisterInput) -> Option<u64>>(
        self,
        read: F,
    ) -> Effects<'a, Snapshot<F>> {
        Effects {
            instruction: self.instruction,
            values: Snapshot(read),
        }
    }

    /// NZCV data accesses, including state saved or restored by an explicit exception transfer.
    pub fn flags(&self) -> FlagEffects {
        generated::flag_effects(self.instruction, &self.values)
    }
}

impl FlagEffects {
    pub(super) const fn masks(read: u8, written: u8) -> Self {
        Self {
            read: (read as u32) << 28,
            written: (written as u32) << 28,
            conditional_read: 0,
        }
    }

    pub(super) const fn possible_read(mask: u8) -> Self {
        Self {
            conditional_read: (mask as u32) << 28,
            ..Self::masks(mask, 0)
        }
    }

    pub(super) fn condition(inst: &Instruction, written: u8) -> Self {
        Self {
            read: inst.condition().unwrap().flags_read(),
            ..Self::masks(0, written)
        }
    }

    pub(super) fn save(taken: Option<bool>) -> Self {
        match taken {
            Some(true) => Self::masks(15, 0),
            Some(false) => Self::default(),
            None => Self::possible_read(15),
        }
    }

    pub(super) fn fault_condition(inst: &Instruction, values: &impl RegisterValues) -> Self {
        let c = inst.condition().unwrap();
        let mut flags = Self::save(input::condition(values, c));
        flags.read |= c.flags_read();
        flags.conditional_read &= !c.flags_read();
        flags
    }

    pub(super) fn terminate(taken: Option<bool>) -> Self {
        match taken {
            Some(true) => Self::masks(0, 9),
            Some(false) => Self::masks(2, 9),
            None => Self {
                written: 9 << 28,
                ..Self::possible_read(2)
            },
        }
    }

    pub(super) fn system(word: u32, start: u8, write: bool) -> Self {
        let raw = (word >> start) as u16 | 0x8000;
        if raw == const { SysReg::NZCV.selector() } {
            if write {
                Self::masks(0, 15)
            } else {
                Self::masks(15, 0)
            }
        } else if !write
            && (raw == const { SysReg::RNDR.selector() }
                || raw == const { SysReg::RNDRRS.selector() })
        {
            // Arm's RNDR and RNDRRS register descriptions specify NZCV even when no number is returned.
            Self::masks(0, 15)
        } else {
            Self::default()
        }
    }
}
