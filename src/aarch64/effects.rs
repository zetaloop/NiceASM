use super::{Instruction, SysReg, generated};

/// The execution effects of a concrete instruction.
#[derive(Debug, Clone, Copy)]
pub struct Effects<'a> {
    instruction: &'a Instruction,
}

impl Instruction {
    pub const fn effects(&self) -> Effects<'_> {
        Effects { instruction: self }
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

impl Effects<'_> {
    /// NZCV data accesses, including state saved or restored by an explicit exception transfer.
    pub fn flags(&self) -> FlagEffects {
        generated::flag_effects(self.instruction)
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

    pub(super) fn fault_condition(inst: &Instruction) -> Self {
        let tested = inst.condition().unwrap().flags_read();
        let mut flags = Self::masks(15, 0);
        if tested != 0 {
            flags.conditional_read = flags.read & !tested;
        }
        flags
    }

    pub(super) fn terminate(word: u32, left: u8, right: u8, ne: bool) -> Self {
        if ((word >> left) ^ (word >> right)) & 31 == 0 {
            Self::masks(if ne { 2 } else { 0 }, 9)
        } else {
            Self {
                written: 9 << 28,
                ..Self::possible_read(2)
            }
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
