use super::super::{Operand, SysReg, generated};
use super::{Effects, FlagEffects, Mode, RegisterAccess, RegisterValues, Storage};

pub(in crate::aarch32) enum El3Access {
    Always,
    NonSecureBank,
    El2Enabled,
}

pub(in crate::aarch32) enum SystemRole {
    Register,
    Operation,
    Translate,
}

pub(in crate::aarch32) struct SystemAccess {
    pub mask: u64,
    pub levels: u8,
    pub indirect: u8,
    pub optional: u8,
    pub role: SystemRole,
    pub el3: El3Access,
}

impl<V: RegisterValues, C> Effects<'_, V, C> {
    fn system_levels(&self, rule: &SystemAccess) -> u8 {
        let levels = self.env.levels() & rule.levels;
        if levels & 8 == 0 || matches!(rule.el3, El3Access::Always) {
            return levels;
        }
        // In Monitor mode SCR.NS selects the lower bank, not the current security state.
        let monitor = self.env.mode.is_none_or(|m| m == Mode::Monitor);
        let enabled = self.env.el2_enabled;
        if !monitor
            || matches!(rule.el3, El3Access::El2Enabled) && enabled == Some(false)
            || levels == 8
                && enabled != Some(true)
                && self.system_bit(SysReg::SCR, 0) == Some(false)
        {
            return levels & !8;
        }
        levels
    }

    pub(super) fn coprocessor(&self, conditional: bool, emit: &mut impl FnMut(RegisterAccess)) {
        let inst = self.instruction;
        let write = inst.fields & (1 << 20) == 0;
        let count = inst.operands().len() - 1;
        let Some(Operand::System(mut reg)) = inst.operand(if write { 0 } else { count }) else {
            unreachable!()
        };
        let apsr = !write && inst.operand(0) == Some(Operand::ApsrNzcv);
        if apsr && !generated::apsr_source(inst.fields) {
            return;
        }
        let mut bits = if count == 1 {
            u64::from(u32::MAX)
        } else {
            u64::MAX
        };
        let conditional = conditional || inst.unpredictable();
        let optional;
        if reg.0 >= SysReg::PAIR {
            // Arm ARM G7.3.1: unused CPUID reads return RES0 or UNKNOWN.
            match reg.fields() {
                Some((15, 0, 0, m, op)) if !write => {
                    if self.env.mode == Some(Mode::User) {
                        return;
                    }
                    if m != 0 || !matches!(op, 4 | 7) {
                        return self.core(0, true, conditional, u32::MAX, emit);
                    }
                    reg = SysReg::MIDR;
                }
                Some(
                    (15, _, 9, 0..=2 | 5..=8 | 15, _)
                    | (15, _, 10, 0 | 1 | 4 | 8, _)
                    | (15, _, 11, 0..=8 | 15, _)
                    | (15, _, 15, _, _),
                ) => (),
                Some((14, 1, 0..=7, _, _)) if self.env.mode != Some(Mode::User) => (),
                None if matches!(reg.pair_fields(), Some((15, _, 15))) => (),
                _ => return,
            }
        }
        let storage = if reg.0 >= SysReg::PAIR {
            // An implementation may supply a constant or ignore the write.
            optional = true;
            Storage::Selector(reg)
        } else {
            let index = generated::SYSTEM_USAGE[reg.0 as usize][usize::from(write)];
            let rule = &generated::SYSTEM_RULES[index as usize];
            let eligible = self.system_levels(rule);
            if eligible == 0 {
                return;
            }
            bits &= rule.mask;
            optional = eligible & rule.optional != 0;
            if apsr {
                bits &= u64::from(FlagEffects::NZCV);
            }
            match rule.role {
                SystemRole::Operation => {
                    return self.core(1, false, conditional || optional, bits as u32, emit);
                }
                SystemRole::Translate => {
                    self.core(1, false, conditional, bits as u32, emit);
                    emit(RegisterAccess::new(
                        Storage::System(SysReg::PAR),
                        RegisterAccess::direction(true, conditional),
                        0,
                        64,
                    ));
                    return;
                }
                SystemRole::Register
                    if matches!(reg, SysReg::MIDR | SysReg::MPIDR) && eligible & 2 != 0 =>
                {
                    match self.env.el2_enabled {
                        Some(false) => Storage::System(reg),
                        Some(true) if eligible == 2 => Storage::System(if reg == SysReg::MIDR {
                            SysReg::VPIDR
                        } else {
                            SysReg::VMPIDR
                        }),
                        _ => Storage::Selector(reg),
                    }
                }
                SystemRole::Register
                    if matches!(reg, SysReg::VPIDR | SysReg::VMPIDR)
                        && self.env.el2_enabled == Some(true) =>
                {
                    Storage::System(reg)
                }
                SystemRole::Register if eligible & rule.indirect != 0 => Storage::Selector(reg),
                SystemRole::Register => Storage::System(reg),
            }
        };
        RegisterAccess::mask(
            storage,
            RegisterAccess::direction(write, conditional || optional),
            bits,
            emit,
        );
        if !apsr {
            let conditional = conditional || write && optional;
            let first = usize::from(write);
            let mut low = if write { bits as u32 } else { u32::MAX };
            if count == 2 {
                let high = if write { (bits >> 32) as u32 } else { u32::MAX };
                if self.reg(first) == self.reg(first + 1) {
                    low |= high;
                } else {
                    self.core(first + 1, !write, conditional, high, emit);
                }
            }
            self.core(first, !write, conditional, low, emit);
        }
    }
}
