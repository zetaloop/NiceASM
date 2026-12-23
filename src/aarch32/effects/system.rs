use super::super::{Mnemonic, SysReg, generated, system::Selection};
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
    Trace(crate::arm::trace::Width, bool),
}

pub(in crate::aarch32) struct SystemAccess {
    pub mask: u64,
    pub levels: u8,
    pub indirect: u8,
    pub optional: u8,
    pub role: SystemRole,
    pub el3: El3Access,
}

impl<V: RegisterValues, C: crate::aarch32::cpu::Target + ?Sized> Effects<'_, V, C> {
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

    pub(super) fn coprocessor(
        &self,
        conditional: bool,
        inputs: &super::cpu::Inputs,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let inst = self.instruction;
        let write = inst.fields & (1 << 20) == 0;
        let pair = matches!(inst.code.mnemonic(), Mnemonic::MCRR | Mnemonic::MRRC);
        let reg = inst.cp_register(pair, write);
        let apsr = !write && !pair && inst.fields >> 12 & 15 == 15;
        if apsr && !generated::apsr_source(inst.fields) {
            return;
        }
        let mut bits = if pair { u64::MAX } else { u64::from(u32::MAX) };
        let conditional = conditional || inst.unpredictable();
        let optional;
        let storage = match reg.selection(write) {
            Selection::Unallocated => return,
            Selection::Identification if self.env.mode == Some(Mode::User) => return,
            Selection::Identification => return self.core(0, true, conditional, u32::MAX, emit),
            Selection::Implementation => {
                // An implementation may supply a constant or ignore the write.
                optional = true;
                Storage::Selector(reg)
            }
            Selection::Named(reg) => {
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
                    SystemRole::Trace(width, high) => {
                        let root = Storage::System(SysReg(reg.0 - u16::from(high)));
                        let shift = if high { 32 } else { 0 };
                        let (certain, possible) =
                            width.masks([SysReg::TRCIDR2, SysReg::TRCIDR3, SysReg::TRCIDR4], |r| {
                                inputs
                                    .registers
                                    .get(r)
                                    .unwrap_or_else(|| self.cpu.and_then(|cpu| cpu.register(r)))
                            });
                        let certain = if conditional || optional { 0 } else { certain };
                        for (mask, maybe) in [(certain, false), (possible & !certain, true)] {
                            let mask = mask & rule.mask;
                            if mask == 0 {
                                continue;
                            }
                            RegisterAccess::mask(
                                root,
                                RegisterAccess::direction(write, maybe),
                                mask,
                                emit,
                            );
                            if write {
                                self.core(1, false, maybe, (mask >> shift) as u32, emit);
                            }
                        }
                        if !write {
                            self.core(0, true, conditional, u32::MAX, emit);
                        }
                        return;
                    }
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
                            Some(true) if eligible == 2 => {
                                Storage::System(if reg == SysReg::MIDR {
                                    SysReg::VPIDR
                                } else {
                                    SysReg::VMPIDR
                                })
                            }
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
            if pair {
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
