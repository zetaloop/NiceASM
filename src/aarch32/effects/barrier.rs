use super::super::{Feature as F, Mnemonic, Operand, SysReg, generated::sync::*};
use super::{A64Register, Effects, Entry, RegisterInput, RegisterValues, Rule, Transfer};
use crate::arm::barrier::*;
use A64Register::*;
use core::cell::OnceCell;

impl<V: RegisterValues, C: Fn(F) -> Option<bool>> Effects<'_, V, C> {
    fn a64_bit(&self, register: A64Register, bit: u32) -> Option<bool> {
        self.values
            .read(RegisterInput::A64 { register, bit })
            .map(|v| v & 1 != 0)
    }

    fn cp15_enabled(&self) -> bool {
        let env = self.route_env();
        let levels = env.levels();
        let host =
            if levels & 1 == 0 || env.el1_aarch32 == Some(true) || env.el2_aarch32 == Some(true) {
                Some(false)
            } else {
                and(env.el2_enabled, || {
                    and(self.feature(F::VHE), || {
                        and(self.system_bit(SysReg::HCR, HCR_TGE), || {
                            or(self.feature(F::E2H0).map(|v| !v), || {
                                self.system_bit(SysReg::HCR2, HCR_E2H - 32)
                            })
                        })
                    })
                })
            };
        // An undefined CP15 barrier cannot complete normally.
        (levels & 0b1010 != 0 || levels & 1 != 0 && host != Some(true))
            && self.system_bit(SysReg::SCTLR, SCTLR_CP15BEN) != Some(false)
            || (levels & 4 != 0 || host != Some(false))
                && self.system_bit(SysReg::HSCTLR, SCTLR_CP15BEN) != Some(false)
    }

    fn el3_allows(&self, bit: u32) -> Option<bool> {
        or(self.feature(F::EL3).map(|v| !v), || {
            self.a64_bit(ScrEl3, bit)
        })
    }

    fn hcrx(&self, bit: u32) -> Option<bool> {
        and(self.feature(F::HCX), || {
            and(self.el3_allows(SCR_HXEN), || self.a64_bit(HcrxEl2, bit))
        })
    }

    fn nxs(&self) -> Option<bool> {
        let env = self.route_env();
        if env.levels() & 3 == 0 || env.el2_aarch32 == Some(true) {
            return Some(false);
        }
        and(env.el2_enabled, || {
            and(env.el2_aarch32.map(|v| !v), || {
                and(self.feature(F::XS), || self.hcrx(HCRX_FNXS))
            })
        })
    }

    fn entry_barriers(&self, entry: Entry, conditional: bool, mut emit: impl FnMut(BarrierEffect)) {
        let env = self.route_env();
        let dest = self.destinations(entry, env);
        let levels = dest.a64_levels();
        if !dest.a32() && levels == 0 {
            return;
        }
        let mut report = |kind, effect| {
            if effect != Some(false) {
                emit(BarrierEffect {
                    kind,
                    condition: if !conditional && effect == Some(true) {
                        BarrierCondition::Always
                    } else {
                        BarrierCondition::Conditional
                    },
                })
            }
        };
        if levels == 0 || matches!(entry, Entry::Debug(_)) {
            return report(BarrierKind::Context, Some(true));
        }
        let active = || (1..=3).filter(|&el| levels & (1 << el) != 0);
        let sctlr = |el, bit| match el {
            1 => self.system_bit(SysReg::SCTLR, bit),
            2 => self.system_bit(SysReg::HSCTLR, bit),
            _ => self.a64_bit(SctlrEl3, bit),
        };
        let context = or(self.feature(F::EXS).map(|v| !v), || {
            merge(active().map(|el| sctlr(el, SCTLR_EIS)))
        });
        let second = OnceCell::new();
        let nmea = |el| {
            if el == 3 {
                return and(self.feature(F::DOUBLEFAULT), || {
                    and(self.a64_bit(ScrEl3, SCR_NMEA), || {
                        or(self.feature(F::DOUBLEFAULT2), || {
                            self.system_bit(SysReg::SCR, SCR_EA)
                        })
                    })
                });
            }
            let enabled = second.get_or_init(|| {
                and(self.feature(F::DOUBLEFAULT2), || {
                    and(self.feature(F::SCTLR2), || self.el3_allows(SCR_SCTLR2EN))
                })
            });
            and(*enabled, || {
                let level = if el == 2 {
                    Some(true)
                } else {
                    or(env.el2_enabled.map(|v| !v), || self.hcrx(HCRX_SCTLR2EN))
                };
                and(level, || {
                    self.a64_bit(if el == 1 { Sctlr2El1 } else { Sctlr2El2 }, SCTLR2_NMEA)
                })
            })
        };
        let errors = and(self.feature(F::IESB), || {
            merge(active().map(|el| or(sctlr(el, SCTLR_IESB), || nmea(el))))
        });
        let combine = |value: Option<bool>, arm: bool| value.filter(|v| !dest.a32() || *v == arm);
        report(BarrierKind::Error, combine(errors, false));
        report(BarrierKind::Context, combine(context, true));
    }

    /// Visits synchronizations on normal completion, including exception transfers.
    pub fn barriers(&self, mut emit: impl FnMut(BarrierEffect)) {
        use BarrierKind as B;
        use Mnemonic as M;
        let i = self.instruction;
        let m = i.code.mnemonic();
        let condition = || match self.flag_access(true).1 {
            Some(false) => None,
            Some(true) if !i.unpredictable() => Some(BarrierCondition::Always),
            _ => Some(BarrierCondition::Conditional),
        };
        let kind = match m {
            M::DMB => B::DataMemory(BarrierAccess::from_option(i.fields & 15)),
            M::DSB => {
                if let Some(condition) = condition() {
                    emit(BarrierEffect {
                        kind: B::dsb(i.fields & 15, self.nxs()),
                        condition,
                    });
                }
                return;
            }
            M::ISB => B::Context,
            M::SSBB => B::StoreBypassVirtual,
            M::PSSBB => B::StoreBypassPhysical,
            M::CSDB => B::Consumption,
            M::SB if self.feature(F::SB) != Some(false) => B::Speculation,
            M::TSB if self.feature(F::TRF) != Some(false) => B::Trace,
            M::ESB if self.feature(F::RAS) != Some(false) => B::Error,
            M::MCR => match i.operand(0) {
                Some(Operand::System(SysReg::CP15DMB)) => B::DataMemory(BarrierAccess::All),
                Some(Operand::System(SysReg::CP15DSB)) => B::dsb(15, Some(false)),
                Some(Operand::System(SysReg::CP15ISB)) => B::Context,
                _ => return,
            },
            _ => {
                if let Rule::Entry(entry) = i.code.register_rule() {
                    if let Some(c) = condition() {
                        self.entry_barriers(entry, c == BarrierCondition::Conditional, emit);
                    }
                    return;
                }
                if !matches!(
                    i.code.transfer(i),
                    Some(Transfer::Memory | Transfer::Saved { .. } | Transfer::Eret)
                ) {
                    return;
                }
                B::Context
            }
        };
        if let Some(condition) = condition()
            && (m != M::MCR || self.cp15_enabled())
        {
            emit(BarrierEffect { kind, condition });
        }
    }
}
