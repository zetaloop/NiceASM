use super::{
    Effects, ExceptionLevel, Feature, RegisterInput, RegisterValues, SysReg, cpu, generated,
    transition::Transition,
};
use crate::aarch64::SysOp;
use ExceptionLevel::*;
use generated::sync::*;

/// Access types ordered before and after a data barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierAccess {
    /// Reads before, reads and writes after.
    Reads,
    /// Writes on both sides.
    Writes,
    /// Reads and writes on both sides.
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaintenanceScope {
    NonShareable,
    InnerShareable,
    OuterShareable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierKind {
    DataMemory(BarrierAccess),
    DataSynchronization {
        access: BarrierAccess,
        maintenance: Option<MaintenanceScope>,
        /// Effective nXS, including the EL2 override.
        nxs: Option<bool>,
    },
    /// Context synchronization includes instruction fetch synchronization.
    Context,
    InstructionFetch,
    Speculation,
    StoreBypassVirtual,
    StoreBypassPhysical,
    Consumption,
    Error,
    Profiling,
    Trace,
    Gcs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierCondition {
    Always,
    Conditional,
    /// On exception entry when context synchronization is disabled.
    WithoutContext,
    /// Test a bit of the logical entry extracted from this memory read.
    Transition {
        source: usize,
        bit: u8,
        requires_legal_return: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BarrierEffect {
    pub kind: BarrierKind,
    pub condition: BarrierCondition,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::aarch64) enum Action {
    Dmb,
    Dsb,
    Nxs,
    Fixed(BarrierKind),
    Debug,
    System,
    Entry,
    Return,
    Fault,
    Transition,
}

fn and(a: Option<bool>, b: impl FnOnce() -> Option<bool>) -> Option<bool> {
    match a {
        Some(false) => Some(false),
        Some(true) => b(),
        None => b().filter(|v| !*v),
    }
}

fn or(a: Option<bool>, b: impl FnOnce() -> Option<bool>) -> Option<bool> {
    match a {
        Some(true) => Some(true),
        Some(false) => b(),
        None => b().filter(|v| *v),
    }
}

fn merge(levels: u8, mut value: impl FnMut(ExceptionLevel) -> Option<bool>) -> Option<bool> {
    let mut values = [EL1, EL2, EL3]
        .into_iter()
        .filter(|&el| levels & (1 << el as u8) != 0)
        .map(&mut value);
    let first = values.next()??;
    values.all(|v| v == Some(first)).then_some(first)
}

impl<V: RegisterValues, C: cpu::Target> Effects<'_, V, C> {
    fn bit(&self, register: SysReg, bit: u32) -> Option<bool> {
        self.values
            .read(RegisterInput::System { register, bit })
            .map(|v| v & 1 != 0)
    }

    fn el2_enabled(&self) -> Option<bool> {
        if self.mode.el == Some(EL2) || self.mode.el2_host == Some(true) {
            return Some(true);
        }
        if !self.have_el(EL2) {
            return Some(false);
        }
        and(self.feature(Feature::AA64EL2), || {
            if !self.have_el(EL3) {
                return Some(true);
            }
            or(self.feature(Feature::AA64EL3).map(|v| !v), || {
                or(self.bit(SysReg::SCR_EL3, SCR_NS), || {
                    and(self.feature(Feature::SEL2), || {
                        self.bit(SysReg::SCR_EL3, SCR_EEL2)
                    })
                })
            })
        })
    }

    fn el3_allows(&self, bit: u32) -> Option<bool> {
        if !self.have_el(EL3) {
            return Some(true);
        }
        or(self.feature(Feature::AA64EL3).map(|v| !v), || {
            self.bit(SysReg::SCR_EL3, bit)
        })
    }

    fn hcrx(&self, bit: u32) -> Option<bool> {
        and(self.feature(Feature::HCX), || {
            and(self.el3_allows(SCR_HXEN), || {
                self.bit(SysReg::HCRX_EL2, bit)
            })
        })
    }

    fn nxs(&self) -> Option<bool> {
        if matches!(self.mode.el, Some(EL2 | EL3)) {
            return Some(false);
        }
        let lower = self.mode.el.map(|_| true);
        and(lower, || {
            and(self.feature(Feature::XS), || {
                and(self.el2_enabled(), || self.hcrx(HCRX_FNXS))
            })
        })
    }

    fn sctlr2_enabled(&self, el: ExceptionLevel) -> Option<bool> {
        if el == EL3 {
            return Some(true);
        }
        and(self.feature(Feature::SCTLR2), || {
            and(self.el3_allows(SCR_SCTLR2EN), || {
                if el == EL2 {
                    return Some(true);
                }
                or(self.el2_enabled().map(|v| !v), || self.hcrx(HCRX_SCTLR2EN))
            })
        })
    }

    fn sync(&self, levels: u8, returning: bool, unique: bool) -> (Option<bool>, Option<bool>) {
        let sctlr = |el: ExceptionLevel| {
            [SysReg::SCTLR_EL1, SysReg::SCTLR_EL2, SysReg::SCTLR_EL3][el as usize - 1]
        };
        let sctlr2 = |el: ExceptionLevel| {
            [SysReg::SCTLR2_EL1, SysReg::SCTLR2_EL2, SysReg::SCTLR2_EL3][el as usize - 1]
        };
        let enabled = [const { core::cell::OnceCell::new() }; 3];
        let second = |el, bit| {
            and(
                *enabled[el as usize - 1].get_or_init(|| self.sctlr2_enabled(el)),
                || self.bit(sctlr2(el), bit),
            )
        };
        let context = or(self.feature(Feature::EXS).map(|v| !v), || {
            merge(levels, |el| {
                if unique {
                    second(el, if returning { SCTLR2_TEOS } else { SCTLR2_TEIS })
                } else {
                    self.bit(sctlr(el), if returning { SCTLR_EOS } else { SCTLR_EIS })
                }
            })
        });
        let errors = and(self.feature(Feature::IESB), || {
            merge(levels, |el| {
                or(self.bit(sctlr(el), SCTLR_IESB), || {
                    if el == EL3 {
                        and(self.feature(Feature::DOUBLEFAULT), || {
                            and(self.bit(SysReg::SCR_EL3, SCR_NMEA), || {
                                if returning {
                                    self.bit(SysReg::SCR_EL3, SCR_EA)
                                } else {
                                    or(self.feature(Feature::DOUBLEFAULT2), || {
                                        self.bit(SysReg::SCR_EL3, SCR_EA)
                                    })
                                }
                            })
                        })
                    } else if returning {
                        Some(false)
                    } else {
                        and(self.feature(Feature::DOUBLEFAULT2), || {
                            second(el, SCTLR2_NMEA)
                        })
                    }
                })
            })
        });
        (context, errors)
    }

    /// Visits independent synchronization effects. Iteration order does not
    /// prescribe the implementation's timing of implicit error synchronization.
    pub fn barriers(&self, mut emit: impl FnMut(BarrierEffect)) {
        use BarrierCondition::{Always, Conditional};
        use BarrierKind as B;
        let inst = self.instruction;
        let Some(action) = generated::barrier(inst.code) else {
            return;
        };
        if action == Action::System && SysOp::read(inst.fields) != SysOp::GCSSS2 {
            return;
        }
        let execution = generated::execution(inst);
        let Some((e, tables)) = self.executing(&execution, &mut cpu::Inputs::default()) else {
            return;
        };
        let mut report = |kind, condition| emit(BarrierEffect { kind, condition });
        let mut single = |kind| report(kind, Always);
        match action {
            Action::Dmb | Action::Dsb | Action::Nxs => {
                let option = inst.fields >> 8 & 15;
                let access = match option & 3 {
                    _ if action == Action::Nxs => BarrierAccess::All,
                    1 => BarrierAccess::Reads,
                    2 => BarrierAccess::Writes,
                    _ => BarrierAccess::All,
                };
                if action == Action::Dmb {
                    return single(B::DataMemory(access));
                }
                match option {
                    0 => return single(B::StoreBypassVirtual),
                    4 => return single(B::StoreBypassPhysical),
                    _ => (),
                }
                let maintenance = (access == BarrierAccess::All).then_some(match option >> 2 {
                    1 => MaintenanceScope::NonShareable,
                    2 if option & 3 != 0 => MaintenanceScope::InnerShareable,
                    _ => MaintenanceScope::OuterShareable,
                });
                single(B::DataSynchronization {
                    access,
                    maintenance,
                    nxs: if action == Action::Nxs {
                        Some(true)
                    } else {
                        self.nxs()
                    },
                });
            }
            Action::Debug => {
                if self.debug_levels() != 0 {
                    single(B::Context)
                }
            }
            Action::Fixed(kind) => single(kind),
            Action::System => match e.mode.gcs {
                Some(false) => (),
                Some(true) => single(B::Gcs),
                None => report(B::Gcs, Conditional),
            },
            Action::Entry | Action::Fault | Action::Return | Action::Transition => {
                let mut returning = action == Action::Return;
                let taken = if action == Action::Fault {
                    generated::registers::control(inst, &self.values).taken
                } else {
                    Some(true)
                };
                if taken == Some(false) {
                    return;
                }
                let levels = if let Some(t) = tables {
                    returning = matches!(execution.transition, Some(Transition::Exit));
                    report(
                        B::Speculation,
                        BarrierCondition::Transition {
                            source: 0,
                            bit: 2,
                            requires_legal_return: returning,
                        },
                    );
                    if !returning && !matches!(execution.transition, Some(Transition::Enter)) {
                        return;
                    }
                    t.levels()
                } else {
                    let mut levels = if returning {
                        e.mode.el.map_or(14, |el| 1 << el as u8)
                    } else {
                        e.entry_levels() << 1
                    };
                    for el in [EL2, EL3] {
                        if levels & (1 << el as u8) != 0 && !e.have_el(el) {
                            levels &= !(1 << el as u8)
                        }
                    }
                    levels
                };
                if levels == 0 {
                    return;
                }
                let (context, errors) = e.sync(levels, returning, tables.is_some());
                let condition = |v| {
                    if v == Some(true) && taken == Some(true) {
                        Always
                    } else {
                        Conditional
                    }
                };
                if errors != Some(false) {
                    report(B::Error, condition(errors))
                }
                if context != Some(false) {
                    report(B::Context, condition(context))
                }
                if !returning
                    && (tables.is_some() || action == Action::Fault)
                    && context != Some(true)
                {
                    report(
                        B::InstructionFetch,
                        if context.is_none() {
                            BarrierCondition::WithoutContext
                        } else {
                            condition(Some(true))
                        },
                    );
                }
            }
        }
    }
}
