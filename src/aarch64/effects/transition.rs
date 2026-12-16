use super::{
    Access, Effects, ExceptionLevel, Mode, RegisterAccess, RegisterInput, RegisterValues,
    Selection, Storage, SysReg, VectorLengths, cpu, general::Field, generated::registers::BANKS,
    memory::effective_base,
};
use crate::aarch64::{Feature, Register, Runs};
use ExceptionLevel::*;

#[derive(Clone, Copy)]
pub(in crate::aarch64) enum Transition {
    Immediate,
    Register,
    Enter,
    Exit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransitionTarget {
    Immediate(u8),
    Register(Register),
    /// Low seven bits of STINDEX_ELx.
    Saved,
}

/// One TIndex transition table lookup. The POTIndex is supplied by instruction fetch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransitionTable {
    pub target: TransitionTarget,
    pub(super) tables: Tables,
    pub(super) widths: (u8, u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Tables {
    banks: u8,
    host: Option<bool>,
    full: Option<bool>,
}

/// The byte read from the table and the portion used by this transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransitionEntry {
    pub address: u64,
    pub first: u8,
    pub bits: u8,
}

impl TransitionEntry {
    pub fn value(self, byte: u8) -> u8 {
        (byte >> self.first) & (u8::MAX >> (8 - self.bits))
    }
}

// EL0 has distinct EL1 and EL2 translation regimes.
const TABLES: [(ExceptionLevel, SysReg, SysReg); 5] = [
    (EL0, SysReg::TTTBRU_EL1, SysReg::IRTBRU_EL1),
    (EL0, SysReg::TTTBRU_EL2, SysReg::IRTBRU_EL2),
    (EL1, SysReg::TTTBRP_EL1, SysReg::IRTBRP_EL1),
    (EL2, SysReg::TTTBRP_EL2, SysReg::IRTBRP_EL2),
    (EL3, SysReg::TTTBRP_EL3, SysReg::IRTBRP_EL3),
];
const USER_EL1: u8 = 1;
const USER_EL2: u8 = 2;
const USER: u8 = USER_EL1 | USER_EL2;
const EL2_TABLES: u8 = USER_EL2 | (2 << EL2 as u8);
const EL3_TABLE: u8 = 2 << EL3 as u8;
const INDEX: [SysReg; 4] = [
    SysReg::TINDEX_EL0,
    SysReg::TINDEX_EL1,
    SysReg::TINDEX_EL2,
    SysReg::TINDEX_EL3,
];
const TGE: RegisterInput = RegisterInput::System {
    register: SysReg::HCR_EL2,
    bit: 27,
};

fn ut(el: ExceptionLevel) -> RegisterInput {
    RegisterInput::System {
        register: BANKS[el as usize - 1][5],
        bit: 0,
    }
}

fn field(
    register: SysReg,
    start: u32,
    width: u32,
    mut read: impl FnMut(RegisterInput) -> Option<u64>,
) -> Option<u8> {
    let mut value = 0;
    for i in 0..width {
        value |= (read(RegisterInput::System {
            register,
            bit: start + i,
        })? as u8
            & 1)
            << i;
    }
    Some(value)
}

impl Tables {
    fn iter(self) -> impl Iterator<Item = (ExceptionLevel, SysReg, SysReg)> {
        TABLES
            .into_iter()
            .enumerate()
            .filter_map(move |(i, v)| (self.banks & (1 << i) != 0).then_some(v))
    }

    pub(super) fn levels(self) -> u8 {
        self.banks >> 1 | self.banks & 1
    }

    pub(super) fn level(self) -> Option<ExceptionLevel> {
        match self.levels() {
            1 => Some(EL0),
            2 => Some(EL1),
            4 => Some(EL2),
            8 => Some(EL3),
            _ => None,
        }
    }
}

impl TransitionTable {
    /// Possible execution levels, transition table base registers and TIW sources.
    pub fn tables(self) -> impl Iterator<Item = (ExceptionLevel, SysReg, SysReg)> {
        self.tables.iter()
    }

    /// Resolve the byte and entry position from this fetch's POTIndex and register values.
    pub fn resolve(
        self,
        pot_index: u8,
        mut read: impl FnMut(RegisterInput) -> Option<u64>,
    ) -> Option<TransitionEntry> {
        if pot_index >= 128 {
            return None;
        }
        let (el, base, irt) = if self.tables.banks.is_power_of_two() {
            self.tables().next()?
        } else if self.tables.banks == USER {
            let host = read(TGE)? & 1 != 0 && self.tables.host?;
            TABLES[usize::from(host)]
        } else {
            return None;
        };
        let full = match (el, self.tables.full) {
            (EL0, _) => false,
            (_, Some(v)) => v,
            _ => read(ut(el))? & 1 != 0,
        };
        let tiw = field(irt, 1, 3, &mut read)?;
        let target = match self.target {
            TransitionTarget::Immediate(n) => n,
            TransitionTarget::Saved => field(BANKS[el as usize - 1][4], 0, 7, &mut read)?,
            TransitionTarget::Register(r) => {
                let value = read(RegisterInput::Register(r))? as u32;
                if value >= 128 {
                    return None;
                }
                value as u8
            }
        };
        if target >= 1 << tiw {
            return None;
        }
        let index = (u16::from(pot_index) << tiw) | u16::from(target);
        let packed = u8::from(!full);
        let address = effective_base(base, 7 + tiw - packed, self.widths, read)?;
        Some(TransitionEntry {
            address: address + u64::from(index >> packed),
            first: 4 * (index as u8 & packed),
            bits: 8 >> packed,
        })
    }
}

impl Tables {
    pub(super) fn registers(self, mode: Mode, emit: &mut dyn FnMut(RegisterAccess)) {
        let lengths = VectorLengths::current(mode.vl_bytes);
        let mut access = |register, access, first, size| {
            emit(RegisterAccess {
                storage: Storage::System(register),
                access,
                lengths,
                bits: Some(Selection::Fixed(Runs {
                    first,
                    size,
                    count: 1,
                    stride: 0,
                })),
            })
        };
        let levels = self.levels();
        let definite = levels.is_power_of_two();
        for (_, base, irt) in self.iter() {
            let read = if self.banks.is_power_of_two() {
                Access::Read
            } else {
                Access::ConditionalRead
            };
            access(irt, read, 1, 3);
            access(base, read, 6, 58);
        }
        for el in [EL0, EL1, EL2, EL3] {
            if levels & (1 << el as u8) == 0 {
                continue;
            }
            let read = if definite {
                Access::Read
            } else {
                Access::ConditionalRead
            };
            if el != EL0 && self.full != Some(false) {
                access(BANKS[el as usize - 1][5], read, 0, 1);
            }
            if el == EL0 && self.host != Some(false) {
                access(
                    SysReg::HCR_EL2,
                    if self.host == Some(true) {
                        read
                    } else {
                        Access::ConditionalRead
                    },
                    27,
                    1,
                );
            }
            // TENTER and TEXIT already transfer TINDEX and STINDEX in the exception path.
            if self.full != Some(true) {
                let reg = INDEX[el as usize];
                access(reg, read, 0, 7);
                access(
                    reg,
                    if definite {
                        Access::Write
                    } else {
                        Access::ConditionalWrite
                    },
                    0,
                    7,
                );
            }
        }
    }
}

impl Transition {
    pub(super) fn target(self, word: u32) -> TransitionTarget {
        match self {
            Transition::Exit => TransitionTarget::Saved,
            Transition::Register => match Field::X(5).register(word).root() {
                Some(r) => TransitionTarget::Register(r),
                None => TransitionTarget::Immediate(0),
            },
            _ => TransitionTarget::Immediate((word >> 5) as u8 & 127),
        }
    }
}

impl<V: RegisterValues, C: cpu::Target> Effects<'_, V, C> {
    #[inline(never)]
    pub(super) fn transition(&self, kind: Transition) -> Option<Tables> {
        let unique = matches!(kind, Transition::Enter | Transition::Exit);
        let mut banks = match self.mode.el {
            Some(EL0) => USER,
            Some(el) => 2 << el as u8,
            None => (1 << TABLES.len()) - 1,
        };
        if unique {
            banks &= !USER;
        }
        // HaveEL assumes EL0 and EL1. Both EL0 host translation and EL2 use AA64EL2.
        let present =
            |el, aa64| self.feature(aa64) != Some(false) && self.feature(el) != Some(false);
        if self.mode.el2_host == Some(false) {
            banks &= !USER_EL2;
        }
        if banks & EL2_TABLES != 0 && !present(Feature::EL2, Feature::AA64EL2) {
            banks &= !EL2_TABLES;
        }
        if banks & EL3_TABLE != 0 && !present(Feature::EL3, Feature::AA64EL3) {
            banks &= !EL3_TABLE;
        }
        let host = if banks & USER_EL2 != 0 && self.feature(Feature::VHE) != Some(false) {
            self.mode.el2_host
        } else {
            banks &= !USER_EL2;
            Some(false)
        };
        if banks != 0 && self.values.snapshot().is_some() {
            let read = |r| self.values.read(r);
            let target = kind.target(self.instruction.fields);
            let min_target = match target {
                TransitionTarget::Immediate(n) => u32::from(n),
                TransitionTarget::Register(r) => {
                    read(RegisterInput::Register(r)).unwrap_or(0) as u32
                }
                TransitionTarget::Saved => 0,
            };
            if min_target >= 128 {
                return None;
            }
            if banks & USER_EL2 != 0
                && let Some(tge) = read(TGE)
            {
                if tge & 1 == 0 {
                    banks &= !USER_EL2
                } else if host == Some(true) {
                    banks &= !USER_EL1
                }
            }
            for (i, (el, _, irt)) in TABLES.into_iter().enumerate() {
                let bank = 1 << i;
                if banks & bank == 0 {
                    continue;
                }
                if unique && read(ut(el)).is_some_and(|v| v & 1 == 0) {
                    banks &= !bank;
                    continue;
                }
                // A partial snapshot excludes the path only if no completion can fit.
                let min = if target == TransitionTarget::Saved {
                    field(BANKS[el as usize - 1][4], 0, 7, |r| read(r).or(Some(0)))?
                } else {
                    min_target as u8
                };
                if min != 0 && min >= 1 << field(irt, 1, 3, |r| read(r).or(Some(1)))? {
                    banks &= !bank;
                }
            }
        }
        if banks == 0 {
            return None;
        }
        let full = if unique {
            Some(true)
        } else if banks & !USER == 0 || self.feature(Feature::TEV) == Some(false) {
            Some(false)
        } else {
            None
        };
        Some(Tables { banks, host, full })
    }
}
