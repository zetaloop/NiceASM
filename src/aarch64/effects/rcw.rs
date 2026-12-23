use super::{
    Effects, Environment, ExceptionLevel, Feature, RegisterAccess, RegisterInput, RegisterValues,
    Storage, SysReg, VectorLengths, cpu, general::Field, ranges::Coverage,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::aarch64) enum Operation {
    Bic,
    Orr,
    Swp,
    Cas,
}

#[derive(Clone, Copy)]
pub(in crate::aarch64) struct Rcw {
    pub operation: Operation,
    pub wide: bool,
    pub soft: bool,
}

impl Rcw {
    pub(super) fn allowed(self, env: Environment, available: impl Fn(Feature) -> bool) -> bool {
        if env.d128.is_some_and(|v| v != self.wide) {
            return false;
        }
        if !self.wide {
            return true;
        }
        // D128 implies SYSREG128 and excludes privileged big-endian execution.
        env.protection != Some(false)
            && (env.el != Some(ExceptionLevel::EL2) || env.el2_host != Some(false))
            && (env.big_endian != Some(true)
                || (env.el.is_none_or(|el| el == ExceptionLevel::EL0)
                    && available(Feature::BIGENDEL0)))
    }
}

// Before a successful comparison reaches RCWCheck, memory must equal the compare operand.
#[derive(Default)]
struct Checks {
    hardware: u128,
    software: u128,
    can_fail: bool,
}

impl Checks {
    fn include(&mut self, rcw: Rcw, protection: Option<bool>, changed: u128, old: u128) {
        let protected = 1 << if rcw.wide { 114 } else { 52 };
        // Changing the valid bit or the protected bit can fail the state check
        // independently of the mask registers.
        self.can_fail |=
            changed & 1 != 0 || (protection != Some(false) && changed & protected != 0);
        if old & 1 != 0 {
            if protection != Some(false) && old & protected != 0 {
                self.hardware |= changed & !protected;
            }
            if rcw.soft {
                self.software |= if protection == Some(true) {
                    changed & !protected
                } else {
                    changed
                };
            }
        }
    }

    fn fields(&mut self, reserved: u128, first: u32, end: u32) {
        self.can_fail |= (self.hardware | self.software) & reserved != 0;
        self.hardware = fold(self.hardware & !reserved, first, end);
        self.software = fold(self.software & !reserved, first, end);
    }

    fn inputs(self) -> [(SysReg, u128); 2] {
        [
            (SysReg::RCWMASK_EL1, self.hardware),
            (SysReg::RCWSMASK_EL1, self.software),
        ]
    }
}

impl<V: RegisterValues, C: cpu::Target + ?Sized> Effects<'_, V, C> {
    fn checks(&self, rcw: Rcw) -> Checks {
        use Operation::*;
        let mut checks = Checks::default();
        let protection = if rcw.wide {
            Some(true)
        } else {
            self.env.protection
        };
        if protection == Some(false) && !rcw.soft {
            return checks;
        }
        let word = self.instruction.fields;
        let read = |field: Field| match field.register(word).root() {
            Some(r) => self.values.read(RegisterInput::Register(r)),
            None => Some(0),
        };
        let half = |pos: u8| -> (u64, u64) {
            match rcw.operation {
                Cas => {
                    let cmp = Field::Plus(16, pos);
                    let data = Field::Plus(0, pos);
                    if cmp.register(word) == data.register(word) {
                        return (0, 0);
                    }
                    let Some(old) = read(cmp) else {
                        return (u64::MAX, u64::MAX);
                    };
                    if !rcw.wide && (old & 1 == 0 || !rcw.soft && old & (1 << 52) == 0) {
                        return (0, old);
                    }
                    (read(data).map_or(u64::MAX, |new| old ^ new), old)
                }
                Swp => (u64::MAX, u64::MAX),
                Orr | Bic => {
                    let field = Field::X(if rcw.wide && pos == 0 { 0 } else { 16 });
                    (read(field).unwrap_or(u64::MAX), u64::MAX)
                }
            }
        };
        let (first, old) = half(0);
        if rcw.wide {
            let (second, prior) = if rcw.operation != Cas
                && Field::X(0).register(word) == Field::X(16).register(word)
            {
                (first, old)
            } else {
                half(1)
            };
            let pair = |a, b| u128::from(a) | (u128::from(b) << 64);
            let changed = pair(first, second);
            let before = pair(old, prior);
            if self.env.big_endian != Some(true) {
                checks.include(rcw, protection, changed, before);
            }
            let big = self.env.big_endian.unwrap_or_else(|| {
                (first != second || old != prior)
                    && self.env.el.is_none_or(|el| el == ExceptionLevel::EL0)
                    && self.feature(Feature::BIGENDEL0) != Some(false)
            });
            if big {
                checks.include(
                    rcw,
                    protection,
                    changed.rotate_left(64),
                    before.rotate_left(64),
                );
            }
            let used = checks.hardware | checks.software;
            let mut reserved =
                3 | (0x7fu128 << 101) | (3 << 119) | (3 << 125) | (((1u128 << 35) - 1) << 56);
            for (field, feature) in [(1 << 108, Feature::MEC), (15 << 121, Feature::S1POE)] {
                if used & field != 0 {
                    match self.feature(feature) {
                        Some(false) => reserved |= field,
                        None => checks.can_fail = true,
                        Some(true) => (),
                    }
                }
            }
            checks.fields(reserved, 16, 56);
        } else {
            checks.include(rcw, protection, first.into(), old.into());
            checks.fields(1, 17, 50);
        }
        checks
    }

    pub(super) fn rcw_masks(&self, rcw: Rcw, emit: &mut dyn FnMut(RegisterAccess)) {
        let checks = self.checks(rcw);
        for (register, mask) in checks.inputs() {
            Coverage::all(mask)
                .when(None)
                .accesses(
                    Storage::System(register),
                    false,
                    VectorLengths::current(self.env.vl_bytes),
                )
                .map(Into::into)
                .for_each(&mut *emit);
        }
    }

    pub(super) fn rcw_store(&self, rcw: Rcw) -> bool {
        if rcw.operation == Operation::Cas {
            return false;
        }
        let checks = self.checks(rcw);
        !checks.can_fail
            && checks.inputs().into_iter().all(|(register, mut mask)| {
                while mask != 0 {
                    let bit = mask.trailing_zeros();
                    if self
                        .values
                        .read(RegisterInput::System { register, bit })
                        .is_none_or(|v| v & 1 == 0)
                    {
                        return false;
                    }
                    mask &= mask - 1;
                }
                true
            })
    }
}

// A run of effective descriptor mask bits comes from one physical register bit.
fn fold(bits: u128, first: u32, end: u32) -> u128 {
    let repeated = (1u128 << end) - (1u128 << first);
    (bits & !repeated) | (u128::from(bits & repeated != 0) << first)
}
