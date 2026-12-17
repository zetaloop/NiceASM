use super::{Access, Bitness, Effects, ExecutionMode, Mode};

#[derive(Clone, Copy)]
pub(crate) enum When {
    Fred(bool),
    Mpx,
    VmgexitParameter,
    User(bool),
    Kernel,
    Real,
    RealSegments(bool),
    Virtual8086,
    ProtectedIdt(bool),
    Legacy,
    Ia32e(bool),
    LongIdt,
    Descriptors,
    Shadow,
    TransferShadow,
    SupervisorShadow,
    UserShadow,
    NonzeroRelative(u8),
    LoadSegments,
}

pub(super) fn and(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), b) | (b, Some(true)) => b,
        _ => None,
    }
}

impl Mode {
    pub(crate) fn kernel(self) -> Option<bool> {
        match self.execution {
            Some(ExecutionMode::Real) => Some(true),
            Some(ExecutionMode::Virtual8086) => Some(false),
            _ => self.cpl.map(|v| v == 0),
        }
    }
    pub(super) fn execution_is(self, test: impl Fn(ExecutionMode) -> bool) -> Option<bool> {
        if let Some(v) = self.execution {
            return Some(test(v));
        }
        if self.code == Bitness::Bits64 {
            return Some(test(ExecutionMode::Long));
        }
        if self.fred == Some(true) {
            return Some(test(ExecutionMode::Compatibility));
        }
        let first = test(ExecutionMode::Protected);
        (test(ExecutionMode::Compatibility) == first
            && (self.cpl.is_some_and(|c| c != 0) || test(ExecutionMode::Real) == first)
            && (self.cpl.is_some_and(|c| c != 3) || test(ExecutionMode::Virtual8086) == first))
            .then_some(first)
    }

    pub(crate) fn fred_enabled(self) -> Option<bool> {
        and(
            self.fred,
            self.execution_is(|v| matches!(v, ExecutionMode::Long | ExecutionMode::Compatibility)),
        )
    }

    pub(crate) fn real_segments(self) -> Option<bool> {
        self.execution_is(|v| matches!(v, ExecutionMode::Real | ExecutionMode::Virtual8086))
    }

    pub(super) fn flat_size(self) -> Bitness {
        if self.code == Bitness::Bits64
            || self.execution == Some(ExecutionMode::Compatibility)
            || self.tss == Some(Bitness::Bits64)
            || self.fred_enabled() == Some(true)
        {
            Bitness::Bits64
        } else {
            Bitness::Bits32
        }
    }

    fn user(self) -> Option<bool> {
        match self.execution {
            Some(ExecutionMode::Real) => Some(false),
            Some(ExecutionMode::Virtual8086) => Some(true),
            _ => self.cpl.map(|v| v == 3),
        }
    }

    fn shadow(self) -> Option<bool> {
        let stacks = self.shadow_stacks;
        let enabled = match self.user() {
            Some(true) => stacks.user,
            Some(false) => stacks.supervisor,
            None if stacks.user == stacks.supervisor => stacks.user,
            _ => None,
        };
        and(
            enabled,
            self.execution_is(|v| !matches!(v, ExecutionMode::Real | ExecutionMode::Virtual8086)),
        )
    }
}

impl Effects<'_> {
    #[inline]
    pub(crate) fn scalar(
        self,
        operand: super::Operand,
        v: &impl super::RegisterValues,
    ) -> Option<u64> {
        match operand {
            super::Operand::Immediate(n) => Some(n),
            super::Operand::Register(r) => v.read(super::AddressInput::Register(r)),
            _ => None,
        }
    }
    fn matches(self, when: When) -> Option<bool> {
        let m = self.mode;
        match when {
            When::Fred(want) => m.fred_enabled().map(|v| v == want),
            When::Mpx => m.mpx,
            When::VmgexitParameter => m.vmgexit_parameter,
            When::User(want) => m.user().map(|v| v == want),
            When::Kernel => m.kernel(),
            When::Real => m.execution_is(|v| v == ExecutionMode::Real),
            When::RealSegments(want) => m.real_segments().map(|v| v == want),
            When::Virtual8086 => m.execution_is(|v| v == ExecutionMode::Virtual8086),
            When::ProtectedIdt(redirectable) => {
                if redirectable && m.execution == Some(ExecutionMode::Virtual8086) {
                    None
                } else {
                    m.execution_is(|v| {
                        matches!(v, ExecutionMode::Protected | ExecutionMode::Virtual8086)
                    })
                }
            }
            When::Legacy => m.execution_is(|v| {
                matches!(v, ExecutionMode::Protected | ExecutionMode::Virtual8086)
            }),
            When::Ia32e(want) => m.execution_is(|v| {
                matches!(v, ExecutionMode::Long | ExecutionMode::Compatibility) == want
            }),
            When::LongIdt => and(
                m.fred_enabled().map(|v| !v),
                m.execution_is(|v| matches!(v, ExecutionMode::Compatibility | ExecutionMode::Long)),
            ),
            When::Descriptors => m.execution_is(|v| v != ExecutionMode::Real),
            When::Shadow => m.shadow(),
            When::TransferShadow => and(
                m.execution_is(|v| v != ExecutionMode::Real),
                match m.user() {
                    Some(false) => m.shadow_stacks.supervisor,
                    _ if m.shadow_stacks.user == m.shadow_stacks.supervisor => m.shadow_stacks.user,
                    _ => None,
                },
            ),
            When::SupervisorShadow => m.shadow_stacks.supervisor,
            When::UserShadow => m.shadow_stacks.user,
            When::NonzeroRelative(bits) => match self.transfer {
                super::far::Transfer::Near(same) => Some(same < bits),
                _ => None,
            },
            When::LoadSegments => and(m.fred_enabled(), m.user().map(|v| !v)).map(|v| !v),
        }
    }

    pub(crate) fn permitted(self, tests: &[When]) -> Option<bool> {
        let mut result = Some(true);
        for &test in tests {
            match self.matches(test) {
                Some(false) => return Some(false),
                None => result = None,
                Some(true) => {}
            }
        }
        result
    }

    pub(crate) fn qualify(self, tests: &[When], access: Access) -> Option<Access> {
        match self.permitted(tests) {
            Some(true) => Some(access),
            Some(false) => None,
            None => Some(match access {
                Access::Read => Access::ConditionalRead,
                Access::Write => Access::ConditionalWrite,
                Access::ConditionalRead | Access::ConditionalWrite => access,
                _ => unreachable!(),
            }),
        }
    }
}
