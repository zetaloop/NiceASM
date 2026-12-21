use super::{Access, Bitness, Effects};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mode {
    Real,
    Virtual8086,
    Protected,
    /// 16- or 32-bit code with IA-32e active.
    Compatibility,
    /// 64-bit code with IA-32e active.
    Long,
}

/// Effective shadow-stack enables at CPL 3 and CPL 0–2, respectively.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShadowStacks {
    pub user: Option<bool>,
    pub supervisor: Option<bool>,
}

impl From<bool> for ShadowStacks {
    fn from(enabled: bool) -> Self {
        Self {
            user: Some(enabled),
            supervisor: Some(enabled),
        }
    }
}

/// Code-segment and stack-address widths, plus any known execution conditions.
/// In legacy modes the stack width comes from SS.B.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Environment {
    pub code: Bitness,
    pub stack: Bitness,
    /// Format of the current task state segment, independent of the stack and call gate widths.
    pub tss: Option<Bitness>,
    pub mode: Option<Mode>,
    pub cpl: Option<u8>,
    pub fred: Option<bool>,
    /// Effective MPX enable at the current privilege level.
    pub mpx: Option<bool>,
    /// Effective VMGEXIT parameter delivery in the current guest.
    pub vmgexit_parameter: Option<bool>,
    pub shadow_stacks: ShadowStacks,
}

impl From<Bitness> for Environment {
    fn from(code: Bitness) -> Self {
        Self {
            code,
            stack: code,
            tss: None,
            mode: None,
            cpl: None,
            fred: None,
            mpx: None,
            vmgexit_parameter: None,
            shadow_stacks: ShadowStacks::default(),
        }
    }
}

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

impl Environment {
    pub(crate) fn kernel(self) -> Option<bool> {
        match self.mode {
            Some(Mode::Real) => Some(true),
            Some(Mode::Virtual8086) => Some(false),
            _ => self.cpl.map(|v| v == 0),
        }
    }
    pub(super) fn mode_is(self, test: impl Fn(Mode) -> bool) -> Option<bool> {
        if let Some(v) = self.mode {
            return Some(test(v));
        }
        if self.code == Bitness::Bits64 {
            return Some(test(Mode::Long));
        }
        if self.fred == Some(true) {
            return Some(test(Mode::Compatibility));
        }
        let first = test(Mode::Protected);
        (test(Mode::Compatibility) == first
            && (self.cpl.is_some_and(|c| c != 0) || test(Mode::Real) == first)
            && (self.cpl.is_some_and(|c| c != 3) || test(Mode::Virtual8086) == first))
            .then_some(first)
    }

    pub(super) fn ia32e(self) -> Option<bool> {
        self.mode_is(|v| matches!(v, Mode::Long | Mode::Compatibility))
    }

    pub(crate) fn fred_enabled(self) -> Option<bool> {
        and(self.fred, self.ia32e())
    }

    pub(crate) fn real_segments(self) -> Option<bool> {
        self.mode_is(|v| matches!(v, Mode::Real | Mode::Virtual8086))
    }

    pub(super) fn flat_size(self) -> Bitness {
        if self.code == Bitness::Bits64
            || self.mode == Some(Mode::Compatibility)
            || self.tss == Some(Bitness::Bits64)
            || self.fred_enabled() == Some(true)
        {
            Bitness::Bits64
        } else {
            Bitness::Bits32
        }
    }

    fn user(self) -> Option<bool> {
        match self.mode {
            Some(Mode::Real) => Some(false),
            Some(Mode::Virtual8086) => Some(true),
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
            self.mode_is(|v| !matches!(v, Mode::Real | Mode::Virtual8086)),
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
            super::Operand::Register(r) => v.read(super::RegisterInput::Register(r)),
            _ => None,
        }
    }
    fn matches(self, when: When) -> Option<bool> {
        let env = self.env;
        match when {
            When::Fred(want) => env.fred_enabled().map(|v| v == want),
            When::Mpx => env.mpx,
            When::VmgexitParameter => env.vmgexit_parameter,
            When::User(want) => env.user().map(|v| v == want),
            When::Kernel => env.kernel(),
            When::Real => env.mode_is(|v| v == Mode::Real),
            When::RealSegments(want) => env.real_segments().map(|v| v == want),
            When::Virtual8086 => env.mode_is(|v| v == Mode::Virtual8086),
            When::ProtectedIdt(redirectable) => {
                if redirectable && env.mode == Some(Mode::Virtual8086) {
                    None
                } else {
                    env.mode_is(|v| matches!(v, Mode::Protected | Mode::Virtual8086))
                }
            }
            When::Legacy => env.mode_is(|v| matches!(v, Mode::Protected | Mode::Virtual8086)),
            When::Ia32e(want) => env.ia32e().map(|v| v == want),
            When::LongIdt => and(env.fred_enabled().map(|v| !v), env.ia32e()),
            When::Descriptors => env.mode_is(|v| v != Mode::Real),
            When::Shadow => env.shadow(),
            When::TransferShadow => and(
                env.mode_is(|v| v != Mode::Real),
                match env.user() {
                    Some(false) => env.shadow_stacks.supervisor,
                    _ if env.shadow_stacks.user == env.shadow_stacks.supervisor => {
                        env.shadow_stacks.user
                    }
                    _ => None,
                },
            ),
            When::SupervisorShadow => env.shadow_stacks.supervisor,
            When::UserShadow => env.shadow_stacks.user,
            When::NonzeroRelative(bits) => match self.transfer {
                super::far::Transfer::Near(same) => Some(same < bits),
                _ => None,
            },
            When::LoadSegments => and(env.fred_enabled(), env.user().map(|v| !v)).map(|v| !v),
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
