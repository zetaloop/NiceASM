use super::{
    Effects, RegisterValues,
    generated::flags::{ACTIONS, CHECKS, IDS, RULES, leaf},
};

/// Possible actions on architectural RFLAGS bits. Actions can overlap across runtime outcomes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlagEffects {
    /// Flags whose values may be read.
    pub read: u32,
    /// Flags assigned a computed value. For all affected bits, use [`Self::modified`].
    pub written: u32,
    pub cleared: u32,
    pub set: u32,
    pub undefined: u32,
    /// A possible write that can also be skipped entirely.
    pub conditional: u32,
}

impl FlagEffects {
    pub const CF: u32 = 1;
    pub const PF: u32 = 1 << 2;
    pub const AF: u32 = 1 << 4;
    pub const ZF: u32 = 1 << 6;
    pub const SF: u32 = 1 << 7;
    pub const TF: u32 = 1 << 8;
    pub const IF: u32 = 1 << 9;
    pub const DF: u32 = 1 << 10;
    pub const OF: u32 = 1 << 11;
    pub const IOPL: u32 = 3 << 12;
    pub const NT: u32 = 1 << 14;
    pub const RF: u32 = 1 << 16;
    pub const VM: u32 = 1 << 17;
    pub const AC: u32 = 1 << 18;
    pub const VIF: u32 = 1 << 19;
    pub const VIP: u32 = 1 << 20;
    pub const ID: u32 = 1 << 21;

    pub const fn modified(self) -> u32 {
        self.written | self.cleared | self.set | self.undefined
    }

    fn either(self, other: Self) -> Self {
        Self {
            read: self.read | other.read,
            written: self.written | other.written,
            cleared: self.cleared | other.cleared,
            set: self.set | other.set,
            undefined: self.undefined | other.undefined,
            conditional: self.conditional
                | other.conditional
                | (self.modified() ^ other.modified()),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Count {
    Shift,
    Arithmetic,
    Double,
    Rotate,
    Carry,
}

#[derive(Clone, Copy)]
pub(crate) enum FlagRule {
    Plain(u8),
    Bitness([u8; 3]),
    Suppress(u8, u8),
    Repeat(u8, u8),
    Shift(Count, u8, Option<u8>),
    Compare(u8, u8),
    AmdCall(u8),
    Entry([u8; 3], u8, EntryKind),
    Checked(u8, u8),
    Leaves([u8; 3]),
}

#[derive(Clone, Copy)]
pub(crate) enum EntryKind {
    System,
    Interrupt,
    Into,
}

impl<V: RegisterValues> Effects<'_, V> {
    /// Flag roles in the issuing context, including possible outcomes of runtime counts and conditions.
    pub fn flags(&self) -> FlagEffects {
        self.flag_effects(V::PROVIDED.then_some(&self.values))
    }

    pub(super) fn flag_effects(&self, values: Option<&impl RegisterValues>) -> FlagEffects {
        match RULES[usize::from(IDS[self.instruction.code().0 as usize])] {
            FlagRule::Plain(id) => ACTIONS[usize::from(id)],
            rule => self.context().dynamic_flags(rule, values),
        }
    }
}

impl Effects<'_> {
    fn dynamic_flags(
        self,
        mut rule: FlagRule,
        values: Option<&impl RegisterValues>,
    ) -> FlagEffects {
        use super::RegisterInput::Register;
        if let FlagRule::Checked(id, guard) = rule {
            if self.permitted(CHECKS[usize::from(guard)]) == Some(false) {
                return FlagEffects::default();
            }
            rule = RULES[usize::from(id)];
        }
        let inst = self.instruction;
        let input = match rule {
            FlagRule::Shift(..) if inst.modifiers().no_flags => return FlagEffects::default(),
            FlagRule::Shift(_, _, None) => Some(inst.values[0]),
            FlagRule::Shift(_, _, Some(n)) => {
                values.and_then(|v| v.read(Register(inst.registers[usize::from(n)])))
            }
            FlagRule::Leaves(_) => values.and_then(|v| v.selector()),
            FlagRule::Compare(_, scc) if !matches!(scc, 10 | 11) => {
                values.and_then(|v| v.read(Register(self.status_register())))
            }
            _ => None,
        };
        self.flag_result(rule, input)
    }

    fn flag_result(self, rule: FlagRule, input: Option<u64>) -> FlagEffects {
        use FlagEffects as F;
        let action = |id: u8| ACTIONS[usize::from(id)];
        let inst = self.instruction;
        match rule {
            FlagRule::Checked(..) => unreachable!(),
            FlagRule::Leaves(rows) => action(leaf(rows[self.env.code as usize], input, self.env)),
            FlagRule::Plain(id) => action(id),
            FlagRule::Bitness(ids) => action(ids[self.env.code as usize]),
            FlagRule::Suppress(a, b) => action(if inst.modifiers().no_flags { b } else { a }),
            FlagRule::Repeat(a, b) => action(if inst.repeat_prefix() == 0 { a } else { b }),
            FlagRule::AmdCall(id) => {
                let legacy = F {
                    cleared: F::IF | F::VM | F::RF,
                    ..F::default()
                };
                match self.env.ia32e() {
                    Some(false) => legacy,
                    Some(true) => action(id),
                    None => legacy.either(action(id)),
                }
            }
            FlagRule::Entry(ids, fred, kind) => {
                let fred = action(fred);
                let classic = if !matches!(kind, EntryKind::System)
                    && self.env.mode == Some(super::Mode::Real)
                {
                    F {
                        read: fred.read & 0xffff,
                        cleared: F::IF | F::TF | F::AC,
                        ..F::default()
                    }
                } else {
                    action(ids[self.env.code as usize])
                };
                let entry = match self.env.fred_enabled() {
                    Some(false) => classic,
                    Some(true) => fred,
                    None => classic.either(fred),
                };
                if matches!(kind, EntryKind::Into) {
                    entry.either(F {
                        read: F::OF,
                        ..F::default()
                    })
                } else {
                    entry
                }
            }
            FlagRule::Compare(id, scc) => {
                let normal = action(id);
                if scc == 10 {
                    return normal;
                }
                let mut set = 0;
                let dfv = inst.modifiers().default_flags;
                for (byte, flags) in [(8, F::OF), (4, F::SF), (2, F::ZF), (1, F::CF | F::PF)] {
                    if dfv & byte != 0 {
                        set |= flags
                    }
                }
                let alternate = F {
                    set,
                    cleared: (F::OF | F::SF | F::ZF | F::CF | F::PF | F::AF) & !set,
                    ..F::default()
                };
                if scc == 11 {
                    return alternate;
                }
                let tested = [
                    F::OF,
                    F::CF,
                    F::ZF,
                    F::CF | F::ZF,
                    F::SF,
                    0,
                    F::SF | F::OF,
                    F::SF | F::OF | F::ZF,
                ][usize::from(scc / 2)];
                F {
                    read: tested,
                    ..match input {
                        Some(f) if super::Condition::ALL[usize::from(scc)].test(f as u32) => normal,
                        Some(_) => alternate,
                        None => normal.either(alternate),
                    }
                }
            }
            FlagRule::Shift(kind, width, _) => {
                let at = |n: u8| {
                    let n = n & if width == 64 { 63 } else { 31 };
                    if n == 0 || matches!(kind, Count::Carry) && n.is_multiple_of(width + 1) {
                        return F::default();
                    }
                    let mut out = F::default();
                    let carry = matches!(kind, Count::Carry);
                    if carry {
                        out.read = F::CF
                    }
                    out.written = F::CF;
                    if matches!(kind, Count::Shift | Count::Arithmetic | Count::Double) {
                        out.written |= F::PF | F::ZF | F::SF;
                        out.undefined = F::AF;
                        if matches!(kind, Count::Double) && n > width {
                            return F {
                                undefined: F::CF | F::PF | F::AF | F::ZF | F::SF | F::OF,
                                ..F::default()
                            };
                        }
                        if matches!(kind, Count::Shift) && n >= width {
                            out.written &= !F::CF;
                            out.undefined |= F::CF;
                        }
                    }
                    if n == 1 {
                        if matches!(kind, Count::Arithmetic) {
                            out.cleared = F::OF
                        } else {
                            out.written |= F::OF
                        }
                    } else {
                        out.undefined |= F::OF
                    }
                    out
                };
                match input {
                    Some(n) => at(n as u8),
                    _ => [1, 2, width, width + 1]
                        .into_iter()
                        .fold(F::default(), |result, n| result.either(at(n))),
                }
            }
        }
    }
}
