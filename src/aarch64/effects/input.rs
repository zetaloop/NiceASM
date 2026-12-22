use super::super::{Condition, Flag, Operand, Register, RegisterClass, SysReg, generated};

/// A pre-instruction value requested by an effects query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegisterInput {
    /// A general-purpose register's X view, or the active SP.
    Register(Register),
    /// One NZCV bit, returned in bit zero.
    Flag(Flag),
    /// One bit of a physical P register, including its predicate-as-counter view.
    Predicate { register: Register, bit: u32 },
    /// One selection bit of a Z register, numbered from its low end.
    Vector { register: Register, bit: u32 },
    /// One complete vector element, numbered from the low end of its Z register.
    VectorElement {
        register: Register,
        index: usize,
        bytes: u8,
    },
    /// One bit of the first-fault register before the instruction.
    Ffr { bit: u32 },
    /// One raw system register bit before execution-mode overrides.
    System { register: SysReg, bit: u32 },
}

pub trait RegisterValues: Source {
    fn read(&self, input: RegisterInput) -> Option<u64>;
}

pub trait Source {
    // Specialize the default inputs and share one reader across all explicit snapshots.
    fn reader(&self) -> &(impl RegisterValues + ?Sized)
    where
        Self: Sized;

    fn snapshot(&self) -> Option<&dyn RegisterValues>;
}

impl<V: RegisterValues> Source for &V {
    fn reader(&self) -> &(impl RegisterValues + ?Sized) {
        V::reader(self)
    }

    fn snapshot(&self) -> Option<&dyn RegisterValues> {
        V::snapshot(self)
    }
}

impl Source for () {
    fn reader(&self) -> &(impl RegisterValues + ?Sized) {
        self
    }

    fn snapshot(&self) -> Option<&dyn RegisterValues> {
        None
    }
}

impl<F: Fn(RegisterInput) -> Option<u64>> Source for Snapshot<F> {
    fn reader(&self) -> &(impl RegisterValues + ?Sized) {
        self as &dyn RegisterValues
    }

    fn snapshot(&self) -> Option<&dyn RegisterValues> {
        Some(self)
    }
}

impl<V: RegisterValues> RegisterValues for &V {
    fn read(&self, input: RegisterInput) -> Option<u64> {
        V::read(self, input)
    }
}

impl RegisterValues for () {
    #[inline]
    fn read(&self, input: RegisterInput) -> Option<u64> {
        matches!(
            input,
            RegisterInput::System {
                register: SysReg::FPCR,
                bit: generated::NEP
            }
        )
        .then_some(0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Snapshot<F>(pub(super) F);

impl<F: Fn(RegisterInput) -> Option<u64>> RegisterValues for Snapshot<F> {
    fn read(&self, input: RegisterInput) -> Option<u64> {
        (self.0)(input)
    }
}

pub(in crate::aarch64) fn condition(values: &impl RegisterValues, c: Condition) -> Option<bool> {
    c.evaluate(|flag| values.read(RegisterInput::Flag(flag)).map(|v| v & 1 != 0))
}

pub(super) fn scalar(values: &impl RegisterValues, op: Operand) -> Option<u64> {
    match op {
        Operand::Immediate(value) => Some(value),
        Operand::Register(r) => {
            let Some(root) = r.register.root() else {
                return Some(0);
            };
            let v = values.read(RegisterInput::Register(root))?;
            Some(if r.register.class() == RegisterClass::W {
                u64::from(v as u32)
            } else {
                v
            })
        }
        _ => unreachable!(),
    }
}

pub(in crate::aarch64) fn test_bit(
    values: &impl RegisterValues,
    reg: Operand,
    bit: Operand,
    set: bool,
) -> Option<bool> {
    let Operand::Immediate(index) = bit else {
        unreachable!()
    };
    Some((scalar(values, reg)? >> index & 1 != 0) == set)
}

pub(in crate::aarch64) fn compare(
    values: &impl RegisterValues,
    left: Operand,
    right: Operand,
    width: u32,
    op: Condition,
) -> Option<bool> {
    use Condition::*;
    if left == right {
        return Some(matches!(op, Eq | Ge | Cs));
    }
    let high = u64::MAX >> (64 - width);
    let sign = if matches!(op, Ge | Gt | Lt) {
        1 << (width - 1)
    } else {
        0
    };
    // Bias the sign bit so signed and unsigned operands share the same ordered bounds.
    let key = |v: u64| (v & high) ^ sign;
    let bounds = |value: Option<u64>| value.map_or((0, high), |v| (key(v), key(v)));
    if matches!(op, Cc | Lt) && matches!(right,Operand::Immediate(v) if key(v)==0) {
        return Some(false);
    }
    let a = scalar(values, left);
    if matches!(op, Eq | Ne) {
        return Some((key(a?) == key(scalar(values, right)?)) == (op == Eq));
    }
    let (lo, hi) = bounds(a);
    let test = |a, b| match op {
        Gt | Hi => a > b,
        Ge | Cs => a >= b,
        Lt | Cc => a < b,
        _ => unreachable!(),
    };
    if test(lo, high) == test(hi, 0) {
        return Some(test(lo, high));
    }
    let (min, max) = bounds(scalar(values, right));
    (test(lo, max) == test(hi, min)).then_some(test(lo, max))
}
