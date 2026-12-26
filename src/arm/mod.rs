use core::fmt;
pub(crate) mod barrier;
pub mod cpu;
mod generated;
pub use generated::Feature;
pub(crate) mod state;
pub(crate) mod trace;

#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Default)]
pub(crate) struct Alignment {
    pub entry: bool,
    pub known: bool,
}

#[cfg(feature = "alloc")]
impl Alignment {
    pub fn needs_check(&mut self, at_start: bool) -> bool {
        if self.known {
            return false;
        }
        self.known = true;
        self.entry |= at_start;
        !at_start
    }

    // The entry check occupies a source position but needs no layout step.
    pub fn source(self, index: usize) -> usize {
        index + usize::from(self.entry)
    }
}

pub(crate) fn shifted_bits(
    width: u32,
    count: i64,
    signed: bool,
    rounded: bool,
    saturate: bool,
) -> core::ops::Range<u32> {
    let amount = count.unsigned_abs().min(u64::from(width) + 1) as u32;
    if count >= 0 {
        return 0..if saturate {
            width
        } else {
            width.saturating_sub(amount)
        };
    }
    let first = if signed && !rounded {
        amount.min(width - 1)
    } else if signed && amount >= width {
        width
    } else {
        (amount - u32::from(rounded)).min(width)
    };
    first..width
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Access {
    Read,
    ConditionalRead,
    Write,
    ConditionalWrite,
}

impl Access {
    pub const fn may_read(self) -> bool {
        matches!(self, Self::Read | Self::ConditionalRead)
    }
    pub const fn may_write(self) -> bool {
        matches!(self, Self::Write | Self::ConditionalWrite)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryOrder {
    Relaxed,
    Acquire,
    AcquireRcpc,
    LimitedAcquire,
    LimitedRelease,
    Release,
}

/// Ordering applies only when this direction of the access takes place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryDirection {
    pub order: MemoryOrder,
    pub conditional: bool,
}

/// A condition flag, numbered by its position in NZCV.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Flag {
    N = 31,
    Z = 30,
    C = 29,
    V = 28,
}

impl Flag {
    pub const fn mask(self) -> u32 {
        1 << self as u8
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Condition {
    Eq,
    Ne,
    Cs,
    Cc,
    Mi,
    Pl,
    Vs,
    Vc,
    Hi,
    Ls,
    Ge,
    Lt,
    Gt,
    Le,
    Al,
    Nv,
}

impl Condition {
    pub(super) const NAMES: [&str; 16] = [
        "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al",
        "nv",
    ];

    pub const fn from_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("hs") {
            return Some(Self::Cs);
        }
        if name.eq_ignore_ascii_case("lo") {
            return Some(Self::Cc);
        }
        let mut i = 0;
        while i < Self::NAMES.len() {
            if Self::NAMES[i].eq_ignore_ascii_case(name) {
                return Some(Self::ALL[i]);
            }
            i += 1;
        }
        None
    }

    /// Mask of the architectural NZCV register bits used by this condition.
    pub const fn flags_read(self) -> u32 {
        use Flag::*;
        match self {
            Self::Eq | Self::Ne => Z.mask(),
            Self::Cs | Self::Cc => C.mask(),
            Self::Mi | Self::Pl => N.mask(),
            Self::Vs | Self::Vc => V.mask(),
            Self::Hi | Self::Ls => C.mask() | Z.mask(),
            Self::Ge | Self::Lt => N.mask() | V.mask(),
            Self::Gt | Self::Le => N.mask() | V.mask() | Z.mask(),
            Self::Al | Self::Nv => 0,
        }
    }

    /// Evaluates this condition with N, Z, C and V in bits 31 through 28.
    pub const fn holds(self, nzcv: u32) -> bool {
        let neg = nzcv & Flag::N.mask() != 0;
        let zero = nzcv & Flag::Z.mask() != 0;
        let carry = nzcv & Flag::C.mask() != 0;
        let overflow = nzcv & Flag::V.mask() != 0;
        let base = match self {
            Self::Eq | Self::Ne => zero,
            Self::Cs | Self::Cc => carry,
            Self::Mi | Self::Pl => neg,
            Self::Vs | Self::Vc => overflow,
            Self::Hi | Self::Ls => carry && !zero,
            Self::Ge | Self::Lt => neg == overflow,
            Self::Gt | Self::Le => neg == overflow && !zero,
            Self::Al | Self::Nv => return true,
        };
        base ^ (self as u8 & 1 != 0)
    }

    /// Evaluates the condition as far as the supplied flag values determine it.
    pub fn evaluate(self, mut read: impl FnMut(Flag) -> Option<bool>) -> Option<bool> {
        let inputs = self.flags_read();
        // In every compound test using Z, a set Z decides the result on its own.
        let zero = if inputs & Flag::Z.mask() != 0 {
            match read(Flag::Z) {
                Some(true) => return Some(self.holds(Flag::Z.mask())),
                z => z,
            }
        } else {
            Some(false)
        };
        let mut flags = 0;
        for flag in [Flag::C, Flag::N, Flag::V] {
            if inputs & flag.mask() != 0 && read(flag)? {
                flags |= flag.mask();
            }
        }
        let result = self.holds(flags);
        (zero.is_some() || result == self.holds(flags | Flag::Z.mask())).then_some(result)
    }

    pub const ALL: [Self; 16] = [
        Self::Eq,
        Self::Ne,
        Self::Cs,
        Self::Cc,
        Self::Mi,
        Self::Pl,
        Self::Vs,
        Self::Vc,
        Self::Hi,
        Self::Ls,
        Self::Ge,
        Self::Lt,
        Self::Gt,
        Self::Le,
        Self::Al,
        Self::Nv,
    ];
}

impl fmt::Display for Condition {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(Self::NAMES[*self as usize])
    }
}

/// An integer operand before the encoding selects its element width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Imm([u8; 8]);

impl Imm {
    pub const ZERO: Self = Self::new(0);

    pub const fn new(value: u64) -> Self {
        Self(value.to_le_bytes())
    }

    pub const fn value(self) -> u64 {
        u64::from_le_bytes(self.0)
    }

    pub const fn signed(self) -> i64 {
        i64::from_le_bytes(self.0)
    }
}

impl From<u64> for Imm {
    fn from(value: u64) -> Self {
        Self::new(value)
    }
}

impl From<i64> for Imm {
    fn from(value: i64) -> Self {
        Self(value.to_le_bytes())
    }
}

/// An exact floating-point operand value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FloatImm([u8; 8]);

impl FloatImm {
    pub const fn new(value: f64) -> Self {
        Self(value.to_le_bytes())
    }

    pub const fn value(self) -> f64 {
        f64::from_le_bytes(self.0)
    }

    pub(super) const fn expand(raw: u8) -> Self {
        let sign = ((raw >> 7) as u64) << 63;
        let exponent = 1020 + (((raw >> 4 & 7) ^ 4) as u64);
        Self((sign | (exponent << 52) | (((raw & 15) as u64) << 48)).to_le_bytes())
    }

    pub(super) const fn encode(self) -> Option<u8> {
        let raw = (self.0[7] & 0x80) | (self.0[6] & 0x7f);
        if Self::expand(raw).value().to_bits() == self.value().to_bits() {
            Some(raw)
        } else {
            None
        }
    }
}

pub(super) fn expand_bytes(raw: u8) -> u64 {
    u64::from_le_bytes(core::array::from_fn(|i| 0u8.wrapping_sub(raw >> i & 1)))
}

pub(super) const fn byte_mask(value: u64) -> Option<u8> {
    let mut raw = 0;
    let mut i = 0;
    while i < 8 {
        match value.to_le_bytes()[i] {
            255 => raw |= 1 << i,
            0 => {}
            _ => return None,
        }
        i += 1;
    }
    Some(raw)
}

pub(super) const fn sized(value: u64, width: u32) -> Option<u64> {
    let mask = u64::MAX >> (64 - width);
    if value <= mask || value >= !(mask >> 1) {
        Some(value & mask)
    } else {
        None
    }
}
