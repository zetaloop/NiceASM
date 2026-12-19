use super::{Error, Operand};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Hint {
    Balanced,
    NotBalanced,
    Return,
    Call,
    Jump,
    JumpCall,
    Keep,
    Stream,
    NoPriority,
    Priority,
    NoStoreSharedStream,
    StoreSharedStream,
    Csync,
    Dsync,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Prefetch {
    Memory(u8),
    Range(u8),
    /// An unnamed SVE prefetch operation.
    Scalable(u8),
}

/// A five-bit SVE predicate constraint, including its unnamed numeric encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PredicatePattern(pub(super) u8);

/// Number of vector lengths represented by a predicate-as-counter operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VectorCount(pub(super) u8);

impl VectorCount {
    pub const fn get(self) -> u8 {
        2 << self.0
    }
}

impl From<VectorCount> for Operand {
    fn from(count: VectorCount) -> Self {
        Self::VectorCount(count)
    }
}

impl PredicatePattern {
    pub const fn new(bits: u8) -> Option<Self> {
        if bits < 32 { Some(Self(bits)) } else { None }
    }

    pub const fn bits(self) -> u8 {
        self.0
    }
}

impl From<PredicatePattern> for Operand {
    fn from(pattern: PredicatePattern) -> Self {
        Self::Pattern(pattern)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Barrier {
    pub(super) bits: u8,
    pub(super) nxs: bool,
}

impl Barrier {
    pub const fn bits(self) -> u8 {
        self.bits
    }

    pub const fn is_nxs(self) -> bool {
        self.nxs
    }
}

impl From<Hint> for Operand {
    fn from(value: Hint) -> Self {
        Self::Hint(value)
    }
}

impl From<Prefetch> for Operand {
    fn from(value: Prefetch) -> Self {
        Self::Prefetch(value)
    }
}

impl From<Barrier> for Operand {
    fn from(value: Barrier) -> Self {
        Self::Barrier(value)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Selector {
    Prefetch(u32),
    RangePrefetch,
    ScalablePrefetch,
    Barrier,
    BarrierNxs,
    Pattern,
    VectorCount,
}

impl Selector {
    pub fn read(self, value: u8) -> Operand {
        match self {
            Self::Pattern => PredicatePattern(value).into(),
            Self::VectorCount => VectorCount(value).into(),
            Self::Prefetch(names)
                if super::generated::PREFETCH_NAMES & !names & (1 << value) != 0 =>
            {
                Operand::Immediate(value.into())
            }
            Self::Prefetch(_) => Prefetch::Memory(value).into(),
            Self::RangePrefetch => Prefetch::Range(value).into(),
            Self::ScalablePrefetch => {
                super::generated::SCALABLE_PREFETCH[usize::from(value)].into()
            }
            Self::Barrier | Self::BarrierNxs => Barrier {
                bits: value,
                nxs: matches!(self, Self::BarrierNxs),
            }
            .into(),
        }
    }

    pub fn value(self, operand: Operand) -> Result<u64, Error> {
        match (self, operand) {
            (Self::Pattern, Operand::Pattern(p)) => Ok(u64::from(p.0)),
            (Self::VectorCount, Operand::VectorCount(count)) => Ok(u64::from(count.0)),
            (Self::ScalablePrefetch, Operand::Prefetch(hint)) => {
                super::generated::SCALABLE_PREFETCH
                    .iter()
                    .position(|&h| h == hint)
                    .map(|n| n as u64)
                    .ok_or(Error::Operand)
            }
            (Self::Prefetch(names), Operand::Prefetch(Prefetch::Memory(v)))
                if v < 32 && super::generated::PREFETCH_NAMES & !names & (1 << v) == 0 =>
            {
                Ok(u64::from(v))
            }
            (Self::RangePrefetch, Operand::Prefetch(Prefetch::Range(v))) => Ok(u64::from(v)),
            (Self::Barrier, Operand::Barrier(Barrier { bits, nxs: false }))
            | (Self::BarrierNxs, Operand::Barrier(Barrier { bits, nxs: true })) => {
                Ok(u64::from(bits))
            }
            (
                Self::Prefetch(_)
                | Self::RangePrefetch
                | Self::ScalablePrefetch
                | Self::Barrier
                | Self::Pattern,
                Operand::Immediate(v),
            ) => Ok(v),
            _ => Err(Error::Operand),
        }
    }
}
