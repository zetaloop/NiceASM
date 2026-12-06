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
    Prefetch,
    RangePrefetch,
    Barrier,
    BarrierNxs,
}

impl Selector {
    pub fn read(self, value: u8) -> Operand {
        match self {
            Self::Prefetch => Prefetch::Memory(value).into(),
            Self::RangePrefetch => Prefetch::Range(value).into(),
            Self::Barrier | Self::BarrierNxs => Barrier {
                bits: value,
                nxs: matches!(self, Self::BarrierNxs),
            }
            .into(),
        }
    }

    pub fn value(self, operand: Operand) -> Result<u64, Error> {
        match (self, operand) {
            (Self::Prefetch, Operand::Prefetch(Prefetch::Memory(v)))
            | (Self::RangePrefetch, Operand::Prefetch(Prefetch::Range(v))) => Ok(u64::from(v)),
            (Self::Barrier, Operand::Barrier(Barrier { bits, nxs: false }))
            | (Self::BarrierNxs, Operand::Barrier(Barrier { bits, nxs: true })) => {
                Ok(u64::from(bits))
            }
            (Self::Prefetch | Self::RangePrefetch | Self::Barrier, Operand::Immediate(v)) => Ok(v),
            _ => Err(Error::Operand),
        }
    }
}
