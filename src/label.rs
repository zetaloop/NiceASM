use core::ops::{Add, Sub};

/// A symbolic position marker within a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(pub(crate) u32);

/// The destination of a block address reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    /// A local label plus a signed byte offset.
    Label(Label, i64),
    /// A label in the block at this input index of a joint layout, plus a signed byte offset.
    Block(usize, Label, i64),
    Address(u64),
}

impl From<Label> for Target {
    #[inline]
    fn from(label: Label) -> Self {
        Self::Label(label, 0)
    }
}

impl From<u64> for Target {
    #[inline]
    fn from(address: u64) -> Self {
        Self::Address(address)
    }
}

impl From<(usize, Label)> for Target {
    #[inline]
    fn from((block, label): (usize, Label)) -> Self {
        Self::Block(block, label, 0)
    }
}

impl Target {
    #[inline]
    fn offset(self, bytes: i64) -> Self {
        match self {
            Self::Label(label, offset) => Self::Label(label, offset.wrapping_add(bytes)),
            Self::Block(block, label, offset) => {
                Self::Block(block, label, offset.wrapping_add(bytes))
            }
            Self::Address(ip) => Self::Address(ip.wrapping_add_signed(bytes)),
        }
    }
}

impl Add<i64> for Target {
    type Output = Self;
    #[inline]
    fn add(self, bytes: i64) -> Self {
        self.offset(bytes)
    }
}

impl Sub<i64> for Target {
    type Output = Self;
    #[inline]
    fn sub(self, bytes: i64) -> Self {
        self.offset(bytes.wrapping_neg())
    }
}

impl Add<i64> for Label {
    type Output = Target;
    #[inline]
    fn add(self, bytes: i64) -> Target {
        Target::Label(self, bytes)
    }
}

impl Sub<i64> for Label {
    type Output = Target;
    #[inline]
    fn sub(self, bytes: i64) -> Target {
        Target::Label(self, bytes.wrapping_neg())
    }
}
