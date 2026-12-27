use alloc::vec::Vec;
use core::{
    fmt,
    ops::{Add, Sub},
};

pub(crate) mod layout;

/// A position in a block, valid until that block is cleared.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label<A = u64>(pub(crate) u32, core::marker::PhantomData<A>);

impl<A> fmt::Debug for Label<A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Label").field(&self.0).finish()
    }
}

impl<A> Label<A> {
    pub(crate) fn new(index: u32) -> Self {
        Self(index, core::marker::PhantomData)
    }
}

/// The destination of a block address reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target<A = u64> {
    /// A local label plus a signed byte offset.
    Label(Label<A>, i64),
    /// A label in the block at this input index of a joint layout, plus a signed byte offset.
    Block(usize, Label<A>, i64),
    Address(A),
}

impl<A> Target<A> {
    pub(crate) fn resolve<R>(
        self,
        local: usize,
        address: impl FnOnce(A) -> R,
        label: impl FnOnce(usize, Label<A>, i64) -> R,
    ) -> R {
        match self {
            Self::Address(ip) => address(ip),
            Self::Label(l, n) => label(local, l, n),
            Self::Block(b, l, n) => label(b, l, n),
        }
    }
}

impl<A> From<Label<A>> for Target<A> {
    #[inline]
    fn from(label: Label<A>) -> Self {
        Self::Label(label, 0)
    }
}

impl<A> From<(usize, Label<A>)> for Target<A> {
    #[inline]
    fn from((block, label): (usize, Label<A>)) -> Self {
        Self::Block(block, label, 0)
    }
}

macro_rules! address {
    ($ip:ty) => {
        impl From<$ip> for Target<$ip> {
            #[inline]
            fn from(address: $ip) -> Self {
                Self::Address(address)
            }
        }

        impl Target<$ip> {
            #[inline]
            fn offset(self, bytes: i64) -> Self {
                match self {
                    Self::Label(label, offset) => Self::Label(label, offset.wrapping_add(bytes)),
                    Self::Block(block, label, offset) => {
                        Self::Block(block, label, offset.wrapping_add(bytes))
                    }
                    Self::Address(ip) => Self::Address(ip.wrapping_add_signed(bytes as _)),
                }
            }
        }

        impl Add<i64> for Target<$ip> {
            type Output = Self;
            #[inline]
            fn add(self, bytes: i64) -> Self {
                self.offset(bytes)
            }
        }

        impl Sub<i64> for Target<$ip> {
            type Output = Self;
            #[inline]
            fn sub(self, bytes: i64) -> Self {
                self.offset(bytes.wrapping_neg())
            }
        }
    };
}
address!(u32);
address!(u64);

impl<A> Add<i64> for Label<A> {
    type Output = Target<A>;
    #[inline]
    fn add(self, bytes: i64) -> Target<A> {
        Target::Label(self, bytes)
    }
}

impl<A> Sub<i64> for Label<A> {
    type Output = Target<A>;
    #[inline]
    fn sub(self, bytes: i64) -> Target<A> {
        Target::Label(self, bytes.wrapping_neg())
    }
}

pub(crate) fn padding(ip: u64, alignment: u32) -> usize {
    (ip.wrapping_neg() & u64::from(alignment - 1)) as usize
}

pub(crate) fn ordered<E, K: Ord>(
    entries: &[E],
    key: fn(&E) -> K,
) -> Option<impl Fn(K) -> Option<usize>> {
    entries
        .is_sorted_by(|a, b| key(a) < key(b))
        .then_some(move |addr| entries.binary_search_by_key(&addr, key).ok())
}

/// Strictly ordered inputs let us allocate labels only for internal destinations.
pub(crate) fn bindings<'a, E, K: Ord, B, L: Copy, F: Fn(&E) -> Option<K>>(
    entries: &'a [E],
    key: fn(&E) -> K,
    branch: F,
    block: &mut B,
    label: fn(&mut B) -> L,
) -> Option<impl Iterator<Item = (Option<L>, Option<L>)> + use<'a, E, K, B, L, F>> {
    let find = ordered(entries, key)?;
    let position = move |entry: &E| find(branch(entry)?);
    let mut labels = Vec::new();
    for pos in entries.iter().filter_map(&position) {
        if labels.is_empty() {
            labels.resize(entries.len(), None);
        }
        labels[pos].get_or_insert_with(|| label(block));
    }
    Some(entries.iter().enumerate().map(move |(i, entry)| {
        if labels.is_empty() {
            return (None, None);
        }
        (labels[i], position(entry).and_then(|pos| labels[pos]))
    }))
}

/// Maps original instruction addresses to labels. The labels stay in input order even if you place the instructions in a different order.
pub struct EntryMap<K = u64, A = u64> {
    labels: Vec<Label<A>>,
    entries: Vec<(K, Target<A>)>,
}

impl<K: Copy + Ord, A: Copy> EntryMap<K, A> {
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            labels: Vec::with_capacity(n),
            entries: Vec::with_capacity(n),
        }
    }

    pub(crate) fn extend(
        &mut self,
        entries: impl IntoIterator<Item = (K, Label<A>)>,
        target: impl Fn(Label<A>) -> Target<A>,
    ) {
        for (ip, label) in entries {
            self.labels.push(label);
            self.entries.push((ip, target(label)));
        }
    }

    pub(crate) fn index(&mut self) {
        if !self.entries.is_sorted_by_key(|&(ip, _)| ip) {
            self.entries.sort_unstable_by_key(|&(ip, _)| ip);
        }
    }

    /// Returns all matches. An address can occur more than once in the input.
    pub fn targets(&self, ip: K) -> impl Iterator<Item = Target<A>> + '_ {
        let start = self.entries.partition_point(|&(entry, _)| entry < ip);
        self.entries[start..]
            .iter()
            .take_while(move |&&(entry, _)| entry == ip)
            .map(|&(_, target)| target)
    }

    #[inline]
    pub fn labels(&self) -> &[Label<A>] {
        &self.labels
    }

    #[inline]
    pub fn label(&self, index: usize) -> Label<A> {
        self.labels[index]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    #[inline]
    pub fn into_labels(self) -> Vec<Label<A>> {
        self.labels
    }
}
