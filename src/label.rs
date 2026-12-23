use alloc::vec::Vec;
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

/// Strictly ordered inputs let us allocate labels only for internal destinations.
pub(crate) fn bindings<'a, E, K: Ord, B>(
    entries: &'a [E],
    key: fn(&E) -> K,
    branch: fn(&E) -> Option<K>,
    block: &mut B,
    label: fn(&mut B) -> Label,
) -> Option<impl Iterator<Item = (Option<Label>, Option<Label>)> + use<'a, E, K, B>> {
    if !entries.is_sorted_by(|a, b| key(a) < key(b)) {
        return None;
    }
    let position = move |entry: &E| entries.binary_search_by_key(&branch(entry)?, &key).ok();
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
pub struct EntryMap<K = u64> {
    labels: Vec<Label>,
    entries: Vec<(K, Target)>,
}

impl<K: Copy + Ord> EntryMap<K> {
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            labels: Vec::with_capacity(n),
            entries: Vec::with_capacity(n),
        }
    }

    pub(crate) fn extend(
        &mut self,
        entries: impl IntoIterator<Item = (K, Label)>,
        target: impl Fn(Label) -> Target,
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
    pub fn targets(&self, ip: K) -> impl Iterator<Item = Target> + '_ {
        let start = self.entries.partition_point(|&(entry, _)| entry < ip);
        self.entries[start..]
            .iter()
            .take_while(move |&&(entry, _)| entry == ip)
            .map(|&(_, target)| target)
    }

    #[inline]
    pub fn labels(&self) -> &[Label] {
        &self.labels
    }

    #[inline]
    pub fn label(&self, index: usize) -> Label {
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
    pub fn into_labels(self) -> Vec<Label> {
        self.labels
    }
}
