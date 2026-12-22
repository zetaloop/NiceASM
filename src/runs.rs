use core::ops::Range;

/// Equally spaced bit intervals, numbered from the least significant bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Runs {
    pub first: u32,
    pub size: u32,
    pub stride: u32,
    pub count: u32,
}

impl Runs {
    /// Expands the pattern in order. Each interval must fit in `u32`.
    pub fn ranges(self) -> impl ExactSizeIterator<Item = Range<u32>> + DoubleEndedIterator {
        (0..self.count).map(move |i| {
            let start = self.first.strict_add(i.strict_mul(self.stride));
            start..start.strict_add(self.size)
        })
    }

    /// Groups selected bits into equally spaced intervals of equal width.
    pub fn from_mask(mut bits: u128) -> impl Iterator<Item = Self> {
        Self::group(core::iter::from_fn(move || {
            let (range, rest) = Self::split_mask(bits)?;
            bits = rest;
            Some(range)
        }))
    }

    pub(crate) fn split_mask(bits: u128) -> Option<(Range<u32>, u128)> {
        if bits == 0 {
            return None;
        }
        // Fill the trailing zeros so the carry skips the first run of ones.
        let end = (bits | (bits - 1)).wrapping_add(1);
        Some((bits.trailing_zeros()..end.trailing_zeros(), bits & end))
    }

    pub(crate) fn group(intervals: impl Iterator<Item = Range<u32>>) -> impl Iterator<Item = Self> {
        let mut intervals = intervals.peekable();
        core::iter::from_fn(move || {
            let r = intervals.next()?;
            let mut run = Self {
                first: r.start,
                size: r.end - r.start,
                stride: 0,
                count: 1,
            };
            let mut last = r.start;
            while let Some(next) = intervals.next_if(|s| {
                s.end - s.start == run.size && (run.count == 1 || s.start - last == run.stride)
            }) {
                run.stride = next.start - last;
                last = next.start;
                run.count += 1;
            }
            Some(run)
        })
    }
}
