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
            if bits == 0 {
                return None;
            }
            let first = bits.trailing_zeros();
            let size = (bits >> first).trailing_ones();
            bits ^= (u128::MAX >> (128 - size)) << first;
            Some(first..first + size)
        }))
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
