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
        fn interval(bits: &mut u128) -> Option<(u32, u32)> {
            if *bits == 0 {
                return None;
            }
            let first = bits.trailing_zeros();
            let size = (*bits >> first).trailing_ones();
            *bits ^= (u128::MAX >> (128 - size)) << first;
            Some((first, size))
        }
        core::iter::from_fn(move || {
            let (first, size) = interval(&mut bits)?;
            let mut run = Self {
                first,
                size,
                stride: 0,
                count: 1,
            };
            let mut tail = bits;
            while let Some((pos, width)) = interval(&mut tail) {
                if width != size {
                    break;
                }
                if run.count == 1 {
                    run.stride = pos - first;
                } else if pos != first + run.count * run.stride {
                    break;
                }
                run.count += 1;
                bits = tail;
            }
            Some(run)
        })
    }
}
