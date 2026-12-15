use super::{Effects, Register, RegisterInput, RegisterValues, generated::registers::LENGTHS};
use super::{
    Storage,
    ranges::{Access, Coverage, RegisterAccess, Selection, VectorLengths},
};
use crate::Runs;
use crate::aarch64::{Operand, PredicateSlice, Predication, RegisterClass};

pub(super) const MIN_PL: u32 = LENGTHS[0];
const MAX_PL: u32 = LENGTHS[LENGTHS.len() - 1];
type Plane = [u64; (MAX_PL as usize).div_ceil(64)];






pub(super) enum Predicate {
    Mask { set: Plane, clear: Plane },
    Counter { min: u32, max: u32 },
}

/// Merge equal PN source ranges while walking each supported VL in bit order.
#[derive(Default)]
pub(super) struct CounterLanes([u16; LENGTHS.len()]);

impl CounterLanes {
    pub(super) fn next(
        &mut self,
        predicate: &Predicate,
        member: u8,
        step: u32,
        active: bool,
    ) -> Option<(VectorLengths, Access, Runs)> {
        let mut next: Option<(bool, Runs)> = None;
        let mut lengths = 0;
        for (i, vl) in LENGTHS.into_iter().enumerate() {
            let first = u32::from(self.0[i]);
            if first >= vl / step {
                continue;
            }
            let Some(part) = predicate
                .at_length(vl)
                .selected(vl, member, step, 1, active, first)
            else {
                self.0[i] = (vl / step) as u16;
                continue;
            };
            if next.is_none_or(|(_, r)| part.1.first < r.first) {
                next = Some(part);
                lengths = 0;
            }
            if next == Some(part) {
                lengths |= 1 << i;
            }
        }
        let (certain, r) = next?;
        let end = r.first + (r.count - 1) * r.stride + r.size;
        for (i, first) in self.0.iter_mut().enumerate() {
            if lengths & (1 << i) != 0 {
                *first = end as u16;
            }
        }
        let unit = 8 * step;
        Some((
            VectorLengths(lengths),
            if certain {
                Access::Read
            } else {
                Access::ConditionalRead
            },
            Runs {
                first: r.first * unit,
                size: r.size * unit,
                stride: r.stride * unit,
                count: r.count,
            },
        ))
    }
}

impl Predicate {
    fn grouped(&self, elements: u32, lanes: u32) -> Self {
        let mut set = Plane::default();
        let mut clear = set;
        for g in 0..elements / lanes {
            let mut active = Some(false);
            for j in g * lanes..(g + 1) * lanes {
                active = choose(self.state(j), Some(true), active);
                if active == Some(true) {
                    break;
                }
            }
            if let Some(v) = active {
                let plane = if v { &mut set } else { &mut clear };
                plane[g as usize / 64] |= 1 << (g % 64);
            }
        }
        Self::Mask { set, clear }
    }

    pub(super) fn vector(
        &self,
        register: Register,
        vl: Option<u32>,
        step: u32,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        self.vector_bits(register, vl, step, true, false, emit);
    }

    pub(super) fn pair(
        &self,
        register: Register,
        vl: Option<u32>,
        step: u32,
        left: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        self.pairwise(left)
            .vector_bits(register, vl, step, true, left, emit);
    }

    pub(super) fn vector_bits(
        &self,
        register: Register,
        vl: Option<u32>,
        step: u32,
        active: bool,
        even: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let unit = step * 8;
        let mut first = 0;
        let storage = Storage::Register(register);
        while let Some((certain, bits)) =
            self.selected(vl.unwrap_or(MIN_PL), 0, step, unit, active, first)
        {
            first = (bits.first + bits.stride * (bits.count - 1) + bits.size) / unit;
            emit(RegisterAccess {
                storage,
                access: if certain {
                    Access::Read
                } else {
                    Access::ConditionalRead
                },
                bits: Some(Selection::Fixed(bits)),
                lengths: VectorLengths::current(vl),
            });
        }
        if vl.is_none() {
            let lengths = VectorLengths::above(MIN_PL);
            if even {
                for (offset, access) in [(0, Access::Read), (unit, Access::ConditionalRead)] {
                    emit(RegisterAccess {
                        storage,
                        access,
                        bits: Some(Selection::Elements {
                            first: MIN_PL * 8 + offset,
                            size: unit,
                            stride: 2 * unit,
                        }),
                        lengths,
                    });
                }
            } else {
                emit(RegisterAccess {
                    storage,
                    access: Access::ConditionalRead,
                    bits: Some(Selection::VectorTail { first: MIN_PL * 8 }),
                    lengths,
                });
            }
        }
    }

    pub(super) fn state(&self, lane: u32) -> Option<bool> {
        let Self::Mask { set, clear } = self else {
            unreachable!()
        };
        let j = (lane / 64) as usize;
        let b = 1 << (lane % 64);
        ((set[j] | clear[j]) & b != 0).then_some(set[j] & b != 0)
    }
    pub(super) fn after_first(&self) -> Self {
        let Self::Mask { mut set, mut clear } = *self else {
            unreachable!()
        };
        set[0] &= !1;
        clear[0] |= 1;
        Self::Mask { set, clear }
    }
    fn pairwise(&self, left: bool) -> Self {
        let Self::Mask { set, clear } = self else {
            unreachable!()
        };
        const EVEN: u64 = u64::MAX / 3;
        if left {
            // Even outputs always consume their old value. Odd inputs also supply the even result.
            let left = |yes: u64, no: u64| EVEN | ((yes & EVEN) << 1) | (no & !EVEN);
            Self::Mask {
                set: core::array::from_fn(|i| left(set[i], clear[i])),
                clear: core::array::from_fn(|i| !left(!clear[i], !set[i])),
            }
        } else {
            let right = |bits: u64| (bits & !EVEN) | ((bits & !EVEN) >> 1);
            Self::Mask {
                set: set.map(right),
                clear: clear.map(right),
            }
        }
    }

    pub(super) fn has_values(&self) -> bool {
        match self {
            Self::Mask { set, clear } => set.iter().chain(clear).any(|&v| v != 0),
            Self::Counter { .. } => true,
        }
    }

    pub(super) fn governing(vl: Option<u32>, stride: u32) -> Option<Selection> {
        if stride == 1 {
            return None;
        }
        Some(match vl {
            Some(n) => Selection::Fixed(Runs {
                first: 0,
                size: 1,
                stride,
                count: n / stride,
            }),
            None => Selection::PredicateBits { first: 0, stride },
        })
    }

    pub(super) fn possible(&self, lane: u32) -> bool {
        let Self::Mask { clear, .. } = self else {
            unreachable!()
        };
        clear[lane as usize / 64] & (1 << (lane % 64)) == 0
    }

    pub(super) fn mask(
        values: &impl RegisterValues,
        register: Register,
        vl: u32,
        step: u32,
        first: u32,
    ) -> Self {
        // Both arms use the same predicate. Ask once per controlling bit, including unknowns.
        let mut set = Plane::default();
        let mut clear = set;
        for lane in first / step..vl / step {
            let bit = lane * step;
            if let Some(v) = values.read(RegisterInput::Predicate { register, bit }) {
                let plane = if v & 1 != 0 { &mut set } else { &mut clear };
                plane[lane as usize / 64] |= 1 << (lane % 64);
            }
        }
        Self::Mask { set, clear }
    }

    pub(super) fn counter(
        values: &impl RegisterValues,
        register: Register,
        vl: Option<u32>,
        data: bool,
    ) -> Self {
        let mut min = 0;
        let mut max = 0;
        for bit in (0..=(vl.unwrap_or(MAX_PL) * 4).ilog2()).chain([15]) {
            if bit == 4 && (!data || max == 0) {
                break;
            }
            match values
                .read(RegisterInput::Predicate { register, bit })
                .map(|v| v & 1)
            {
                Some(0) => continue,
                Some(_) => min |= 1 << bit,
                None => (),
            }
            max |= 1 << bit;
        }
        Self::Counter { min, max }
    }

    // The count field ends at floor(log2(4 * PL)); bit 15 is always the inversion bit.
    fn at_length(&self, vl: u32) -> Self {
        let Self::Counter { min, max } = self else {
            unreachable!()
        };
        let mask = 0x8000 | (vl * 8 - 1);
        Self::Counter {
            min: min & mask,
            max: max & mask,
        }
    }

    pub(super) fn activity(&self, vl: u32, count: u32, step: u32) -> Option<bool> {
        match self {
            Self::Counter { .. } => self.at_length(vl).any(vl * count, step),
            Self::Mask { .. } => self.any(vl, step),
        }
    }

    fn nonempty_tag(&self) -> Option<bool> {
        match *self {
            Self::Counter { min, max } if min & 15 != 0 || max & 15 == 0 => Some(min & 15 != 0),
            _ => None,
        }
    }

    pub(super) fn counter_read(
        register: Register,
        mask: Option<&Self>,
        vl: Option<u32>,
        index: u32,
    ) -> Option<RegisterAccess> {
        let access = match mask.and_then(Self::nonempty_tag) {
            Some(false) if index != 0 => return None,
            None if index != 0 => Access::ConditionalRead,
            _ => Access::Read,
        };
        let bits = match index {
            0 => Selection::Fixed(Runs {
                first: 0,
                size: 4,
                count: 1,
                stride: 0,
            }),
            1 => match vl {
                Some(n) => Selection::Fixed(Runs {
                    first: 4,
                    size: (n * 4).ilog2() - 3,
                    stride: 0,
                    count: 1,
                }),
                None => Selection::CounterCount,
            },
            2 => Selection::Fixed(Runs {
                first: 15,
                size: 1,
                count: 1,
                stride: 0,
            }),
            _ => return None,
        };
        Some(RegisterAccess {
            lengths: VectorLengths::current(vl),
            storage: Storage::Register(register),
            access,
            bits: Some(bits),
        })
    }

    // A fixed tag and inversion select a prefix or suffix. Its endpoints suffice
    // for both lane coverage and the existence of any active address.
    fn counters(min: u32, max: u32, mut visit: impl FnMut(u32, u32, bool)) {
        if min & 15 == 0 {
            visit(1, 0, false);
        }
        for spacing in [1u32, 2, 4, 8] {
            if min & (spacing - 1) != 0 {
                break;
            }
            if max & spacing == 0 {
                continue;
            }
            let mask = 0x7fff & !(2 * spacing - 1);
            for invert in (min >> 15)..=(max >> 15) {
                visit(spacing, (min & mask) / 2, invert != 0);
                if (min ^ max) & mask != 0 {
                    visit(spacing, (max & mask) / 2, invert != 0);
                }
            }
        }
    }

    fn counter_bits(min: u32, max: u32, base: u32, step: u32) -> (u64, u64) {
        let mut set = u64::MAX;
        let mut clear = u64::MAX;
        Self::counters(min, max, |spacing, end, invert| {
            let stride = (spacing / step).max(1);
            let positions = u64::MAX / ((1 << stride) - 1);
            let count = end.saturating_sub(base).div_ceil(step);
            let mask = !u64::MAX.checked_shl(count).unwrap_or(0);
            let active = positions & if invert { !mask } else { mask };
            set &= active;
            clear &= !active;
        });
        (set, clear)
    }

    pub(super) fn any(&self, vl: u32, step: u32) -> Option<bool> {
        match self {
            Self::Mask { set, clear } => {
                if set.iter().any(|&v| v != 0) {
                    return Some(true);
                }
                (clear.iter().map(|v| v.count_ones()).sum::<u32>() == vl / step).then_some(false)
            }
            Self::Counter { min, max } => {
                let mut any = false;
                let mut all = true;
                Self::counters(*min, *max, |spacing, end, invert| {
                    let active = if invert {
                        end <= vl - spacing.max(step)
                    } else {
                        end != 0
                    };
                    any |= active;
                    all &= active;
                });
                (any == all).then_some(all)
            }
        }
    }

    pub(super) fn inactive(&self, vl: u32, step: u32) -> Option<bool> {
        let Self::Mask { set, clear } = self else {
            unreachable!()
        };
        if clear.iter().any(|&x| x != 0) {
            return Some(true);
        }
        (set.iter().map(|x| x.count_ones()).sum::<u32>() == vl / step).then_some(false)
    }

    fn block(&self, vl: u32, member: u8, element: u32, block: u32) -> (u64, u64) {
        match self {
            Self::Mask { set, clear } => (set[block as usize], clear[block as usize]),
            Self::Counter { min, max } => Self::counter_bits(
                *min,
                *max,
                u32::from(member) * vl + block * 64 * element,
                element,
            ),
        }
    }

    pub(super) fn active_lanes(
        &self,
        vl: u32,
        member: u8,
        element: u32,
    ) -> impl Iterator<Item = (Access, Runs)> {
        let n = vl / element;
        Coverage::sequence((0..n.div_ceil(128)).map(move |i| {
            let mut chunk = Coverage::default();
            for block in 2 * i..(2 * i + 2).min(n.div_ceil(64)) {
                let (set, clear) = self.block(vl, member, element, block);
                let valid = u64::MAX >> (64 - (n - block * 64).min(64));
                let lanes = Coverage::all((valid & set).into())
                    .together(Coverage::all((valid & !clear).into()).when(None));
                chunk = chunk.together(lanes.shifted((block & 1) * 64));
            }
            chunk
        }))
    }

    pub(super) fn selected(
        &self,
        vl: u32,
        member: u8,
        element: u32,
        unit: u32,
        active: bool,
        first: u32,
    ) -> Option<(bool, Runs)> {
        let n = vl / element;
        for block in first / 64..n.div_ceil(64) {
            let start = block * 64;
            let (yes, no) = self.block(vl, member, element, block);
            let (take, skip) = if active { (yes, no) } else { (no, yes) };
            let remaining = (u64::MAX >> (64 - (n - start).min(64)))
                & (u64::MAX << first.saturating_sub(start));
            let possible = remaining & !skip;
            if possible == 0 {
                continue;
            }
            let certain = possible.isolate_lowest_one() & take != 0;
            let other = if certain {
                possible & !take
            } else {
                possible & take
            };
            let chunk = possible & other.isolate_lowest_one().wrapping_sub(1);
            let r = Runs::from_mask(chunk.into()).next()?;
            return Some((
                certain,
                Runs {
                    first: (r.first + start) * unit,
                    size: r.size * unit,
                    stride: r.stride * unit,
                    count: r.count,
                },
            ));
        }
        None
    }
}
