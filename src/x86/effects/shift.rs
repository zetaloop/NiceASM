use super::{
    Access, AddressInput, Cached, Effects, Extent, Register, RegisterAccess, RegisterBits,
};
use crate::x86::generated;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Direction {
    Left,
    Right,
    Signed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Count {
    Immediate,
    Shared,
    Variable,
}

pub(super) struct Reads {
    data: Register,
    counter: Register,
    dest: Register,
    direction: Direction,
    unit: u8,
    unknown_mask: bool,
    tied: bool,
    conditional_count: bool,
    variable: bool,
    distance: Option<u8>,
    control: u64,
    old: u64,
    pending: u64,
    remainder: Option<RegisterAccess>,
}

impl Effects<'_> {
    #[inline(never)]
    pub(super) fn shift(
        &self,
        cache: &mut Cached,
        read: Option<&dyn Fn(AddressInput) -> Option<u64>>,
    ) -> Option<RegisterAccess> {
        if let Cached::Shift(state) = cache {
            return state.next(read);
        }
        let i = self.instruction;
        let (direction, kind, unit, lanes, slot) = generated::effects::shift(i.code());
        let dest = i.registers[0];
        let data = i.registers[slot];
        let counter = i.registers[slot + 1];
        let active = match cache {
            Cached::Selection(s) => *s,
            _ => Extent::Predicated(lanes).selection(i, self.status_register(), read),
        };
        let merge = !i.modifiers().zeroing;
        let possible = active.selected | active.unknown;
        let mut pending = if data == Register::INVALID {
            0
        } else {
            possible
        };
        let mut old = if merge {
            (u64::MAX >> (64 - lanes)) & !active.selected
        } else {
            0
        };
        // A shared count is read whenever any lane is active. If it aliases the
        // merging destination, an empty mask reads those same bits as old data.
        let control = if counter == Register::INVALID || possible == 0 {
            0
        } else if kind == Count::Shared {
            (1 << (64 / unit)) - 1
        } else {
            possible
        };
        let root = counter.enclosing(self.mode.code);
        if root == data.enclosing(self.mode.code) {
            pending &= !control;
        }
        let tied_count = root == dest.enclosing(self.mode.code);
        if tied_count {
            old &= !control;
        }
        if data == dest {
            old &= !pending;
        }
        let counts = read.filter(|_| pending != 0 && control != 0);
        let variable = kind == Count::Variable && counts.is_some();
        let distance = match kind {
            Count::Immediate => Some(i.values[0] as u8),
            Count::Shared => counts.and_then(|f| distance(f, counter, 0, 8, unit)),
            Count::Variable => {
                counts.and_then(|f| distance(f, counter, pending.trailing_zeros(), unit / 8, unit))
            }
        };
        let mut state = Reads {
            data,
            counter,
            dest,
            direction,
            unit,
            unknown_mask: active.unknown != 0,
            tied: merge && data == dest,
            conditional_count: active.unknown != 0 && !(merge && tied_count),
            variable,
            distance,
            control,
            old,
            pending,
            remainder: None,
        };
        let result = state.next(read);
        *cache = Cached::Shift(state);
        result
    }
}

fn distance(
    read: &dyn Fn(AddressInput) -> Option<u64>,
    register: Register,
    index: u32,
    bytes: u8,
    unit: u8,
) -> Option<u8> {
    let value = read(AddressInput::VectorElement {
        register,
        index: index as usize,
        bytes,
    })?;
    Some((value & (u64::MAX >> (64 - 8 * bytes))).min(unit.into()) as u8)
}

impl Reads {
    fn next(
        &mut self,
        read: Option<&dyn Fn(AddressInput) -> Option<u64>>,
    ) -> Option<RegisterAccess> {
        if let Some(r) = self.remainder.take() {
            return Some(r);
        }
        let unit = u16::from(self.unit);
        let access = |register, mask, conditional| {
            Some(RegisterAccess {
                register,
                access: if conditional {
                    Access::ConditionalRead
                } else {
                    Access::Read
                },
                bits: Some(RegisterBits::masked(unit, mask)?),
            })
        };
        if self.control != 0 {
            let mask = core::mem::take(&mut self.control);
            return access(self.counter, mask, self.conditional_count);
        }
        if self.old != 0 {
            return access(self.dest, core::mem::take(&mut self.old), self.unknown_mask);
        }
        while self.pending != 0 {
            let mut mask = self.pending;
            let count = self.distance;
            if self.variable {
                let mut later = mask & (mask - 1);
                while later != 0 {
                    self.distance = distance(
                        read?,
                        self.counter,
                        later.trailing_zeros(),
                        self.unit / 8,
                        self.unit,
                    );
                    if self.distance != count {
                        mask &= !later;
                        break;
                    }
                    later &= later - 1;
                }
            }
            self.pending &= !mask;
            let sign = u16::from(self.direction == Direction::Signed);
            let retained = count.map(|n| unit - u16::from(n).min(unit - sign));
            let certain = if self.unknown_mask && !self.tied {
                0
            } else {
                retained.unwrap_or(sign)
            };
            let possible = if self.unknown_mask && self.tied {
                unit
            } else {
                retained.unwrap_or(unit)
            };
            let range = |start, end, access| {
                let mut bits = RegisterBits::masked(end - start, mask)?;
                bits.first = if self.direction == Direction::Left {
                    start
                } else {
                    unit - end
                };
                bits.stride = unit;
                Some(RegisterAccess {
                    register: self.data,
                    access,
                    bits: Some(bits),
                })
            };
            if certain < possible {
                self.remainder = range(certain, possible, Access::ConditionalRead);
            }
            if certain != 0 {
                return range(0, certain, Access::Read);
            }
            if let Some(r) = self.remainder.take() {
                return Some(r);
            }
        }
        None
    }
}
