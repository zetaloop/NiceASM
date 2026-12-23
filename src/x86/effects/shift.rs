use super::{
    Access, Cached, Effects, Extent, Register, RegisterAccess, RegisterBits, RegisterInput,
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

pub(crate) struct Form {
    pub direction: Direction,
    pub count: Count,
    pub unit: u8,
    pub lanes: u8,
    pub data: u8,
    pub fill: Option<u8>,
}

pub(super) struct Reads {
    form: Form,
    inputs: [Register; 3],
    merge: Register,
    unknown_mask: bool,
    variable: bool,
    distance: Option<u8>,
    old: u64,
    pending: u64,
    group: u64,
    amount: Option<u8>,
    slot: usize,
    required: u64,
    conditional: u64,
}

impl Effects<'_> {
    #[inline(never)]
    pub(super) fn shift(
        &self,
        cache: &mut Cached,
        read: Option<&dyn Fn(RegisterInput) -> Option<u64>>,
    ) -> Option<RegisterAccess> {
        if let Cached::Shift(state) = cache {
            return state.next(read);
        }
        let i = self.instruction;
        let form = generated::effects::shift(i.code());
        let unit = form.unit;
        let dest = i.registers[0];
        let data = i.registers[usize::from(form.data)];
        let all = u64::MAX >> (64 - form.lanes);
        if form.count == Count::Immediate && form.fill.is_none() && !i.has_mask() {
            let amount = form.amount(i.values[0]);
            if data == Register::INVALID || amount == unit {
                return None;
            }
            let mut bits = RegisterBits::masked((unit - amount).into(), all)?;
            bits.stride = unit.into();
            if form.direction != Direction::Left {
                bits.first = amount.into();
            }
            *cache = Cached::Empty;
            return Some(RegisterAccess {
                register: data,
                access: Access::Read,
                bits: Some(bits),
            });
        }
        let fill = form
            .fill
            .map_or(Register::INVALID, |n| i.registers[usize::from(n)]);
        let counter = i.registers[usize::from(form.fill.unwrap_or(form.data)) + 1];
        let active = match cache {
            Cached::Selection(s) => *s,
            _ => Extent::Predicated(form.lanes).selection(i, self.status_register(), read),
        };
        let merge = if i.zeroing() { Register::INVALID } else { dest };
        let possible = active.selected | active.unknown;
        let mut pending = if data == Register::INVALID {
            0
        } else {
            possible
        };
        let mut old = if merge == dest {
            all & !active.selected
        } else {
            0
        };
        let unknown_mask = active.unknown != 0;
        let mut inputs = [data, fill, counter];
        let mut shared = None;
        if form.count == Count::Shared && counter != Register::INVALID && possible != 0 {
            // Every nonempty mask uses the same 64 bits. An empty mask can still
            // read those bits through the merging destination.
            let root = counter.enclosing(self.env.code);
            let tied = root == merge.enclosing(self.env.code);
            let mask = (1 << (64 / unit)) - 1;
            if tied {
                old &= !mask;
            }
            if root == data.enclosing(self.env.code) {
                pending &= !mask;
            }
            shared = Some(RegisterAccess {
                register: counter,
                access: if unknown_mask && !tied {
                    Access::ConditionalRead
                } else {
                    Access::Read
                },
                bits: Some(RegisterBits::range(0..64)),
            });
            inputs[2] = Register::INVALID;
        }
        if inputs.contains(&dest) {
            old &= !pending;
        }
        let counts = read.filter(|_| pending != 0 && counter != Register::INVALID);
        let variable = form.count == Count::Variable
            && counts.is_some()
            && if form.fill.is_some() {
                data != fill
            } else {
                data != counter
            };
        let distance = match form.count {
            Count::Immediate => Some(form.amount(i.values[0])),
            Count::Shared => counts.and_then(|f| form.distance(f, counter, 0, 8)),
            Count::Variable if variable => {
                form.distance(counts?, counter, pending.trailing_zeros(), unit / 8)
            }
            Count::Variable => None,
        };
        let mut state = Reads {
            form,
            inputs,
            merge,
            unknown_mask,
            variable,
            distance,
            old,
            pending,
            group: 0,
            amount: None,
            slot: inputs.len(),
            required: 0,
            conditional: 0,
        };
        let result = shared.or_else(|| state.next(read));
        *cache = Cached::Shift(state);
        result
    }
}

impl Form {
    fn amount(&self, value: u64) -> u8 {
        if self.fill.is_some() {
            value as u8 & (self.unit - 1)
        } else {
            let max = self.unit - u8::from(self.direction == Direction::Signed);
            value.min(max.into()) as u8
        }
    }

    fn distance(
        &self,
        read: &dyn Fn(RegisterInput) -> Option<u64>,
        register: Register,
        index: u32,
        bytes: u8,
    ) -> Option<u8> {
        let value = read(RegisterInput::VectorElement {
            register,
            index: index as usize,
            bytes,
        })?;
        let value = value & (u64::MAX >> (64 - 8 * bytes));
        Some(self.amount(value))
    }
}

impl Reads {
    fn source(&self, register: Register, amount: u8) -> u64 {
        let full = u64::MAX >> (64 - self.form.unit);
        let retained = match self.form.direction {
            Direction::Left => full.checked_shr(amount.into()).unwrap_or(0),
            _ => full.checked_shl(amount.into()).unwrap_or(0) & full,
        };
        let mut bits = 0;
        if register == self.inputs[0] {
            bits |= retained;
        }
        if register == self.inputs[1] {
            bits |= full ^ retained;
        }
        if register == self.inputs[2] {
            bits |= if self.form.fill.is_some() {
                u64::from(self.form.unit - 1)
            } else {
                full
            };
        }
        bits
    }

    fn next(
        &mut self,
        read: Option<&dyn Fn(RegisterInput) -> Option<u64>>,
    ) -> Option<RegisterAccess> {
        let unit = u16::from(self.form.unit);
        if self.old != 0 {
            return Some(RegisterAccess {
                register: self.merge,
                access: if self.unknown_mask {
                    Access::ConditionalRead
                } else {
                    Access::Read
                },
                bits: RegisterBits::masked(unit, core::mem::take(&mut self.old)),
            });
        }
        loop {
            let (remaining, access) = if self.required != 0 {
                (&mut self.required, Access::Read)
            } else {
                (&mut self.conditional, Access::ConditionalRead)
            };
            if *remaining != 0 {
                let start = remaining.trailing_zeros();
                let size = (*remaining >> start).trailing_ones();
                *remaining &= !(u64::MAX >> (64 - size) << start);
                let mut bits = RegisterBits::masked(size as u16, self.group)?;
                bits.first = start as u16;
                bits.stride = unit;
                return Some(RegisterAccess {
                    register: self.inputs[self.slot - 1],
                    access,
                    bits: Some(bits),
                });
            }
            if self.slot == self.inputs.len() {
                if self.pending == 0 {
                    return None;
                }
                self.slot = 0;
                self.group = self.pending;
                self.amount = self.distance;
                if self.variable {
                    let mut later = self.pending & (self.pending - 1);
                    while later != 0 {
                        self.distance = self.form.distance(
                            read?,
                            self.inputs[2],
                            later.trailing_zeros(),
                            self.form.unit / 8,
                        );
                        if self.distance != self.amount {
                            self.group &= !later;
                            break;
                        }
                        later &= later - 1;
                    }
                }
                self.pending &= !self.group;
            }
            let slot = self.slot;
            self.slot += 1;
            let reg = self.inputs[slot];
            if reg == Register::INVALID || self.inputs[..slot].contains(&reg) {
                continue;
            }
            // Across all distances, each input loses or gains a contiguous slice.
            // Combine aliases before intersecting the two extremes.
            let low = self.source(reg, self.amount.unwrap_or(0));
            let high = self
                .amount
                .map_or_else(|| self.source(reg, self.form.amount(u64::MAX)), |_| low);
            self.required = low & high;
            self.conditional = low ^ high;
            if self.unknown_mask {
                if self.merge == reg {
                    self.conditional = (u64::MAX >> (64 - unit)) & !self.required;
                } else {
                    self.conditional |= self.required;
                    self.required = 0;
                }
            }
        }
    }
}
