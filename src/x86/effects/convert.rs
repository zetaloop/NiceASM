use super::{
    Access, AddressInput, Cached, Effects, Extent, Register, RegisterAccess, RegisterBits,
    Selection,
};
use crate::x86::generated;

#[derive(Clone, Copy)]
pub(crate) enum Conversion {
    Single,
    Truncate,
    Extract,
    Unpack,
    Pair,
    BiasBF8,
    BiasHF8,
}

#[derive(Clone, Copy)]
struct Input {
    first: u16,
    width: u8,
    stride: u8,
    start: u8,
    count: u8,
}

impl Input {
    fn packed(width: u8, count: u8) -> Self {
        Self {
            first: 0,
            width,
            stride: width,
            start: 0,
            count,
        }
    }

    fn bits(&self, mask: u64) -> Option<RegisterBits> {
        let lanes = (mask >> self.start) & (u64::MAX >> (64 - self.count));
        let mut bits = RegisterBits::masked(self.width.into(), lanes)?;
        bits.first = self.first;
        bits.stride = self.stride.into();
        Some(bits)
    }

    // Between two field boundaries every bit is governed by the same mask bit.
    fn control(&self, pos: u16, end: &mut u16) -> u64 {
        let first = self.first;
        if pos < first {
            *end = (*end).min(first);
            return 0;
        }
        let stride = u16::from(self.stride);
        let lane = (pos - first) / stride;
        if lane >= self.count.into() {
            return 0;
        }
        let start = first + lane * stride;
        let stop = start + u16::from(self.width);
        if pos < stop {
            *end = (*end).min(stop);
            1 << (lane + u16::from(self.start))
        } else {
            *end = (*end).min(start + stride);
            0
        }
    }
}

pub(super) struct Reads {
    fields: [Input; 3],
    roots: [Register; 3],
    selection: Selection,
    slot: usize,
    pos: u16,
}

impl Effects<'_> {
    #[inline(never)]
    pub(super) fn convert(
        &self,
        from: u8,
        to: u8,
        kind: Conversion,
        cache: &mut Cached,
        read: Option<&dyn Fn(AddressInput) -> Option<u64>>,
    ) -> Option<RegisterAccess> {
        if let Cached::Convert(state) = cache {
            return state.next();
        }
        let i = self.instruction;
        let count = generated::effects::mask_width(i.code()) as u8;
        let selection = match cache {
            Cached::Selection(s) => *s,
            _ => Extent::Predicated(count).selection(i, self.status_register(), read),
        };
        let mut roots = core::array::from_fn(|j| i.registers[j].enclosing(self.mode.code));
        if i.modifiers().zeroing || selection.selected == u64::MAX >> (64 - count) {
            roots[0] = Register::INVALID;
        }
        let mut data = Input::packed(from, count);
        let mut first = data;
        match kind {
            Conversion::Single => {}
            Conversion::Truncate => first.width = to,
            Conversion::Extract => {
                let block = u16::from(to) * u16::from(count);
                let width = i.registers[1].bit_size(self.mode.code)?;
                first.first = (i.values[0] as u16).wrapping_mul(block) & (width - 1);
            }
            Conversion::Unpack => {
                // ACE 9.9 conditions the start so that the entire group fits.
                let imm = i.values[0] as u8;
                let size = ((imm >> 2) & 7).max(2);
                let group = (imm & 3).min(8 / size - 1);
                first = Input::packed(size, count);
                first.first = u16::from(group * size) * u16::from(count);
            }
            Conversion::Pair => {
                data.count = count / 2;
                first.count = data.count;
                first.start = data.count;
            }
            Conversion::BiasBF8 | Conversion::BiasHF8 => {
                // ACE 16: the bias covers the discarded fraction bits.
                let bf = matches!(kind, Conversion::BiasBF8);
                first.first = u16::from(from == 16 && !bf);
                first.width = if from == 16 { 10 } else { 23 } - if bf { 2 } else { 3 };
            }
        }
        let mut state = Reads {
            fields: [Input::packed(to, count), first, data],
            roots,
            selection,
            slot: 0,
            pos: 0,
        };
        let result = state.next();
        *cache = Cached::Convert(state);
        result
    }
}

impl Reads {
    fn next(&mut self) -> Option<RegisterAccess> {
        let active = self.selection.selected;
        let unknown = self.selection.unknown;
        while let Some(field) = self.fields.get(self.slot) {
            let slot = self.slot;
            let register = self.roots[slot];
            if register == Register::INVALID || self.roots[..slot].contains(&register) {
                self.slot += 1;
                continue;
            }
            if !self.roots[slot + 1..self.fields.len()].contains(&register) {
                self.slot += 1;
                let mask = if slot == 0 { !active } else { active | unknown };
                if let Some(bits) = field.bits(mask) {
                    return Some(RegisterAccess {
                        register,
                        access: if unknown == 0 {
                            Access::Read
                        } else {
                            Access::ConditionalRead
                        },
                        bits: Some(bits),
                    });
                }
                continue;
            }
            if let Some(access) = self.overlapping(register) {
                return Some(access);
            }
            self.pos = 0;
            self.slot += 1;
        }
        None
    }

    fn overlapping(&mut self, register: Register) -> Option<RegisterAccess> {
        let active = self.selection.selected;
        let unknown = self.selection.unknown;
        let mut access = Access::None;
        let mut start = self.pos;
        loop {
            let mut end = u16::MAX;
            let mut old = 0;
            let mut source = 0;
            for (index, input) in self.fields.iter().enumerate() {
                if self.roots[index] == register {
                    let bit = input.control(self.pos, &mut end);
                    if index == 0 {
                        old = bit;
                    } else {
                        source |= bit;
                    }
                }
            }
            if end == u16::MAX {
                break;
            }
            // A source and old destination controlled by the same bit cover both outcomes.
            let next = if source & (active | old) != 0 || old & !(active | unknown) != 0 {
                Access::Read
            } else if (source | old) & unknown != 0 {
                Access::ConditionalRead
            } else {
                Access::None
            };
            if access == Access::None {
                start = self.pos;
                access = next;
            } else if next != access {
                break;
            }
            self.pos = end;
        }
        (access != Access::None).then(|| RegisterAccess {
            register,
            access,
            bits: Some(RegisterBits::range(start..self.pos)),
        })
    }
}
