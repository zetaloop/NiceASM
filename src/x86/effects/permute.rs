use super::{
    Access, AddressInput, Cached, Effects, Extent, Permutation, Register, RegisterAccess,
    RegisterBits,
};
use crate::x86::generated;

#[derive(Clone, Copy, Default)]
struct Lanes {
    certain: u64,
    possible: u64,
}

impl Lanes {
    fn mask(self, access: Access) -> u64 {
        if access == Access::Read {
            self.certain
        } else {
            self.possible & !self.certain
        }
    }
}

pub(super) struct Tables {
    registers: [Register; 3],
    elements: [Lanes; 3],
    indices: Lanes,
    unit: u16,
    index_bits: u16,
}

impl Effects<'_> {
    #[inline(never)]
    pub(super) fn permute(
        &self,
        part: Permutation,
        access: Access,
        cache: &mut Cached,
        read: Option<&dyn Fn(AddressInput) -> Option<u64>>,
    ) -> Option<RegisterAccess> {
        if let Cached::Tables(tables) = cache {
            return tables.access(part, access);
        }
        let i = self.instruction;
        let (unit, count, index, dual) = generated::effects::permutation(i.code());
        let active = Extent::Predicated(count).selection(i, self.status_register(), read);
        // Put the index first, so aliases can share its partial-element reads.
        let registers = [i.registers[index], i.registers[1 - index], i.registers[2]];
        let dest = index;
        let all = u64::MAX >> (64 - count);
        let merge = !i.modifiers().zeroing;
        let mut elements = [Lanes::default(); 3];
        let mut indices = Lanes {
            certain: active.selected,
            possible: active.selected | active.unknown,
        };
        if merge {
            elements[dest] = Lanes {
                certain: all & !indices.possible,
                possible: all & !indices.certain,
            };
            if registers[0] == registers[dest] {
                indices.certain |= active.unknown;
            }
        }
        let mut pending = active.selected | active.unknown;
        let first = if dual { 1 } else { 2 };
        if dual || registers[2] != Register::INVALID {
            while pending != 0 {
                let lane = pending.trailing_zeros();
                pending &= pending - 1;
                let value = read.and_then(|read| {
                    read(AddressInput::VectorElement {
                        register: registers[0],
                        index: lane as usize,
                        bytes: unit / 8,
                    })
                });
                let Some(value) = value else {
                    for table in &mut elements[first..] {
                        table.possible = all;
                    }
                    if read.is_none() {
                        break;
                    }
                    continue;
                };
                let slot = if dual && value & u64::from(count) == 0 {
                    1
                } else {
                    2
                };
                let bit = 1 << (value & u64::from(count - 1));
                elements[slot].possible |= bit;
                // If this lane is masked off, it reads that same element as the old result.
                if active.selected & (1 << lane) != 0
                    || (merge && registers[slot] == registers[dest] && bit == 1 << lane)
                {
                    elements[slot].certain |= bit;
                }
            }
        }
        for slot in 1..3 {
            if let Some(other) = registers[..slot].iter().position(|&r| r == registers[slot]) {
                elements[other].certain |= elements[slot].certain;
                elements[other].possible |= elements[slot].possible;
                elements[slot] = Lanes::default();
            }
        }
        indices.certain |= elements[0].certain;
        indices.possible |= elements[0].possible;
        let tables = Tables {
            registers,
            elements,
            indices,
            unit: unit.into(),
            index_bits: count.ilog2() as u16 + u16::from(dual),
        };
        let result = tables.access(part, access);
        *cache = Cached::Tables(tables);
        result
    }
}

impl Tables {
    fn access(&self, part: Permutation, access: Access) -> Option<RegisterAccess> {
        let slot = match part {
            Permutation::Other => 1,
            Permutation::Last => 2,
            _ => 0,
        };
        let mut mask = self.elements[slot].mask(access);
        let mut first = 0;
        let mut end = self.unit;
        if slot == 0 {
            let low = self.indices.mask(access);
            if matches!(part, Permutation::Upper) {
                if mask == low {
                    return None;
                }
                first = self.index_bits;
            } else if mask != low {
                mask = low;
                end = self.index_bits;
            }
        }
        let mut bits = RegisterBits::masked(end - first, mask)?;
        bits.first = first;
        bits.stride = self.unit;
        Some(RegisterAccess {
            register: self.registers[slot],
            access,
            bits: Some(bits),
        })
    }
}
