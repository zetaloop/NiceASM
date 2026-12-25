use super::{
    Access, Cached, Effects, Extent, Permutation, Register, RegisterAccess, RegisterBits,
    RegisterInput,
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

#[derive(Clone, Copy)]
pub(crate) enum Shuffle {
    Broadcast(u8),
    Insert(u8),
    InsertScalar,
    Interleave { high: bool, whole: bool },
    Pack,
    Blocks,
    Align,
    AlignBytes,
    Select(u8),
    Words(bool),
    Blend,
    Pick,
    Halves,
    Affine,
    Conflict,
    Sad,
    DoubleSad,
}

impl Shuffle {
    fn all_inputs(self, all: u64, lane: u8) -> Option<[u64; 2]> {
        Some(match self {
            Self::Broadcast(n) => [(1 << n) - 1, 0],
            Self::Interleave { high, .. } => {
                // The low halves plus their copies shifted by half a lane fill the vector.
                let low = all / ((1 << (lane / 2)) + 1);
                [if high { all ^ low } else { low }; 2]
            }
            Self::Pack => [all; 2],
            _ => return None,
        })
    }

    // Source positions for one active output. SAD uses bytes on both sides of the map.
    fn inputs(self, j: u32, count: u32, lane: u32, imm: u32) -> [u64; 2] {
        let base = j & !(lane - 1);
        let local = j - base;
        let select = |i: u32, n: u32| (imm >> (i * n.ilog2() % 8)) & (n - 1);
        let (second, bit) = match self {
            Self::Broadcast(n) => (false, j % u32::from(n)),
            Self::Insert(n) => {
                let n = u32::from(n);
                let inserted = j / n == imm % (count / n);
                (inserted, if inserted { j % n } else { j })
            }
            Self::InsertScalar => {
                if imm & (1 << j) != 0 {
                    return [0; 2];
                }
                let inserted = j == (imm >> 4) & 3;
                (inserted, if inserted { imm >> 6 } else { j })
            }
            Self::Interleave { high, .. } => {
                (j & 1 != 0, base + local / 2 + u32::from(high) * (lane / 2))
            }
            Self::Pack => {
                let pair = base + (2 * local) % lane;
                return if local < lane / 2 {
                    [3 << pair, 0]
                } else {
                    [0, 3 << pair]
                };
            }
            Self::Blocks => (
                j >= count / 2,
                select(j / lane, count / lane) * lane + local,
            ),
            Self::Align => {
                let k = j + imm % count;
                (k < count, k % count)
            }
            Self::AlignBytes => {
                let k = local + imm;
                if k >= 2 * lane {
                    return [0; 2];
                }
                (k < lane, base + k % lane)
            }
            Self::Select(n) => {
                let n = u32::from(n);
                (false, j / n * n + select(j, n))
            }
            Self::Words(high) => {
                let shuffled = (local >= lane / 2) == high;
                (
                    false,
                    if shuffled {
                        j / 4 * 4 + select(j, 4)
                    } else {
                        j
                    },
                )
            }
            Self::Blend => (local >= lane / 2, base + select(j, lane)),
            Self::Pick => (select(j, 2) != 0, j),
            Self::Halves => {
                let selector = imm >> (4 * j);
                if selector & 8 != 0 {
                    return [0; 2];
                }
                (selector & 2 != 0, selector & 1)
            }
            Self::Affine => return [1 << j, 0xff << (j & !7)],
            // Element zero has no predecessors to compare against.
            Self::Conflict => return [if j == 0 { 0 } else { (2 << j) - 1 }, 0],
            Self::Sad => {
                let control = imm >> (3 * (j / lane % 2));
                let start = 2 * base;
                return [
                    15 << (start + (control & 4) + local),
                    15 << (start + 4 * (control & 3)),
                ];
            }
            Self::DoubleSad => {
                let mut window = 0;
                for b in 0..4 {
                    let k = (local / 4) * 8 + local % 4 + b;
                    window |= 1 << (2 * base + 4 * select(k / 4, 4) + k % 4);
                }
                return [15 << (4 * (j / 2)), window];
            }
        };
        let mut inputs = [0; 2];
        inputs[usize::from(second)] = 1 << bit;
        inputs
    }
}

pub(super) struct Reads {
    registers: [Register; 3],
    elements: [Lanes; 3],
    unit: u16,
}

impl Reads {
    fn next(&mut self) -> Option<RegisterAccess> {
        for (register, lanes) in self.registers.iter().zip(&mut self.elements) {
            if lanes.possible == 0 || *register == Register::INVALID {
                continue;
            }
            let (access, mask) = if lanes.certain != 0 {
                lanes.possible &= !lanes.certain;
                (Access::Read, core::mem::take(&mut lanes.certain))
            } else {
                (
                    Access::ConditionalRead,
                    core::mem::take(&mut lanes.possible),
                )
            };
            return Some(RegisterAccess {
                register: *register,
                access,
                bits: RegisterBits::masked(self.unit, mask),
            });
        }
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scope {
    Single,
    Dual,
    Local,
}

pub(super) struct Tables {
    registers: [Register; 3],
    elements: [Lanes; 3],
    indices: Lanes,
    top: Lanes,
    unit: u16,
    index_bits: u16,
    top_start: u16,
}

pub(super) struct Bits {
    reads: Reads,
    pending: u64,
    unknown: bool,
    offset: u16,
}

impl Effects<'_> {
    #[inline(never)]
    pub(super) fn bit_select(
        &self,
        width: u8,
        cache: &mut Cached,
        read: Option<&dyn Fn(RegisterInput) -> Option<u64>>,
    ) -> Option<RegisterAccess> {
        let i = self.instruction;
        let [control, data] = if width == 1 { [2, 1] } else { [1, 2] };
        let count = i.registers[1].bit_size(self.env.code)? / 8;
        if !matches!(cache, Cached::Bits(_)) {
            let selection = match cache {
                Cached::Selection(s) => *s,
                _ => Extent::Predicated(count as u8).selection(i, self.status_register(), read),
            };
            let mut registers = [0, control, data].map(|j| i.registers[j].enclosing(self.env.code));
            if width == 1 || i.zeroing() {
                registers[0] = Register::INVALID;
            }
            *cache = Cached::Bits(Bits {
                reads: Reads {
                    registers,
                    elements: [Lanes::default(); 3],
                    unit: 1,
                },
                pending: selection.selected | selection.unknown,
                unknown: selection.unknown != 0,
                offset: 0,
            });
        }
        let Cached::Bits(state) = cache else {
            unreachable!()
        };
        loop {
            if let Some(mut access) = state.reads.next() {
                access.bits.as_mut()?.first = state.offset - 64;
                return Some(access);
            }
            if state.offset >= count * 8 {
                return None;
            }
            let registers = state.reads.registers;
            let mut elements = [Lanes::default(); 3];
            for j in 0..8 {
                let active = state.pending & (1 << j) != 0;
                let old = 0xff << (8 * j);
                if !active || state.unknown {
                    elements[0].possible |= old;
                    if !active {
                        elements[0].certain |= old;
                        continue;
                    }
                }
                let position = read.and_then(|f| {
                    if registers[1] == Register::INVALID || registers[2] == Register::INVALID {
                        return None;
                    }
                    f(RegisterInput::VectorElement {
                        register: i.registers[control],
                        index: usize::from(state.offset / 8) + j,
                        bytes: 1,
                    })
                });
                let bits = position.map(|p| ((1u64 << width) - 1).rotate_left(p as u32));
                let index = 0x3f << (8 * j);
                elements[1].possible |= index;
                elements[2].possible |= bits.unwrap_or(u64::MAX);
                if !state.unknown || registers[0] == registers[1] {
                    elements[1].certain |= index;
                }
                if !state.unknown {
                    elements[2].certain |= bits.unwrap_or(0);
                } else if registers[0] == registers[2] {
                    elements[2].certain |= bits.unwrap_or(0) & old;
                }
            }
            coalesce(&registers, &mut elements);
            state.reads.elements = elements;
            state.offset += 64;
            state.pending >>= 8;
        }
    }

    #[inline(never)]
    pub(super) fn shuffle(
        &self,
        unit: u8,
        first: u8,
        kind: Shuffle,
        cache: &mut Cached,
        read: Option<&dyn Fn(RegisterInput) -> Option<u64>>,
    ) -> Option<RegisterAccess> {
        if let Cached::Shuffle(state) = cache {
            return state.next();
        }
        let i = self.instruction;
        let count = (i.registers[0].bit_size(self.env.code)? / u16::from(unit)) as u8;
        let selection = match cache {
            Cached::Selection(s) => *s,
            _ => Extent::Predicated(count).selection(i, self.status_register(), read),
        };
        let first = usize::from(first);
        let registers = [0, first, first + 1].map(|j| i.registers[j].enclosing(self.env.code));
        let all = u64::MAX >> (64 - count);
        let lane = match kind {
            Shuffle::Interleave { whole: true, .. } => count,
            _ => (128 / unit).min(count),
        };
        if selection.selected == all
            && let Some([a, b]) = kind.all_inputs(all, lane)
        {
            // An input tied to the destination is reported in the destination's position.
            let [dest, left, right] = registers;
            let mut sources = [(left, a), (right, b)];
            if right == dest && b != 0 || left == Register::INVALID {
                sources.swap(0, 1);
            }
            let [(register, mask), (other, rest)] = sources;
            if register == Register::INVALID {
                return None;
            }
            *cache = if other != register && other != Register::INVALID && rest != 0 {
                Cached::Last(other, RegisterBits::masked(unit.into(), rest)?)
            } else {
                Cached::Empty
            };
            return Some(RegisterAccess {
                register,
                access: Access::Read,
                bits: RegisterBits::masked(unit.into(), mask),
            });
        }
        let mut elements = [Lanes::default(); 3];
        let step = if matches!(kind, Shuffle::Sad | Shuffle::DoubleSad) {
            2
        } else {
            1
        };
        let merge = !i.zeroing();
        for j in 0..u32::from(count) {
            let bit = 1 << j;
            let old = ((1 << step) - 1) << (j * step);
            if merge && selection.selected & bit == 0 {
                elements[0].possible |= old;
                if selection.unknown & bit == 0 {
                    elements[0].certain |= old;
                }
            }
            if (selection.selected | selection.unknown) & bit == 0 {
                continue;
            }
            let inputs = kind.inputs(j, count.into(), lane.into(), i.values[0] as u8 as u32);
            for (slot, source) in [1, 2].into_iter().zip(inputs) {
                let lanes = &mut elements[slot];
                lanes.possible |= source;
                if selection.selected & bit != 0 {
                    lanes.certain |= source;
                } else if merge && registers[slot] == registers[0] {
                    lanes.certain |= source & old;
                }
            }
        }
        coalesce(&registers, &mut elements);
        let mut state = Reads {
            registers,
            elements,
            unit: u16::from(unit) / step as u16,
        };
        let result = state.next();
        *cache = Cached::Shuffle(state);
        result
    }

    #[inline(never)]
    pub(super) fn permute(
        &self,
        part: Permutation,
        access: Access,
        cache: &mut Cached,
        read: Option<&dyn Fn(RegisterInput) -> Option<u64>>,
    ) -> Option<RegisterAccess> {
        if let Cached::Tables(tables) = cache {
            return tables.access(part, access);
        }
        let i = self.instruction;
        let (unit, count, index, scope) = generated::effects::permutation(i.code());
        // Put the index first, so aliases can share its partial-element reads.
        let (order, dest, length) = match scope {
            Scope::Local => ([index, 0, index - 1], 1, (128 / unit).min(count)),
            _ => ([index, 1 - index, 2], index, count),
        };
        let registers = order.map(|j| i.registers[j]);
        let dual = scope == Scope::Dual;
        let bytes = scope == Scope::Local && unit == 8;
        let doubles = scope == Scope::Local && unit == 64;
        let active = Extent::Predicated(count).selection(i, self.status_register(), read);
        let merge = !i.zeroing();
        let all = u64::MAX >> (64 - count);
        let mut elements = [Lanes::default(); 3];
        let mut pending = active.selected | active.unknown;
        let mut top = Lanes {
            certain: active.selected,
            possible: pending,
        };
        if merge {
            elements[dest].certain = all & !pending;
            elements[dest].possible = all & !active.selected;
            if registers[0] == registers[dest] {
                top.certain |= active.unknown;
            }
        }
        let mut indices = top;
        if !dual && registers[2] == Register::INVALID {
            pending = 0;
        }
        let read = read.filter(|_| registers[0] != Register::INVALID);
        let region = u64::MAX >> (64 - length);
        while pending != 0 {
            let j = pending.trailing_zeros();
            let output = 1 << j;
            pending &= pending - 1;
            let value = read.and_then(|f| {
                f(RegisterInput::VectorElement {
                    register: registers[0],
                    index: j as usize,
                    bytes: unit / 8,
                })
            });
            // PSHUFB tests the high bit before reading the table index.
            if bytes && value.is_some_and(|v| v & 0x80 != 0) {
                indices.certain &= !output;
                indices.possible &= !output;
                continue;
            }
            let base = j & !u32::from(length - 1);
            if let Some(v) = value {
                let slot = if dual && v & u64::from(count) == 0 {
                    1
                } else {
                    2
                };
                let selected = (v as u32 >> u32::from(doubles)) & u32::from(length - 1);
                let bit = 1 << (base + selected);
                elements[slot].possible |= bit;
                // An inactive output can consume the same element as the selected input.
                if active.selected & output != 0
                    || (merge && registers[slot] == registers[dest] && output == bit)
                {
                    elements[slot].certain |= bit;
                }
            } else {
                // Without index values, one output covers every possible source in its lane.
                let sources = region << base;
                let outputs = if read.is_none() { sources } else { output };
                pending &= !outputs;
                if bytes {
                    indices.certain &= !outputs;
                }
                elements[2].possible |= sources;
                if dual {
                    elements[1].possible = all;
                }
            }
        }
        coalesce(&registers, &mut elements);
        indices.certain |= elements[0].certain;
        indices.possible |= elements[0].possible;
        top.certain |= elements[0].certain;
        top.possible |= elements[0].possible;
        let index_bits = length.ilog2() as u16 + u16::from(dual);
        let top_start = if doubles {
            // VPERMILPD uses bit 1, so bit 0 and the upper bits belong to the data only.
            top = elements[0];
            core::mem::swap(&mut elements[0], &mut indices);
            2
        } else if bytes {
            7
        } else {
            unit.into()
        };
        let tables = Tables {
            registers,
            elements,
            indices,
            top,
            unit: unit.into(),
            index_bits,
            top_start,
        };
        let result = tables.access(part, access);
        *cache = Cached::Tables(tables);
        result
    }
}

fn coalesce(registers: &[Register; 3], elements: &mut [Lanes; 3]) {
    for slot in 1..3 {
        if let Some(other) = registers[..slot].iter().position(|&r| r == registers[slot]) {
            elements[other].certain |= elements[slot].certain;
            elements[other].possible |= elements[slot].possible;
            elements[slot] = Lanes::default();
        }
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
            let high = self.top.mask(access);
            if matches!(part, Permutation::Top) {
                if high == mask {
                    return None;
                }
                first = self.top_start;
                mask = high;
            } else if matches!(part, Permutation::Upper) {
                if mask == low {
                    return None;
                }
                first = self.index_bits;
                if high != mask {
                    end = self.top_start;
                }
            } else if mask != low {
                mask = low;
                end = self.index_bits;
            } else if high != mask {
                end = self.top_start;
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
