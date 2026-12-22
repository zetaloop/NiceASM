use super::ranges::{Access, Coverage, RegisterAccess, Selection, VectorLengths};
use super::{Effects, RegisterInput, RegisterValues, Storage, generated};
use crate::aarch64::{Arrangement, Operand, RegList, Register, RegisterClass};

#[derive(Clone, Copy)]
pub(in crate::aarch64) enum Lookup {
    Packed { bits: u32, word_stride: bool },
    Elements { preserve: bool, segmented: bool },
}

const MAX_BYTES: u32 = generated::registers::LENGTHS[generated::registers::LENGTHS.len() - 1];

fn z(group: RegList, member: u32) -> Register {
    Register {
        class: RegisterClass::Z,
        number: (group.first.register.number() + member as u8) & 31,
    }
}

fn emit_bits(
    storage: Storage,
    lengths: VectorLengths,
    chunks: impl Iterator<Item = Coverage> + Clone,
    mut emit: impl FnMut(RegisterAccess),
) {
    for (access, bits) in Coverage::sequence(chunks) {
        emit(RegisterAccess {
            storage,
            access,
            lengths,
            bits: Some(Selection::Fixed(bits)),
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Entries {
    certain: u64,
    possible: u64,
}

impl Entries {
    fn select(&mut self, bits: u32, count: u32, mut read: impl FnMut(u32) -> Option<u64>) {
        // Each column partitions the 64 table entries by one bit of their index.
        const ZERO: [u64; u64::BITS.ilog2() as usize] = {
            let mut masks = [0; u64::BITS.ilog2() as usize];
            let mut i = 0;
            while i < masks.len() {
                masks[i] = u64::MAX / ((1u64 << (1 << i)) + 1);
                i += 1;
            }
            masks
        };
        let all = u64::MAX >> (64 - (1 << bits));
        'item: for e in 0..count {
            if self.certain == all {
                break;
            }
            let mut candidates = all;
            let mut unknown = false;
            for j in (0..bits).rev() {
                if let Some(v) = read(e * bits + j) {
                    let zero = ZERO[j as usize];
                    candidates &= if v & 1 == 0 { zero } else { !zero };
                } else {
                    unknown = true;
                }
                let covered = if unknown { self.possible } else { self.certain };
                if candidates & !covered == 0 {
                    continue 'item;
                }
            }
            self.possible |= candidates;
            if !unknown {
                self.certain |= candidates;
            }
        }
    }
}

struct Packed {
    indices: RegList,
    table: Option<RegList>,
    bits: u32,
    size: u32,
    stride: u32,
    outputs: u32,
}

impl Packed {
    fn read(
        &self,
        vl: u32,
        lengths: VectorLengths,
        mut bit: impl FnMut(u32, u32) -> Option<u64>,
        mut emit: impl FnMut(RegisterAccess),
    ) {
        let width = vl * 8;
        let count = width / self.size * self.outputs;
        let used = self.bits * count;
        let part = u32::from(self.indices.first.index().unwrap_or(0));
        let start = if used > width {
            part * width / 2
        } else {
            part % (width / used) * used
        };
        let end = start + used;
        let per = (1 << self.bits) / self.table.map_or(1, |g| u32::from(g.count));
        let entries = 1 << self.bits;
        let table = |j| {
            self.table
                .map_or(Storage::Zt0, |g| Storage::Register(z(g, j)))
        };
        let index = |j| Storage::Register(z(self.indices, j));
        let input = |s| {
            for i in 0..u32::from(self.indices.count) {
                if index(i) == s {
                    return start.saturating_sub(i * width)..(end - i * width).min(width);
                }
            }
            0..0
        };
        let mut selected = Entries::default();
        let tables = entries / per;
        for t in 0..tables {
            let reg = input(table(t));
            if reg.is_empty() {
                continue;
            }
            for j in 0..per {
                let first = j * self.stride;
                if reg.start <= first && first + self.size <= reg.end {
                    selected.certain |= 1 << (t * per + j)
                }
            }
        }
        selected.possible = selected.certain;
        let shift = width.ilog2();
        selected.select(self.bits, count, |pos| {
            bit((start + pos) >> shift, (start + pos) & (width - 1))
        });
        for t in 0..tables {
            let storage = table(t);
            let reg = input(storage);
            let chunks = (0..reg.end.max(per * self.stride).div_ceil(128)).map(|chunk| {
                let first = chunk * 128;
                let lo = reg.start.saturating_sub(first).min(128);
                let hi = reg.end.saturating_sub(first).min(128);
                let mut bits = Coverage::range(lo, hi - lo);
                for j in first / self.stride..per.min((first + 128) / self.stride) {
                    let entry = 1 << (t * per + j);
                    if selected.possible & entry != 0 {
                        let item = Coverage::range(j * self.stride - first, self.size);
                        bits = bits
                            .together(item.when((selected.certain & entry != 0).then_some(true)));
                    }
                }
                bits
            });
            emit_bits(storage, lengths, chunks, &mut emit);
        }
        for j in 0..u32::from(self.indices.count) {
            let storage = index(j);
            if (0..tables).any(|t| table(t) == storage) {
                continue;
            }
            let reg = input(storage);
            emit(RegisterAccess {
                storage,
                lengths,
                access: Access::Read,
                bits: Some(Selection::Fixed(crate::Runs {
                    first: reg.start,
                    size: reg.end - reg.start,
                    stride: 0,
                    count: 1,
                })),
            });
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Lanes([Entries; (MAX_BYTES as usize).div_ceil(64)]);

impl Lanes {
    fn mark(&mut self, index: u32, certain: bool) -> bool {
        let row = &mut self.0[(index / 64) as usize];
        let mask = 1 << (index % 64);
        row.possible |= mask;
        let new = certain && row.certain & mask == 0;
        if new {
            row.certain |= mask;
        }
        new
    }

    fn contains(&self, index: u32) -> bool {
        self.0[(index / 64) as usize].certain >> (index % 64) & 1 != 0
    }

    fn output(
        &self,
        r: Register,
        bytes: u32,
        len: u32,
        lengths: VectorLengths,
        emit: impl FnMut(RegisterAccess),
    ) {
        let n = 16 / bytes;
        let chunks = (0..len.div_ceil(16)).map(|chunk| {
            let mut bits = Coverage::default();
            for j in 0..n {
                let i = chunk * n + j;
                let m = self.0[(i / 64) as usize];
                if m.possible >> (i % 64) & 1 != 0 {
                    let item = Coverage::range(j * bytes * 8, bytes * 8);
                    bits =
                        bits.together(item.when((m.certain >> (i % 64) & 1 != 0).then_some(true)));
                }
            }
            bits
        });
        emit_bits(Storage::Register(r), lengths, chunks, emit);
    }
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn lookup(&self, lookup: Lookup, mut emit: impl FnMut(RegisterAccess)) {
        let mut operands = self.instruction.operands();
        let dest = operands.next().unwrap().group();
        let table = match operands.next().unwrap() {
            Operand::Zt0(_) => None,
            op => Some(op.group()),
        };
        let indices = operands.next().unwrap().group();
        let arrangement = dest.first.arrangement().unwrap();
        let bytes = u32::from(arrangement.element_bytes());
        let fixed = dest.first.register.class() == RegisterClass::V;
        let mut lengths = VectorLengths::current(self.env.vl_bytes);
        match lookup {
            Lookup::Packed { bits, word_stride } => {
                if let Some(g) = table {
                    let minimum = (1 << bits) * bytes / u32::from(g.count);
                    lengths.0 &= VectorLengths::above(minimum - 1).0;
                    if lengths.0 == 0 {
                        return;
                    }
                }
                let op = Packed {
                    indices,
                    table,
                    bits,
                    size: bytes * 8,
                    stride: if word_stride { 32 } else { bytes * 8 },
                    outputs: dest.count.into(),
                };
                // With an unknown length the same index bit may serve multiple layouts.
                let mut cache = [(0u128, 0u128, 0u128); 3];
                for (ls, vl) in lengths.groups(|l| if fixed { 16 } else { l }) {
                    op.read(
                        vl,
                        ls,
                        |i, bit| {
                            let ask = || {
                                self.values.read(RegisterInput::Vector {
                                    register: z(indices, i),
                                    bit,
                                })
                            };
                            if self.env.vl_bytes.is_some() || fixed {
                                return ask();
                            }
                            if bit >= 128 {
                                return None;
                            }
                            let (seen, known, value) = &mut cache[i as usize];
                            let mask = 1u128 << bit;
                            if *seen & mask == 0 {
                                *seen |= mask;
                                if let Some(v) = ask() {
                                    *known |= mask;
                                    *value |= u128::from(v & 1) << bit;
                                }
                            }
                            (*known & mask != 0).then_some(u64::from(*value & mask != 0))
                        },
                        &mut emit,
                    );
                }
            }
            Lookup::Elements {
                preserve,
                segmented,
            } => {
                let table = table.unwrap();
                let members = u32::from(table.count);
                let index = z(indices, 0);
                let d = z(dest, 0);
                let mut cached = [None; 16];
                let mut seen = 0u16;
                for (ls, vl) in lengths.groups(|l| if fixed { 16 } else { l }) {
                    let len = if arrangement == Arrangement::B8 {
                        8
                    } else {
                        vl
                    };
                    let units = len / bytes;
                    let per = vl / bytes;
                    let span = if segmented { 16 / bytes } else { per };
                    let limit = span * members;
                    let available = if bytes == 1 { limit.min(256) } else { limit };
                    let old = preserve && !(bytes == 1 && limit >= 256);
                    let mut sources = [Lanes::default(); 6];
                    let regs = [z(table, 0), z(table, 1), z(table, 2), z(table, 3), d, index];
                    let slot = |r| regs.iter().position(|&reg| reg == r).unwrap();
                    let controls = slot(index);
                    let destination = slot(d);
                    for j in 0..units {
                        sources[controls].mark(j, true);
                    }
                    for base in (0..units).step_by(span as usize) {
                        let mut unknown = false;
                        let end = units.min(base + span);
                        let mut remaining = available
                            - available
                                .saturating_sub(controls as u32 * span)
                                .min(end - base);
                        for j in base..end {
                            if remaining == 0 && (!old || sources[destination].contains(j)) {
                                continue;
                            }
                            let ask = || {
                                self.values.read(RegisterInput::VectorElement {
                                    register: index,
                                    index: j as usize,
                                    bytes: bytes as u8,
                                })
                            };
                            let value = if fixed || self.env.vl_bytes.is_some() {
                                ask()
                            } else if j * bytes >= 16 {
                                None
                            } else {
                                if seen & (1 << j) == 0 {
                                    cached[j as usize] = ask();
                                    seen |= 1 << j;
                                }
                                cached[j as usize]
                            };
                            if let Some(raw) = value {
                                let idx = raw & (u64::MAX >> (64 - bytes * 8));
                                let (reg, lane) = if idx < u64::from(limit) {
                                    let idx = idx as u32;
                                    ((idx / span) as usize, base + idx % span)
                                } else if old {
                                    (destination, j)
                                } else {
                                    continue;
                                };
                                if sources[reg].mark(lane, true) && reg < members as usize {
                                    remaining -= 1;
                                }
                            } else {
                                if !unknown {
                                    for idx in 0..available {
                                        sources[(idx / span) as usize]
                                            .mark(base + idx % span, false);
                                    }
                                    unknown = true;
                                }
                                if old {
                                    sources[destination].mark(j, false);
                                }
                            }
                        }
                    }
                    for (r, source) in regs.into_iter().zip(sources) {
                        source.output(r, bytes, vl, ls, &mut emit);
                    }
                }
            }
        }
        for r in dest.registers() {
            emit(RegisterAccess {
                storage: Storage::Register(r.register.root().unwrap()),
                access: Access::Write,
                lengths,
                bits: None,
            });
        }
    }
}
