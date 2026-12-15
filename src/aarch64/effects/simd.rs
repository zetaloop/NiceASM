use super::predicate::{MIN_PL, Predicate};
use super::ranges::{Access, Coverage, RegisterAccess, Selection, VectorLengths, fixed};
use super::{Effects, RegisterInput, RegisterValues, Storage, SysReg, generated};
use crate::aarch64::{Arrangement, Operand, RegList, RegOperand, RegisterClass, Runs};

#[derive(Clone, Copy)]
pub(in crate::aarch64) enum Segment {
    None,
    All,
    Even,
    Odd,
    Carry,
    Indexed(u32),
    Rotated,
}

pub(in crate::aarch64) enum Input {
    None,
    Whole,
    Half,
    Retain,
    Narrow,
    Estimate,
    Words(u8),
}
pub(in crate::aarch64) enum Operation {
    Group {
        retain: bool,
        zip: bool,
    },
    GroupNarrow,
    GroupShift(bool),
    Scalable {
        shift: Shift,
        signed: bool,
        rounded: bool,
        reverse: bool,
    },
    Segment([Segment; 3]),
    Key,
    Blend,
    Read([Input; 4], bool),
    Half(bool),
    Alternate(bool),
    Extract,
    Select {
        mask_dest: bool,
        invert: bool,
    },
    Shift {
        signed: bool,
        rounded: bool,
        saturate: bool,
    },
}

#[derive(Clone, Copy)]
pub(in crate::aarch64) enum Shift {
    Narrow { retain: bool, saturate: bool },
    Insert(bool),
    Divide,
    Variable(bool),
    Left(bool),
    Right(bool),
}

fn shifted(
    width: u32,
    count: Option<i64>,
    signed: bool,
    rounded: bool,
    saturate: bool,
) -> Coverage {
    let Some(count) = count else {
        let mut data = Coverage::optional(width);
        if signed && saturate && !rounded {
            data = data.together(Coverage::range(width - 1, 1));
        }
        return data;
    };
    let amount = count.unsigned_abs().min(u64::from(width) + 1) as u32;
    if count >= 0 {
        return Coverage::range(
            0,
            if saturate {
                width
            } else {
                width.saturating_sub(amount)
            },
        );
    }
    let first = if signed && !rounded {
        amount.min(width - 1)
    } else if signed && amount >= width {
        width
    } else {
        (amount - u32::from(rounded)).min(width)
    };
    Coverage::range(first, width - first)
}

impl Shift {
    fn data(self, width: u32, count: Option<u64>, signed: bool, rounded: bool) -> Coverage {
        let n = count.unwrap_or(0).min(u64::from(width)) as u32;
        match self {
            Self::Variable(saturate) => {
                let value = count.map(|v| ((v << (64 - width)) as i64) >> (64 - width));
                shifted(width, value, signed, rounded, saturate)
            }
            Self::Narrow { saturate, .. } => {
                let first = n - u32::from(rounded);
                let end = if saturate { width } else { n + width / 2 };
                Coverage::range(first, end - first)
            }
            Self::Divide => Coverage::range(0, if n == width { 0 } else { width }),
            Self::Left(true) => Coverage::range(0, width),
            Self::Left(false) | Self::Insert(true) => {
                shifted(width, count.map(|_| i64::from(n)), false, false, false)
            }
            Self::Right(_) | Self::Insert(false) => {
                if count.is_none() && signed {
                    Coverage::optional(width).together(Coverage::range(width - 1, 1))
                } else {
                    shifted(width, count.map(|_| -i64::from(n)), signed, rounded, false)
                }
            }
        }
    }
}

pub(super) fn repeat(
    term: RegisterAccess<Runs>,
    first: u32,
    emit: &mut impl FnMut(RegisterAccess),
) {
    let run = term.bits.unwrap();
    let mut field = |offset, stride| {
        emit(RegisterAccess {
            storage: term.storage,
            access: term.access,
            lengths: term.lengths,
            bits: if run.size == 128 && first == 0 {
                None
            } else {
                Some(Selection::Elements {
                    first: first + offset,
                    size: run.size,
                    stride,
                })
            },
        })
    };
    if run.stride * run.count == 128 {
        field(run.first, run.stride);
    } else {
        for range in run.ranges() {
            field(range.start, 128);
        }
    }
}

pub(super) fn shape(r: RegOperand) -> (u32, u32) {
    use Arrangement::*;
    if let Some(a) = r.arrangement() {
        let unit = u32::from(a.element_bytes()) * 8;
        let total = match a {
            B2 => 16,
            B4 | H2 => 32,
            B8 | H4 | S2 | D1 => 64,
            B16 | H8 | S4 | D2 | Q1 => 128,
            _ => unit,
        };
        (unit, total)
    } else {
        let unit = match r.register.class() {
            RegisterClass::B => 8,
            RegisterClass::H => 16,
            RegisterClass::S => 32,
            RegisterClass::D => 64,
            RegisterClass::Q => 128,
            _ => unreachable!(),
        };
        (unit, unit)
    }
}

impl Input {
    fn read(self, r: RegOperand) -> Coverage {
        let (unit, total) = shape(r);
        match self {
            Self::None => Coverage::default(),
            Self::Whole => Coverage::range(u32::from(r.index().unwrap_or(0)) * total, total),
            Self::Half => Coverage::range(total - 64, 64),
            Self::Retain => Coverage::range(0, total - 64),
            Self::Narrow => Coverage::lanes(0, unit / 2, unit, total),
            Self::Estimate => Coverage::lanes(23, 32, 32, total),
            Self::Words(mask) => Coverage::all((0..4).fold(0u128, |v, j| {
                if mask & (1 << j) != 0 {
                    v | (u128::from(u32::MAX) << (32 * j))
                } else {
                    v
                }
            })),
        }
    }
}

impl<V: RegisterValues> Effects<'_, V> {
    fn group(&self, op: Operation, mut emit: impl FnMut(RegisterAccess)) {
        let mut ops = self.instruction.operands();
        let dest = ops.next().unwrap().group();
        let vl = self.mode.vl_bytes;
        let mut lengths = VectorLengths::current(vl);
        if matches!(op, Operation::Group { zip: true, .. }) {
            let min = shape(dest.first).0 / 8 * u32::from(dest.count);
            lengths.0 &= VectorLengths::above(min - 1).0;
            if lengths.0 == 0 {
                return;
            }
        }
        let access = |register, access, bits| RegisterAccess {
            storage: Storage::Register(register),
            access,
            bits,
            lengths,
        };
        match op {
            Operation::Group { retain, .. } => {
                let mut seen = 0u32;
                for r in retain
                    .then_some(dest)
                    .into_iter()
                    .chain(ops.map(Operand::group))
                    .flat_map(RegList::registers)
                {
                    let bit = 1 << r.register.number();
                    if seen & bit == 0 {
                        emit(access(r.register, Access::Read, None));
                        seen |= bit;
                    }
                }
            }
            Operation::GroupNarrow => {
                let data = ops.next().unwrap().group();
                let Some(Operand::Immediate(amount)) = ops.next() else {
                    unreachable!()
                };
                let stride = shape(data.first).0;
                let first = amount as u32 - 1;
                for r in data.registers() {
                    emit(access(
                        r.register,
                        Access::Read,
                        Some(Selection::Elements {
                            first,
                            size: stride - first,
                            stride,
                        }),
                    ));
                }
            }
            Operation::GroupShift(signed) => {
                let data = ops.next().unwrap().group();
                let counts = ops.next().unwrap().group();
                let width = shape(data.first).0;
                let common = vl.unwrap_or(MIN_PL);
                for (j, c) in counts.registers().enumerate() {
                    emit(access(c.register, Access::Read, None));
                    let selected = || {
                        data.registers()
                            .enumerate()
                            .filter(|(i, r)| {
                                (counts.count == 1 || j == *i)
                                    && !counts.registers().any(|m| m.register == r.register)
                            })
                            .map(|(_, r)| r.register)
                    };
                    if selected().next().is_none() {
                        continue;
                    }
                    for b in 0..common / 16 {
                        let chunk = (0..128 / width).fold(Coverage::default(), |all, lane| {
                            let n = self.values.read(RegisterInput::VectorElement {
                                register: c.register,
                                index: (b * (128 / width) + lane) as usize,
                                bytes: (width / 8) as u8,
                            });
                            all.together(
                                Shift::Variable(false)
                                    .data(width, n, signed, true)
                                    .shifted(lane * width),
                            )
                        });
                        for (conditional, mut run) in chunk.runs() {
                            run.first += b * 128;
                            let usage = if conditional {
                                Access::ConditionalRead
                            } else {
                                Access::Read
                            };
                            for r in selected() {
                                emit(access(r, usage, Some(Selection::Fixed(run))))
                            }
                        }
                    }
                    if vl.is_none() {
                        for r in selected() {
                            emit(RegisterAccess {
                                lengths: VectorLengths::above(common),
                                ..access(
                                    r,
                                    Access::ConditionalRead,
                                    Some(Selection::VectorTail { first: common * 8 }),
                                )
                            })
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
        for r in dest.registers() {
            emit(access(r.register, Access::Write, None));
        }
    }

    fn scalable_shift(&self, op: Operation, mut emit: impl FnMut(RegisterAccess)) {
        let Operation::Scalable {
            shift,
            signed,
            rounded,
            reverse,
        } = op
        else {
            unreachable!()
        };
        let vl = self.mode.vl_bytes;
        let lengths = VectorLengths::current(vl);
        let mut ops = self.instruction.operands();
        let Some(Operand::Register(dst)) = ops.next() else {
            unreachable!()
        };
        let mut data = ops.next().unwrap();
        let mut guard = None;
        if let Operand::Register(p) = data
            && p.predication().is_some()
        {
            guard = Some(p.register);
            data = ops.next().unwrap();
        }
        let mut amount = ops.next().unwrap();
        if reverse {
            core::mem::swap(&mut data, &mut amount)
        }
        let data = data.group();
        let width = shape(data.first).0;
        let (counts, step, immediate) = match amount {
            Operand::Immediate(n) => (None, width, Some(n)),
            Operand::Register(r) => (Some(r.register), shape(r).0, None),
            _ => unreachable!(),
        };
        let dest = Storage::Register(dst.register);
        let common = vl.unwrap_or(MIN_PL);
        let tied = counts == Some(data.first.register);
        if let Some(p) = guard {
            emit(RegisterAccess {
                storage: Storage::Register(p),
                access: Access::Read,
                bits: Predicate::governing(vl, width / 8),
                lengths,
            });
        }
        if tied {
            // The count covers the entire input on active lanes and merging covers the rest.
            emit(RegisterAccess {
                storage: Storage::Register(data.first.register),
                access: Access::Read,
                bits: None,
                lengths,
            });
        } else {
            let n = immediate.unwrap_or(0) as u32;
            let old = match shift {
                Shift::Narrow { retain: true, .. } => Coverage::range(0, width / 2),
                Shift::Right(true) => Coverage::range(0, width),
                Shift::Insert(left) => Coverage::range(if left { 0 } else { width - n }, n),
                _ => Coverage::default(),
            };
            let fixed_data = shift.data(width, immediate, signed, rounded);
            let full = Coverage::range(0, width);
            let dynamic = counts.is_some() || guard.is_some() && fixed_data != full;
            let chunk = |block: u32, known: bool| {
                let mut src = Coverage::default();
                let mut control = Coverage::default();
                for j in 0..128 / step {
                    let mut count = None;
                    for lane in j * (step / width)..(j + 1) * (step / width) {
                        let offset = lane * width;
                        let active = match guard {
                            None => Some(true),
                            Some(p) if known && dynamic => self
                                .values
                                .read(RegisterInput::Predicate {
                                    register: p,
                                    bit: block * 16 + offset / 8,
                                })
                                .map(|x| x & 1 != 0),
                            _ => None,
                        };
                        let mut read = fixed_data;
                        if let Some(register) = counts
                            && active != Some(false)
                        {
                            control =
                                control.together(Coverage::range(j * step, step).when(active));
                            if known {
                                let value = *count.get_or_insert_with(|| {
                                    self.values.read(RegisterInput::VectorElement {
                                        register,
                                        index: (block * (128 / step) + j) as usize,
                                        bytes: (step / 8) as u8,
                                    })
                                });
                                read = shift.data(width, value, signed, rounded);
                            }
                        }
                        if guard.is_some() {
                            if reverse {
                                control = control.together(full.shifted(offset));
                                read = read.when(active);
                            } else {
                                read = match active {
                                    Some(true) => read,
                                    Some(false) => full,
                                    None => read.either(full),
                                };
                            }
                        }
                        src = src.together(read.shifted(offset));
                    }
                }
                let mut terms = [(None, Coverage::default()); 3];
                if old != Coverage::default() {
                    terms[0] = (
                        Some(dest),
                        (0..128 / width).fold(Coverage::default(), |a, k| {
                            a.together(old.shifted(k * width))
                        }),
                    );
                }
                for (t, r) in terms[1..].iter_mut().zip(data.registers()) {
                    *t = (Some(Storage::Register(r.register)), src);
                }
                if let Some(register) = counts {
                    terms[2] = (Some(Storage::Register(register)), control);
                }
                terms
            };
            if dynamic {
                for j in 0..common / 16 {
                    for mut term in fixed(chunk(j, true), false, lengths) {
                        term.bits.as_mut().unwrap().first += 128 * j;
                        emit(term.into());
                    }
                }
            }
            if !dynamic || vl.is_none() {
                let first = if dynamic { common * 8 } else { 0 };
                let ls = if dynamic {
                    VectorLengths::above(common)
                } else {
                    lengths
                };
                for term in fixed(chunk(0, false), false, ls) {
                    repeat(term, first, &mut emit)
                }
            }
        }
        emit(RegisterAccess {
            storage: dest,
            access: Access::Write,
            bits: None,
            lengths,
        });
    }

    fn segments(&self, op: Operation, mut emit: impl FnMut(RegisterAccess)) {
        let inst = self.instruction;
        let vl = self.mode.vl_bytes;
        let lengths = VectorLengths::current(vl);
        let mut ops = inst.operands();
        let dest = ops.next().unwrap().group();
        let mut role = |r, access, bits, lengths| {
            emit(RegisterAccess {
                storage: Storage::Register(r),
                access,
                bits,
                lengths,
            })
        };
        match op {
            Operation::Segment(inputs) => {
                let mut terms = [(None, Coverage::default()); 4];
                let mut sources = terms.iter_mut();
                for (j, o) in inst.operands().enumerate() {
                    if !matches!(o, Operand::Register(_) | Operand::List(_)) {
                        continue;
                    }
                    let rule = inputs.get(j).copied().unwrap_or(Segment::All);
                    if matches!(rule, Segment::None) {
                        continue;
                    }
                    for r in o.group().registers() {
                        let bits = if matches!(rule, Segment::All) {
                            Coverage::all(u128::MAX)
                        } else {
                            let unit = shape(r).0;
                            match rule {
                                Segment::Indexed(n) => {
                                    let size = unit * n;
                                    Coverage::range(u32::from(r.index().unwrap()) * size, size)
                                }
                                Segment::Carry => Coverage::lanes(unit, unit + 1, 2 * unit, 128),
                                Segment::Even => Coverage::lanes(0, unit, 2 * unit, 128),
                                Segment::Odd => Coverage::lanes(unit, 2 * unit, 2 * unit, 128),
                                Segment::Rotated => {
                                    let Some(Operand::Immediate(angle)) = inst.operand(3) else {
                                        unreachable!()
                                    };
                                    let first = (angle as u32 / 90 % 2) * unit;
                                    Coverage::lanes(first, first + unit, 2 * unit, 128)
                                }
                                _ => unreachable!(),
                            }
                        };
                        *sources.next().unwrap() = (Some(Storage::Register(r.register)), bits);
                    }
                }
                for term in fixed(terms, false, lengths) {
                    repeat(term, 0, &mut emit);
                }
            }
            Operation::Key => {
                let Some(Operand::Register(key)) = ops.nth(1) else {
                    unreachable!()
                };
                for r in dest.registers() {
                    role(r.register, Access::Read, None, lengths);
                }
                if !dest.registers().any(|r| r.register == key.register) {
                    let index = u32::from(key.index().unwrap());
                    for (ls, step) in lengths.groups(|n| n.min(64) * 8) {
                        let first = index * 128 % step;
                        role(
                            key.register,
                            Access::Read,
                            Some(Selection::Elements {
                                first,
                                size: 128,
                                stride: step,
                            }),
                            ls,
                        );
                    }
                }
            }
            Operation::Blend => {
                let mut next = || match ops.next().unwrap() {
                    Operand::Register(r) => r.register,
                    _ => unreachable!(),
                };
                let (a, b, mask) = (next(), next(), next());
                role(mask, Access::Read, None, lengths);
                if a == b {
                    if a != mask {
                        role(a, Access::Read, None, lengths);
                    }
                } else {
                    let common = vl.unwrap_or(16);
                    for j in 0..common / 16 {
                        let mut pair = [Coverage::default(); 2];
                        for k in 0..128 {
                            let active = self
                                .values
                                .read(RegisterInput::Vector {
                                    register: mask,
                                    bit: j * 128 + k,
                                })
                                .map(|v| v & 1 != 0);
                            let bit = Coverage::range(k, 1);
                            pair[0] = pair[0].together(bit.when(active));
                            pair[1] = pair[1].together(bit.when(active.map(|v| !v)));
                        }
                        for (r, data) in [a, b].into_iter().zip(pair) {
                            if r == mask {
                                continue;
                            }
                            for (conditional, mut range) in data.runs() {
                                range.first += 128 * j;
                                role(
                                    r,
                                    if conditional {
                                        Access::ConditionalRead
                                    } else {
                                        Access::Read
                                    },
                                    Some(Selection::Fixed(range)),
                                    lengths,
                                );
                            }
                        }
                    }
                    if vl.is_none() {
                        for r in [a, b].into_iter().filter(|&r| r != mask) {
                            role(
                                r,
                                Access::ConditionalRead,
                                Some(Selection::VectorTail { first: 128 }),
                                VectorLengths::above(16),
                            );
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
        for r in dest.registers() {
            emit(RegisterAccess {
                storage: Storage::Register(r.register),
                access: Access::Write,
                lengths,
                bits: None,
            });
        }
    }

    pub(super) fn simd(&self, op: Operation, mut emit: impl FnMut(RegisterAccess)) {
        if matches!(
            op,
            Operation::Group { .. } | Operation::GroupNarrow | Operation::GroupShift(_)
        ) {
            return self.group(op, emit);
        }
        if matches!(op, Operation::Scalable { .. }) {
            self.scalable_shift(op, emit);
            return;
        }
        if matches!(
            op,
            Operation::Segment(_) | Operation::Key | Operation::Blend
        ) {
            self.segments(op, emit);
            return;
        }
        let i = self.instruction;
        let lengths = VectorLengths::current(self.mode.vl_bytes);
        let Operand::Register(d) = i.operand(0).unwrap() else {
            unreachable!()
        };
        let (unit, total) = shape(d);
        let vector = |r: RegOperand| r.register.root().unwrap();
        let dest = Storage::Register(vector(d));
        let mut terms = [(None, Coverage::default()); 4];
        let mut qc = false;
        if let Operation::Read(inputs, saturate) = op {
            for (j, usage) in inputs.into_iter().enumerate() {
                if matches!(usage, Input::None) {
                    continue;
                }
                let Operand::Register(r) = i.operand(j).unwrap() else {
                    unreachable!()
                };
                terms[j] = (Some(Storage::Register(vector(r))), usage.read(r));
            }
            qc = saturate;
        } else {
            let (Some(Operand::Register(a)), Some(Operand::Register(b))) =
                (i.operand(1), i.operand(2))
            else {
                unreachable!()
            };
            let (n, m) = (vector(a), vector(b));
            let (mut left, mut right) = (Coverage::default(), Coverage::default());
            match op {
                Operation::Group { .. }
                | Operation::GroupNarrow
                | Operation::GroupShift(_)
                | Operation::Read(..)
                | Operation::Segment(_)
                | Operation::Key
                | Operation::Blend
                | Operation::Scalable { .. } => {
                    unreachable!()
                }
                Operation::Half(upper) => {
                    left = Coverage::range(u32::from(upper) * total / 2, total / 2);
                    right = left;
                }
                Operation::Alternate(odd) => {
                    let start = unit * u32::from(odd);
                    left = Coverage::lanes(start, start + unit, unit * 2, total);
                    right = left;
                }
                Operation::Extract => {
                    let Some(Operand::Immediate(offset)) = i.operand(3) else {
                        unreachable!()
                    };
                    let offset = offset as u32 * 8;
                    left = Coverage::range(offset, total - offset);
                    right = Coverage::range(0, offset);
                }
                Operation::Select { mask_dest, invert } => {
                    let (mask, other) = if mask_dest {
                        (vector(d), m)
                    } else {
                        (m, vector(d))
                    };
                    terms[0] = (Some(Storage::Register(mask)), Coverage::range(0, total));
                    if n == other {
                        left = Coverage::range(0, total);
                    } else {
                        for bit in 0..total {
                            let take = self
                                .values
                                .read(RegisterInput::Vector {
                                    register: mask,
                                    bit,
                                })
                                .map(|v| (v & 1 != 0) ^ invert);
                            let selected = Coverage::range(bit, 1);
                            left = left.together(selected.when(take));
                            right = right.together(selected.when(take.map(|t| !t)));
                        }
                    }
                    terms[2] = (Some(Storage::Register(other)), right);
                }
                Operation::Shift {
                    signed,
                    rounded,
                    saturate,
                } => {
                    right = Coverage::lanes(0, 8, unit, total);
                    for j in 0..total / unit {
                        let first = j * unit;
                        let count = self
                            .values
                            .read(RegisterInput::VectorElement {
                                register: m,
                                index: first as usize / 8,
                                bytes: 1,
                            })
                            .map(|v| v as i8);
                        qc |= saturate && count.is_none_or(|k| k > 0);
                        let bits = shifted(unit, count.map(i64::from), signed, rounded, saturate);
                        left = left.together(bits.shifted(first));
                    }
                }
            }
            terms[1] = (Some(Storage::Register(n)), left);
            if terms[2].0.is_none() {
                terms[2] = (Some(Storage::Register(m)), right);
            }
        }
        fixed(terms, false, lengths)
            .map(Into::into)
            .for_each(&mut emit);
        emit(RegisterAccess {
            storage: dest,
            access: Access::Write,
            lengths,
            bits: None,
        });
        if qc {
            emit(RegisterAccess {
                storage: Storage::System(SysReg::FPSR),
                access: Access::ConditionalWrite,
                lengths,
                bits: Some(Selection::Fixed(Runs {
                    first: generated::registers::QC,
                    size: 1,
                    count: 1,
                    stride: 0,
                })),
            });
        }
    }
}
