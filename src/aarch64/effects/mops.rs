use super::general::Field;
use super::ranges::Control;
use super::{
    Access, Effects, FlagEffects, Register, RegisterAccess, RegisterInput, RegisterValues, Storage,
    VectorLengths, cpu,
};
use crate::aarch64::{
    Flag, MemoryAccess, MemoryAddress, MemoryDirection, MemoryOperation, MemoryOrder, MemoryRange,
};
use MopsStage::*;
use core::num::NonZeroU64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::aarch64) enum Kind {
    Cpy,
    Cpyf,
    Set,
    Setg,
    Setgo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MopsStage {
    Prologue,
    Main,
    Epilogue,
}

/// Direction of progress and the end of the remaining interval held in the pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MopsCursor {
    ForwardFromStart,
    ForwardFromEnd,
    BackwardFromStart,
    BackwardFromEnd,
}

/// One contiguous interval of data or tagged granules, measured in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MopsRegion {
    pub start: u64,
    pub bytes: u64,
    pub conditional: bool,
}

/// Shared by both sides of a copy or both stores of a tagged fill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MopsProgress {
    pub stage: MopsStage,
    pub count: Register,
    /// Byte count before this stage, after architectural saturation.
    pub remaining: Option<NonZeroU64>,
    pub step: u8,
    cursors: u8,
}

impl MopsCursor {
    fn offset(self, remaining: Option<NonZeroU64>, bytes: Option<u64>) -> Option<i64> {
        Some(match self {
            Self::ForwardFromStart => 0,
            Self::ForwardFromEnd => -(remaining?.get() as i64),
            Self::BackwardFromStart => (remaining?.get() - bytes?) as i64,
            Self::BackwardFromEnd => -(bytes? as i64),
        })
    }
}

impl MopsProgress {
    pub fn cursors(self) -> impl Iterator<Item = MopsCursor> + Clone {
        use MopsCursor::*;
        // Start offsets in order for any progress k in 0..=remaining.
        [
            ForwardFromEnd,
            BackwardFromEnd,
            ForwardFromStart,
            BackwardFromStart,
        ]
        .into_iter()
        .filter(move |&c| self.cursors & (1 << c as u8) != 0)
    }

    /// Bytes processed on normal completion, given the raw post-instruction count.
    pub fn processed(self, after: u64) -> Option<u64> {
        let left = (after as i64).unsigned_abs();
        if (self.stage == Epilogue && left != 0) || !left.is_multiple_of(self.step.into()) {
            return None;
        }
        self.remaining?.get().checked_sub(left)
    }

    pub(super) fn offset(self) -> Option<i64> {
        let bytes = self
            .remaining
            .filter(|_| self.stage == Epilogue)
            .map(NonZeroU64::get);
        let mut offsets = self.cursors().map(|c| c.offset(self.remaining, bytes));
        let first = offsets.next()??;
        offsets.all(|o| o == Some(first)).then_some(first)
    }

    /// Resolve a stage with known progress. Regions shared by every possible
    /// cursor are unconditional. Their order describes addresses, not transactions.
    pub fn regions(self, pointer: u64, bytes: u64) -> Option<impl Iterator<Item = MopsRegion>> {
        let remaining = self.remaining?.get();
        if bytes > remaining
            || (self.stage == Epilogue && bytes != remaining)
            || !bytes.is_multiple_of(self.step.into())
        {
            return None;
        }
        // Every candidate interval has the same length. Only the two innermost
        // endpoints can delimit a region common to all cursors.
        let mut starts = self
            .cursors()
            .map(|c| c.offset(self.remaining, Some(bytes)).unwrap());
        let low = starts.next()?;
        let high = starts.clone().last().unwrap_or(low);
        let end = low + bytes as i64;
        let mut regions = [None; 4];
        let mut add = |i, from: i64, to: i64, conditional| {
            if from < to {
                regions[i] = Some(MopsRegion {
                    start: pointer.wrapping_add_signed(from),
                    bytes: from.abs_diff(to),
                    conditional,
                });
            }
        };
        if high < end {
            add(0, low, high, true);
            add(1, high, end, false);
            add(2, end, high + bytes as i64, true);
        } else {
            let (mut start, mut stop) = (low, end);
            let mut i = 0;
            for s in starts {
                if s > stop {
                    add(i, start, stop, true);
                    i += 1;
                    start = s;
                }
                stop = s + bytes as i64;
            }
            add(i, start, stop, true);
        }
        Some(regions.into_iter().flatten())
    }
}

#[derive(Clone, Copy)]
pub(in crate::aarch64) struct Mops {
    pub kind: Kind,
    pub stage: MopsStage,
}

fn flag(values: &impl RegisterValues, flag: Flag) -> Option<bool> {
    values.read(RegisterInput::Flag(flag)).map(|n| n & 1 != 0)
}

impl Mops {
    fn count(word: u32) -> Register {
        Field::X(5).register(word)
    }

    fn progress(self, word: u32, values: &impl RegisterValues) -> Option<MopsProgress> {
        use MopsCursor::*;
        let count = Self::count(word);
        let read = |r| values.read(RegisterInput::Register(r));
        let raw = read(count);
        if raw == Some(0) {
            return None;
        }
        let tagged = matches!(self.kind, Kind::Setg | Kind::Setgo);
        let step = if tagged { 16 } else { 1 };
        let maximum = match self.kind {
            Kind::Cpy => 0x007f_ffff_ffff_ffff,
            Kind::Setg | Kind::Setgo => 0x7fff_ffff_ffff_fff0,
            _ => i64::MAX as u64,
        };
        let remaining = raw.map(|n| {
            if self.stage == Prologue {
                n.min(maximum)
            } else {
                (n as i64).unsigned_abs()
            }
        });
        if remaining.is_some_and(|n| n > maximum || !n.is_multiple_of(step.into())) {
            return None;
        }
        let mut cursors = 0;
        let mut include = |c: MopsCursor| cursors |= 1 << c as u8;
        if self.stage == Prologue {
            let backward = if self.kind != Kind::Cpy {
                Some(false)
            } else {
                remaining.and_then(|n| {
                    let dst = read(Field::X(0).register(word))? & 0x00ff_ffff_ffff_ffff;
                    let src = read(Field::X(16).register(word))? & 0x00ff_ffff_ffff_ffff;
                    (src != dst && src.abs_diff(dst) < n).then_some(src < dst)
                })
            };
            if backward != Some(true) {
                include(ForwardFromStart)
            }
            if backward != Some(false) {
                include(BackwardFromStart)
            }
        } else {
            let negative = raw.map(|n| (n as i64) < 0);
            let option_b = flag(values, Flag::C);
            if option_b != Some(true) {
                if negative != Some(false) {
                    include(ForwardFromEnd)
                }
                if self.kind == Kind::Cpy && negative != Some(true) {
                    include(BackwardFromStart)
                }
            }
            if option_b != Some(false) && negative != Some(true) {
                let backward = if self.kind == Kind::Cpy {
                    flag(values, Flag::N)
                } else {
                    Some(false)
                };
                if backward != Some(true) {
                    include(ForwardFromStart)
                }
                if backward != Some(false) {
                    include(BackwardFromEnd)
                }
            }
        }
        (cursors != 0).then_some(MopsProgress {
            stage: self.stage,
            count,
            remaining: remaining.and_then(NonZeroU64::new),
            step,
            cursors,
        })
    }

    pub(super) fn memory<V: RegisterValues, C: ?Sized>(
        self,
        e: &Effects<'_, V, C>,
        emit: &mut dyn FnMut(MemoryAccess),
    ) {
        let word = e.instruction.fields;
        let Some(progress) = self.progress(word, &e.values) else {
            return;
        };
        let direction = MemoryDirection {
            order: MemoryOrder::Relaxed,
            conditional: self.stage != Epilogue || progress.remaining.is_none(),
        };
        let mut visit = |field: Field, range, load: bool| {
            emit(MemoryAccess {
                address: MemoryAddress::Bulk {
                    base: field.register(word),
                    progress,
                },
                range,
                operation: MemoryOperation::Transfer,
                atomic_to_zero: false,
                read: load.then_some(direction),
                write: (!load).then_some(direction),
                lengths: VectorLengths::current(e.env.vl_bytes),
            })
        };
        if matches!(self.kind, Kind::Cpy | Kind::Cpyf) {
            visit(Field::X(16), MemoryRange::BulkData, true);
        }
        if self.kind != Kind::Setgo {
            visit(Field::X(0), MemoryRange::BulkData, false);
        }
        if matches!(self.kind, Kind::Setg | Kind::Setgo) {
            visit(Field::X(0), MemoryRange::BulkTags, false);
        }
    }

    fn controls(
        self,
        word: u32,
        values: &impl RegisterValues,
        pointers: bool,
    ) -> (FlagEffects, Option<bool>) {
        if self.stage == Prologue {
            return (FlagEffects::masks(0, 15), Some(true));
        }
        let both = self.kind == Kind::Cpy;
        let option_b = if pointers || both {
            flag(values, Flag::C)
        } else {
            None
        };
        let mut flags = FlagEffects::possible_read(if both && option_b != Some(false) {
            10
        } else {
            2
        });
        // Normal completion of an epilogue consumes the entire remainder.
        if self.stage == Epilogue
            && values
                .read(RegisterInput::Register(Self::count(word)))
                .is_some_and(|n| n != 0)
        {
            flags.conditional_read = if both && option_b.is_none() {
                Flag::N.mask()
            } else {
                0
            };
        }
        // Arm R24482 permits CPYE to change both pointers even under option A.
        let write = if both && self.stage == Epilogue && option_b != Some(true) {
            None
        } else {
            option_b
        };
        (flags, write)
    }

    pub(super) fn flags(self, word: u32, values: &impl RegisterValues) -> FlagEffects {
        self.controls(word, values, false).0
    }

    pub(super) fn registers<V: RegisterValues, C: cpu::Target + ?Sized>(
        self,
        e: &Effects<'_, V, C>,
        emit: &mut dyn FnMut(RegisterAccess),
    ) {
        let word = e.instruction.fields;
        let lengths = VectorLengths::current(e.env.vl_bytes);
        let (flags, pointers) = self.controls(word, &e.values, true);
        let control = Control {
            flags,
            ..Control::default()
        };
        control
            .accesses(lengths)
            .chain(e.general())
            .map(Into::into)
            .for_each(&mut *emit);
        let mut write = |reg, access| {
            emit(RegisterAccess {
                storage: Storage::Register(reg),
                bits: None,
                lengths,
                access,
            })
        };
        write(Self::count(word), Access::Write);
        if pointers != Some(false) {
            let access = if pointers.is_some() {
                Access::Write
            } else {
                Access::ConditionalWrite
            };
            write(Field::X(0).register(word), access);
            if matches!(self.kind, Kind::Cpy | Kind::Cpyf) {
                write(Field::X(16).register(word), access);
            }
        }
    }
}
