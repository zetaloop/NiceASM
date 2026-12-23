use super::{
    Effects, FlagEffects, RegisterValues, Storage, SysReg, generated, generated::registers::LENGTHS,
};
use crate::Runs;
use crate::aarch64::{Arrangement, ArraySlice, Operand, Register, Tile, TileSlice, cpu};

pub use crate::arm::Access;

/// Applicable values of the current vector length, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VectorLengths(pub(super) u8);

impl VectorLengths {
    pub const ALL: Self = Self(u8::MAX >> (u8::BITS as usize - LENGTHS.len()));

    pub(super) fn current(vl: Option<u32>) -> Self {
        match vl {
            None => Self::ALL,
            Some(bytes) => Self(
                LENGTHS
                    .iter()
                    .position(|&n| n == bytes)
                    .map_or(0, |i| 1 << i),
            ),
        }
    }

    pub fn contains(self, bytes: u32) -> bool {
        self.0 & Self::current(Some(bytes)).0 != 0
    }

    pub fn iter(self) -> impl Iterator<Item = u32> {
        LENGTHS
            .into_iter()
            .enumerate()
            .filter_map(move |(i, n)| (self.0 & (1 << i) != 0).then_some(n))
    }

    pub(super) fn above(bytes: u32) -> Self {
        Self(Self::ALL.0 & (u8::MAX << LENGTHS.partition_point(|&n| n <= bytes)))
    }

    pub(super) fn groups<T: Eq>(self, value: impl Fn(u32) -> T) -> impl Iterator<Item = (Self, T)> {
        self.group_bits(move |bit| value(LENGTHS[bit.trailing_zeros() as usize]))
    }

    pub(super) fn group_bits<T: Eq>(
        mut self,
        value: impl Fn(u8) -> T,
    ) -> impl Iterator<Item = (Self, T)> {
        core::iter::from_fn(move || {
            if self.0 == 0 {
                return None;
            }
            let mut matched = self.0.isolate_lowest_one();
            let v = value(matched);
            let mut rest = self.0 ^ matched;
            while rest != 0 {
                let bit = rest.isolate_lowest_one();
                if value(bit) == v {
                    matched |= bit;
                }
                rest ^= bit;
            }
            self.0 ^= matched;
            Some((Self(matched), v))
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegisterAccess<B = Selection> {
    pub storage: Storage,
    pub access: Access,
    /// Current vector lengths for which this access applies.
    pub lengths: VectorLengths,
    /// `None` denotes the entire currently visible register.
    pub bits: Option<B>,
}

/// Which register bits an instruction accesses, including ranges that depend on vector lengths or register indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Selection {
    Fixed(Runs),
    VectorHalf {
        upper: bool,
        predicate: bool,
        element: Arrangement,
    },
    Alternating {
        odd: bool,
        predicate: bool,
        element: Arrangement,
    },
    VectorLane {
        index: u8,
        element: Arrangement,
    },
    SegmentLane {
        index: u8,
        element: Arrangement,
    },
    VectorTail {
        first: u32,
    },
    PredicateBits {
        first: u32,
        stride: u32,
    },
    /// Repeated fields starting at `first`, at the given bit stride.
    Elements {
        first: u32,
        size: u32,
        stride: u32,
    },
    /// A ZA slice index uses the low log2(SVL / element width) bits.
    SliceIndex {
        element: Arrangement,
        above: Option<u32>,
    },
    CounterCount,
    /// Low bits selecting an element of the current vector.
    VectorIndex(Arrangement),
    Tile(Tile),
    Slices(TileSlice),
    TileElements {
        slice: TileSlice,
        first: u32,
        count: Option<u32>,
        svl: Option<u32>,
    },
    ArraySlice {
        slice: ArraySlice,
        svl: Option<u32>,
    },
}

impl Selection {
    pub(super) fn tile(tile: Tile, svl: Option<u32>) -> Self {
        let selection = Self::Tile(tile);
        match svl {
            Some(n) => Self::Fixed(selection.resolve(0, n, |_| unreachable!()).unwrap()),
            None => selection,
        }
    }
    pub fn resolve(
        self,
        vl_bytes: u32,
        svl_bytes: u32,
        read: impl FnOnce(Register) -> u32,
    ) -> Option<Runs> {
        fn one(first: u32, size: u32) -> Runs {
            Runs {
                first,
                size,
                stride: 0,
                count: 1,
            }
        }
        fn matrix(
            mut bytes: impl ExactSizeIterator<Item = core::ops::Range<usize>>,
        ) -> Option<Runs> {
            let count = u32::try_from(bytes.len()).ok()?;
            let first = bytes.next()?;
            let bit = |n: usize| u32::try_from(n).ok()?.checked_mul(8);
            let stride = match bytes.next() {
                Some(second) => bit(second.start - first.start)?,
                None => 0,
            };
            Some(Runs {
                first: bit(first.start)?,
                size: bit(first.len())?,
                stride,
                count,
            })
        }
        match self {
            Self::Fixed(r) => Some(r),
            Self::Alternating {
                odd,
                predicate,
                element,
            } => {
                let bytes = u32::from(element.element_bytes());
                let size = if predicate { bytes } else { 8 * bytes };
                (vl_bytes != 0 && vl_bytes.is_multiple_of(2 * bytes)).then_some(Runs {
                    first: u32::from(odd) * size,
                    size,
                    stride: 2 * size,
                    count: vl_bytes / (2 * bytes),
                })
            }
            Self::VectorHalf {
                upper,
                predicate,
                element,
            } => {
                let half = if predicate {
                    vl_bytes / 2
                } else {
                    vl_bytes.checked_mul(4)?
                };
                (vl_bytes != 0 && vl_bytes.is_multiple_of(2 * u32::from(element.element_bytes())))
                    .then(|| one(if upper { half } else { 0 }, half))
            }
            Self::VectorLane { index, element } => {
                let bytes = u32::from(element.element_bytes());
                let start = u32::from(index) * bytes;
                (start + bytes <= vl_bytes).then(|| one(start * 8, bytes * 8))
            }
            Self::VectorTail { first } => {
                let end = vl_bytes.checked_mul(8)?;
                (first < end).then(|| one(first, end - first))
            }
            Self::SegmentLane { index, element } => {
                let bytes = u32::from(element.element_bytes());
                let start = u32::from(index) * bytes;
                (start + bytes <= 16 && vl_bytes >= 16 && vl_bytes.is_multiple_of(16)).then_some(
                    Runs {
                        first: start * 8,
                        size: bytes * 8,
                        stride: 128,
                        count: vl_bytes / 16,
                    },
                )
            }
            Self::PredicateBits { first, stride } => {
                (first < vl_bytes && stride != 0).then(|| Runs {
                    first,
                    size: 1,
                    stride,
                    count: (vl_bytes - first).div_ceil(stride),
                })
            }
            Self::Elements {
                first,
                size,
                stride,
            } => {
                let bits = vl_bytes.checked_mul(8)?;
                let last = bits.checked_sub(size)?;
                (first <= last && stride != 0 && bits.is_multiple_of(stride)).then(|| Runs {
                    first,
                    size,
                    stride,
                    count: 1 + (last - first) / stride,
                })
            }
            Self::SliceIndex { element, above } => {
                let n = (svl_bytes / u32::from(element.element_bytes())).checked_ilog2()?;
                match above {
                    Some(end) => (end > n).then(|| one(n, end - n)),
                    None => (n != 0).then(|| one(0, n)),
                }
            }
            Self::CounterCount => {
                let high = vl_bytes.checked_mul(4)?.checked_ilog2()?;
                (4..15).contains(&high).then(|| one(4, high - 3))
            }
            Self::VectorIndex(element) => {
                let n = (vl_bytes / u32::from(element.element_bytes())).checked_ilog2()?;
                (n != 0).then(|| one(0, n))
            }
            Self::TileElements {
                slice,
                first,
                count,
                svl,
            } => {
                let svl_bytes = svl.unwrap_or(svl_bytes);
                let size = u32::from(slice.tile.element().element_bytes()) * 8;
                let count = count.unwrap_or_else(|| (svl_bytes / (size / 8)).saturating_sub(first));
                if count == 0 || first.checked_add(count)? > svl_bytes / (size / 8) {
                    return None;
                }
                let index = if svl_bytes == size / 8 {
                    0
                } else {
                    read(slice.index)
                };
                let r = matrix(slice.byte_ranges(svl_bytes as usize, index)?)?;
                match slice.direction {
                    crate::aarch64::SliceDirection::Horizontal => {
                        Some(one(r.first + first * size, count * size))
                    }
                    crate::aarch64::SliceDirection::Vertical => Some(Runs {
                        first: r.first + first * r.stride,
                        count,
                        ..r
                    }),
                }
            }
            Self::Tile(tile) => {
                let width = svl_bytes as usize;
                matrix(tile.rows(width).map(|row| row * width..(row + 1) * width))
            }
            Self::Slices(slice) => {
                let dim = svl_bytes / u32::from(slice.tile.element().element_bytes());
                let index = if dim == u32::from(slice.count) {
                    0
                } else {
                    read(slice.index)
                };
                matrix(slice.byte_ranges(svl_bytes as usize, index)?)
            }
            Self::ArraySlice { slice, svl } => {
                let n = svl.unwrap_or(svl_bytes);
                let index = if n == u32::from(slice.groups) * u32::from(slice.count) {
                    0
                } else {
                    read(slice.index)
                };
                matrix(slice.byte_ranges(n as usize, index)?)
            }
        }
    }
}

impl RegisterAccess {
    pub fn resolve(
        self,
        vl_bytes: u32,
        svl_bytes: u32,
        read: impl FnOnce(Register) -> u32,
    ) -> Option<RegisterAccess<Runs>> {
        let lengths = VectorLengths::current(Some(vl_bytes));
        if self.lengths.0 & lengths.0 == 0 {
            return None;
        }
        Some(RegisterAccess {
            storage: self.storage,
            access: self.access,
            lengths,
            bits: match self.bits {
                Some(s) => Some(s.resolve(vl_bytes, svl_bytes, read)?),
                None => None,
            },
        })
    }
}

impl From<RegisterAccess<Runs>> for RegisterAccess {
    fn from(a: RegisterAccess<Runs>) -> Self {
        Self {
            storage: a.storage,
            access: a.access,
            lengths: a.lengths,
            bits: a.bits.map(Selection::Fixed),
        }
    }
}

impl<V: RegisterValues, C: cpu::Target + ?Sized> Effects<'_, V, C> {
    /// Visits register accesses on normal completion, including implicit operands.
    /// A storage location can have several disjoint ranges in the same direction.
    pub fn registers(&self, mut emit: impl FnMut(RegisterAccess)) {
        let inst = self.instruction;
        if inst.trace_transfer() {
            self.trace(&mut emit);
            return;
        }
        let mut inputs = cpu::Inputs::default();
        let execution = generated::execution(inst);
        let Some((effects, tables)) = self.executing(&execution, &mut inputs) else {
            return;
        };
        let levels = if let Some(tables) = tables {
            tables.registers(effects.env, &mut emit);
            tables.levels()
        } else {
            0xf
        };
        if effects.system_effects(levels, &mut emit) {
            return;
        }
        let plan = generated::registers::plan(inst.code());
        if plan.control {
            if let Some(op) = execution.gcs {
                op.registers(effects.env, &mut emit);
            }
            if let Some(op) = execution.mops {
                op.registers(&effects, &mut emit);
                return;
            }
            if let Some(rcw) = execution.rcw {
                effects.rcw_masks(rcw, &mut emit);
            }
            generated::registers::control(inst, &self.values)
                .accesses(VectorLengths::current(effects.env.vl_bytes))
                .map(Into::into)
                .for_each(&mut emit);
        }
        if let Some(action) = &plan.extended {
            effects.extended(action, &mut emit, inputs);
        }
        if plan.general {
            effects.general().map(Into::into).for_each(&mut emit);
        }
        if plan.vector
            && let Some(rows) = effects.vector_memory()
        {
            rows.map(Into::into).for_each(emit);
        }
    }

    fn extended(
        &self,
        action: &Extension,
        emit: &mut dyn FnMut(RegisterAccess),
        inputs: cpu::Inputs,
    ) {
        let mut absent = 0;
        if self.cpu.is_some() {
            let used = super::float::optional_fields(self.instruction, action);
            for &(feature, bits) in generated::registers::fp::OPTIONAL {
                if bits & used != 0
                    && inputs.get(feature).unwrap_or_else(|| self.feature(feature)) == Some(false)
                {
                    absent |= bits;
                }
            }
        }
        extended(
            self.instruction,
            self.env,
            self.values.reader(),
            action,
            emit,
            absent,
        );
    }
}

fn extended(
    inst: &crate::aarch64::Instruction,
    env: crate::aarch64::Environment,
    values: &(impl RegisterValues + ?Sized),
    action: &Extension,
    emit: &mut dyn FnMut(RegisterAccess),
    absent: u32,
) {
    inst.effects()
        .with_env(env)
        .with_registers(|r| {
            if let super::RegisterInput::System {
                register: SysReg::FPCR,
                bit,
            } = r
                && absent & (1 << bit) != 0
            {
                return Some(0);
            }
            values.read(r)
        })
        .emit(action, emit, absent);
}

pub(in crate::aarch64) struct Plan {
    pub extended: Option<Extension>,
    pub control: bool,
    pub general: bool,
    pub vector: bool,
}

pub(in crate::aarch64) enum Extension {
    Simd(super::simd::Operation),
    Lookup(super::lookup::Lookup),
    Matrix(super::matrix::Matrix),
    Shift,
    Choice,
    Lanes,
    Address,
    Region,
    PredicateSlice,
    Copy,
    Predicate(super::predicate::Action),
    Ffr,
    System,
    Float(Option<super::float::Merge>),
}

impl<V: RegisterValues> Effects<'_, V> {
    fn emit(&self, action: &Extension, mut emit: &mut dyn FnMut(RegisterAccess), absent: u32) {
        let inst = self.instruction;
        let env = self.env;
        match *action {
            Extension::Simd(op) => self.simd(op, emit),
            Extension::Lookup(op) => self.lookup(op, emit),
            Extension::Matrix(op) => self.matrix_transfer(op, emit, absent),
            Extension::Choice => {
                generated::registers::choice(inst)
                    .unwrap()
                    .registers(env, &self.values, emit)
            }
            Extension::Lanes => {
                if let Some(memory) = self.lanes() {
                    memory.registers(env).for_each(emit);
                }
            }
            Extension::Address => self.address_use().into_iter().flatten().for_each(emit),
            Extension::Region => self.region().into_iter().flatten().for_each(emit),
            Extension::PredicateSlice => {
                self.predicate_slice().into_iter().flatten().for_each(emit)
            }
            Extension::Copy => self
                .element_copy()
                .into_iter()
                .flatten()
                .map(Into::into)
                .for_each(emit),
            Extension::Predicate(op) => self.predicate(op, absent, emit),
            Extension::Ffr => self.ffr().into_iter().flatten().for_each(emit),
            Extension::System => {
                if let Some(transfer) = self.transfer() {
                    transfer.registers().map(Into::into).for_each(emit);
                }
            }
            Extension::Float(ref merge) => {
                self.floating(&mut emit, absent, merge.is_some());
                if let Some(rule) = merge
                    && let Some(rows) = self.scalar_float(rule)
                {
                    rows.map(Into::into).for_each(emit);
                }
            }
            Extension::Shift => {
                let (old, source, saturate) = generated::registers::shift(inst).unwrap();
                let lengths = VectorLengths::current(env.vl_bytes);
                let vector = |number| {
                    Storage::Register(Register {
                        class: crate::aarch64::RegisterClass::Z,
                        number,
                    })
                };
                let d = vector((inst.fields & 31) as u8);
                let n = vector(((inst.fields >> 5) & 31) as u8);
                fixed([(Some(d), old), (Some(n), source)], false, lengths)
                    .map(Into::into)
                    .for_each(&mut emit);
                emit(RegisterAccess {
                    storage: d,
                    access: Access::Write,
                    lengths,
                    bits: None,
                });
                if saturate {
                    emit(RegisterAccess {
                        storage: Storage::System(SysReg::FPSR),
                        access: Access::ConditionalWrite,
                        lengths,
                        bits: Some(Selection::Fixed(Runs {
                            first: generated::registers::QC,
                            size: 1,
                            stride: 0,
                            count: 1,
                        })),
                    });
                }
            }
        }
    }
}

#[derive(Default)]
pub(in crate::aarch64) struct Control {
    pub flags: FlagEffects,
    pub first: Option<u32>,
    pub write: bool,
    pub taken: Option<bool>,
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn region(&self) -> Option<impl Iterator<Item = RegisterAccess>> {
        let inst = self.instruction;
        let mut sources = inst.operands();
        let Operand::Register(dest) = sources.next()? else {
            return None;
        };
        let Operand::Register(src) = sources.next()? else {
            return None;
        };
        let region = generated::registers::region(inst.code(), src)?;
        let mut lengths = VectorLengths::current(self.env.vl_bytes);
        let mut reads = lengths;
        match region {
            Selection::VectorHalf { element, .. } | Selection::Alternating { element, .. } => {
                lengths.0 &= VectorLengths::above(2 * u32::from(element.element_bytes()) - 1).0;
                reads = lengths;
            }
            Selection::VectorLane { element, index } => {
                reads.0 &= VectorLengths::above(
                    (u32::from(index) + 1) * u32::from(element.element_bytes()) - 1,
                )
                .0;
            }
            _ => (),
        }
        let bits = match self.env.vl_bytes {
            Some(n) if reads.0 != 0 => {
                Selection::Fixed(region.resolve(n, 0, |_| unreachable!())?)
            }
            _ => region,
        };
        let second = match sources.next() {
            Some(Operand::Register(r)) if r.register != src.register => Some(r.register),
            _ => None,
        };
        let read = [Some(src.register), second]
            .into_iter()
            .flatten()
            .take_while(move |_| reads.0 != 0)
            .map(move |r| RegisterAccess {
                storage: Storage::Register(r),
                access: Access::Read,
                lengths: reads,
                bits: Some(bits),
            });
        Some(read.chain((lengths.0 != 0).then_some(RegisterAccess {
            storage: Storage::Register(dest.register),
            access: Access::Write,
            lengths,
            bits: None,
        })))
    }
}

impl Control {
    pub(super) fn accesses(
        self,
        lengths: VectorLengths,
    ) -> impl Iterator<Item = RegisterAccess<Runs>> {
        let Control {
            flags: f,
            first,
            write,
            taken,
        } = self;
        let nzcv = Storage::System(SysReg::NZCV);
        let flags = Coverage {
            certain: u128::from(f.read & !f.conditional_read),
            possible: f.read.into(),
        };
        let reads = flags.accesses(nzcv, false, lengths);
        let writes = Coverage::all(f.written.into()).accesses(nzcv, true, lengths);
        let source = first
            .filter(|_| taken != Some(false))
            .map(move |low| RegisterAccess {
                lengths,
                storage: Storage::Pc,
                access: if taken.is_some() {
                    Access::Read
                } else {
                    Access::ConditionalRead
                },
                bits: (low != 0).then_some(Runs {
                    first: low,
                    size: 64 - low,
                    count: 1,
                    stride: 0,
                }),
            });
        let pc = (write && taken != Some(false)).then_some(RegisterAccess {
            lengths,
            storage: Storage::Pc,
            access: if taken.is_some() {
                Access::Write
            } else {
                Access::ConditionalWrite
            },
            bits: None,
        });
        reads.chain(source).chain(writes).chain(pc)
    }
}

/// Bits accessed in a single direction in one fixed register or vector element.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(in crate::aarch64) struct Coverage {
    certain: u128,
    possible: u128,
}

impl Coverage {
    pub(super) fn shifted(self, by: u32) -> Self {
        Self {
            certain: self.certain << by,
            possible: self.possible << by,
        }
    }

    pub(super) fn sequence(
        chunks: impl Iterator<Item = Self> + Clone,
    ) -> impl Iterator<Item = (Access, Runs)> {
        [Access::Read, Access::ConditionalRead]
            .into_iter()
            .flat_map(move |access| {
                let mut masks = chunks.clone().map(move |c| match access {
                    Access::Read => c.certain,
                    _ => c.possible & !c.certain,
                });
                let mut offset = 0;
                let mut mask = masks.next().unwrap_or(0);
                let ranges = core::iter::from_fn(move || {
                    while mask == 0 {
                        mask = masks.next()?;
                        offset += 128;
                    }
                    let start = mask.trailing_zeros();
                    let first = offset + start;
                    let mut end = start + (mask >> start).trailing_ones();
                    while end == 128 {
                        offset += 128;
                        mask = masks.next().unwrap_or(0);
                        end = mask.trailing_ones();
                    }
                    mask &= u128::MAX << end;
                    Some(first..offset + end)
                });
                Runs::group(ranges).map(move |r| (access, r))
            })
    }

    pub(in crate::aarch64) fn lanes(first: u32, end: u32, mut stride: u32, total: u32) -> Self {
        let mut pattern = Self::range(first, end - first).certain;
        while stride < total {
            pattern |= pattern << stride;
            stride *= 2;
        }
        Self::all(pattern)
    }

    pub(in crate::aarch64) const fn all(bits: u128) -> Self {
        Self {
            certain: bits,
            possible: bits,
        }
    }

    pub(in crate::aarch64) const fn range(first: u32, size: u32) -> Self {
        if size == 0 {
            return Self::all(0);
        }
        Self::all((u128::MAX >> (128 - size)) << first)
    }

    pub(in crate::aarch64) const fn outside(width: u32, first: u32, size: u32) -> Self {
        Self::all(Self::range(0, width).certain & !Self::range(first, size).certain)
    }

    pub(in crate::aarch64) const fn optional(size: u32) -> Self {
        Self::range(0, size).either(Self::all(0))
    }

    pub(super) const fn when(self, taken: Option<bool>) -> Self {
        match taken {
            Some(true) => self,
            Some(false) => Self::all(0),
            None => self.either(Self::all(0)),
        }
    }

    pub(super) const fn together(self, other: Self) -> Self {
        Self {
            certain: self.certain | other.certain,
            possible: self.possible | other.possible,
        }
    }

    pub(super) const fn either(self, other: Self) -> Self {
        Self {
            certain: self.certain & other.certain,
            possible: self.possible | other.possible,
        }
    }

    pub(super) fn runs(self) -> impl Iterator<Item = (bool, Runs)> {
        Runs::from_mask(self.certain)
            .map(|r| (false, r))
            .chain(Runs::from_mask(self.possible & !self.certain).map(|r| (true, r)))
    }

    pub(super) fn accesses(
        self,
        storage: Storage,
        write: bool,
        lengths: VectorLengths,
    ) -> impl Iterator<Item = RegisterAccess<Runs>> {
        self.runs().map(move |(conditional, bits)| RegisterAccess {
            storage,
            lengths,
            access: match (write, conditional) {
                (false, false) => Access::Read,
                (false, true) => Access::ConditionalRead,
                (true, false) => Access::Write,
                (true, true) => Access::ConditionalWrite,
            },
            bits: Some(bits),
        })
    }
}

/// Sources on the same path add their bits; access to one storage does not partition another.
pub(super) fn fixed(
    terms: impl AsRef<[(Option<Storage>, Coverage)]>,
    write: bool,
    lengths: VectorLengths,
) -> impl Iterator<Item = RegisterAccess<Runs>> {
    (0..terms.as_ref().len())
        .filter_map(move |i| {
            let terms = terms.as_ref();
            let (storage, bits) = terms[i];
            if terms[..i].iter().any(|&(s, _)| s == storage) {
                return None;
            }
            Some((
                storage?,
                terms[i + 1..]
                    .iter()
                    .filter(|(s, _)| *s == storage)
                    .fold(bits, |all, (_, more)| all.together(*more)),
            ))
        })
        .flat_map(move |(storage, bits)| bits.accesses(storage, write, lengths))
}
