use super::generated::registers::{self, LENGTHS};
use super::memory::{
    MemoryAccess, MemoryAddress, MemoryDirection, MemoryOperation, MemoryOrder, MemoryRange,
    VectorUnit,
};
use super::predicate::{CounterLanes, MIN_PL, Predicate};
use super::ranges::{Access, Coverage, RegisterAccess, Selection, VectorLengths};
use super::{Effects, Environment, RegisterInput, RegisterValues, Storage};
use crate::aarch64::{
    Arrangement, Memory, ModifierKind, Offset, Operand, RegOperand, Register, RegisterClass, Runs,
    TileSlice,
};

pub(in crate::aarch64) enum Use {
    Load,
    FirstFault,
    NonFault,
    Store,
    Prefetch,
}

pub(in crate::aarch64) struct Lanes {
    pub step: u32,
    pub bits: u32,
    pub registers: u8,
    pub broadcast: bool,
    pub limit: Option<u32>,
    pub usage: Use,
    pub check_sp: bool,
}

impl Lanes {
    fn mask(
        &self,
        values: &impl RegisterValues,
        control: Register,
        env: Environment,
    ) -> Option<(Predicate, VectorLengths)> {
        let mut lengths = VectorLengths::current(env.vl_bytes);
        if let Some(limit) = self.limit {
            lengths.0 &= VectorLengths::above(limit - 1).0;
        }
        if lengths.0 == 0 {
            return None;
        }
        let vl = self.limit.or(env.vl_bytes);
        let root = control.root()?;
        let mask = if control.class() == RegisterClass::PN {
            Predicate::counter(values, root, vl, true)
        } else {
            Predicate::mask(values, root, vl.unwrap_or(MIN_PL), self.step, 0)
        };
        Some((mask, lengths))
    }

    pub(super) fn memory<V: RegisterValues, C: ?Sized>(
        &self,
        effects: &Effects<'_, V, C>,
        emit: &mut dyn FnMut(MemoryAccess),
    ) {
        if matches!(self.usage, Use::Prefetch) {
            return;
        }
        let (control, memory) = registers::lane_address(effects.instruction).unwrap();
        let env = effects.env;
        let Some((mut mask, lengths)) = self.mask(&effects.values, control, env) else {
            return;
        };
        let bytes = (self.bits / 8) as u16;
        let store = matches!(self.usage, Use::Store);
        let vl = self.limit.or(env.vl_bytes);
        // MemNF may suppress any access. Only the first active LDFF1 lane uses Mem.
        if let Predicate::Mask { set, clear } = &mut mask
            && matches!(self.usage, Use::FirstFault | Use::NonFault)
        {
            let mut first = matches!(self.usage, Use::FirstFault);
            for (certain, &off) in set.iter_mut().zip(clear.iter()) {
                *certain &= if first {
                    (!off).isolate_lowest_one()
                } else {
                    0
                };
                first &= off == u64::MAX;
            }
        }
        let mut visit = |address, range, lengths, conditional| {
            let direction = MemoryDirection {
                order: MemoryOrder::Relaxed,
                conditional,
            };
            let access = MemoryAccess {
                address,
                range,
                lengths,
                operation: MemoryOperation::Transfer,
                atomic_to_zero: false,
                read: (!store).then_some(direction),
                write: store.then_some(direction),
            };
            if let Some(access) = access.at(env) {
                emit(access)
            }
        };
        if self.broadcast {
            for (applicable, active) in lengths.groups(|n| mask.any(n, self.step)) {
                if active != Some(false) {
                    visit(
                        MemoryAddress::Base(memory),
                        MemoryRange::single(bytes),
                        applicable,
                        active.is_none(),
                    );
                }
            }
        } else if memory.base.register.class() == RegisterClass::Z
            || matches!(memory.offset,Offset::Register(r) if r.register.class()==RegisterClass::Z)
        {
            let n = vl.unwrap_or(*LENGTHS.last().unwrap()) / self.step;
            let (set, clear) = mask.block(n * self.step, 0, self.step, 0);
            let possible = !clear & (u64::MAX >> (64 - n));
            for (lanes, conditional) in [(set, false), (possible & !set, true)] {
                if lanes == 0 {
                    continue;
                }
                let lengths = VectorLengths(
                    lengths.0 & VectorLengths::above(lanes.trailing_zeros() * self.step).0,
                );
                visit(
                    MemoryAddress::Base(memory),
                    MemoryRange::Indexed {
                        element_bytes: bytes as u8,
                        step: self.step as u8,
                        lanes,
                    },
                    lengths,
                    conditional,
                );
            }
        } else {
            self.contiguous(memory, &mask, vl, lengths, visit);
        }
    }

    fn contiguous(
        &self,
        memory: Memory,
        mask: &Predicate,
        vl: Option<u32>,
        lengths: VectorLengths,
        mut visit: impl FnMut(MemoryAddress, MemoryRange, VectorLengths, bool),
    ) {
        let bytes = (self.bits / 8) as u16;
        let unit = match self.step / u32::from(bytes) {
            1 => VectorUnit::Vl,
            2 => VectorUnit::Half,
            4 => VectorUnit::Quarter,
            8 => VectorUnit::Eighth,
            _ => unreachable!(),
        };
        // P controls a structure; PN runs across successive vectors.
        let counter = matches!(mask, Predicate::Counter { .. });
        let (elements, vectors) = if counter {
            (1, self.registers)
        } else {
            (u16::from(self.registers), 1)
        };
        let stride = u32::from(elements) * u32::from(bytes);
        let address = |first| MemoryAddress::vector(memory, unit, first * stride);
        let mut selected = |r: Runs, ls, conditional| {
            if r.size == 1 && r.count > 1 {
                visit(
                    address(r.first),
                    MemoryRange::Data {
                        element_bytes: bytes,
                        elements,
                        structures: r.count,
                        stride: r.stride * stride,
                    },
                    ls,
                    conditional,
                );
            } else {
                for chunk in r.ranges() {
                    visit(
                        address(chunk.start),
                        MemoryRange::contiguous(bytes, elements, r.size),
                        ls,
                        conditional,
                    );
                }
            }
        };
        if let Some(n) = vl {
            for (access, r) in mask.active_lanes(n * u32::from(vectors), 0, self.step) {
                selected(r, lengths, access == Access::ConditionalRead);
            }
            return;
        }
        let mut skip = 0;
        if mask.has_values() {
            if counter {
                let mut cursor = CounterLanes::default();
                while let Some((ls, certain, r)) =
                    cursor.selection(mask, 0, vectors, self.step, true)
                {
                    selected(r, ls, !certain);
                }
                return;
            }
            for (access, r) in mask.active_lanes(MIN_PL, 0, self.step) {
                selected(r, lengths, access == Access::ConditionalRead);
            }
            skip = MIN_PL / self.step;
        }
        visit(
            address(skip),
            MemoryRange::Scalable {
                unit,
                element_bytes: bytes,
                elements,
                vectors,
                skip,
            },
            VectorLengths::above(skip * self.step),
            true,
        );
    }
}

pub(in crate::aarch64) enum AddressUse {
    Calculate,
    Vector(VectorUnit, bool),
    Table(u16, bool),
    Ordered(u16, bool),
}

impl AddressUse {
    fn load(&self) -> bool {
        match *self {
            Self::Calculate => true,
            Self::Vector(_, load) | Self::Table(_, load) | Self::Ordered(_, load) => load,
        }
    }

    fn limit(&self) -> Option<u32> {
        if let Self::Ordered(bytes, _) = *self {
            Some(bytes.into())
        } else {
            None
        }
    }

    fn lengths(&self, env: Environment) -> VectorLengths {
        let mut lengths = VectorLengths::current(env.vl_bytes);
        if let Some(bytes) = self.limit() {
            lengths.0 &= VectorLengths::above(bytes - 1).0;
        }
        lengths
    }

    pub(super) fn memory(self, m: Memory, env: Environment) -> Option<MemoryAccess> {
        let (address, range, order) = match self {
            Self::Calculate => return None,
            Self::Vector(unit, _) => (
                MemoryAddress::vector(m, unit, 0),
                MemoryRange::Scalable {
                    unit,
                    element_bytes: 1,
                    elements: 1,
                    vectors: 1,
                    skip: 0,
                },
                MemoryOrder::Relaxed,
            ),
            Self::Table(bytes, _) => (
                MemoryAddress::Base(m),
                MemoryRange::contiguous(1, 1, bytes.into()),
                MemoryOrder::Relaxed,
            ),
            Self::Ordered(bytes, load) => (
                MemoryAddress::Base(m),
                MemoryRange::single(bytes),
                if load {
                    MemoryOrder::AcquireRcpc
                } else {
                    MemoryOrder::Release
                },
            ),
        };
        let direction = MemoryDirection {
            order,
            conditional: false,
        };
        MemoryAccess {
            address,
            range,
            operation: MemoryOperation::Transfer,
            atomic_to_zero: false,
            lengths: self.lengths(env),
            read: self.load().then_some(direction),
            write: (!self.load()).then_some(direction),
        }
        .at(env)
    }
}

fn index_width(index: RegOperand, stride: u32, result: u32) -> u32 {
    let modifier = index.modifier();
    let input = match modifier.map(|m| m.kind) {
        Some(ModifierKind::Uxtw | ModifierKind::Sxtw) => 32,
        _ => stride,
    };
    input.min(result - modifier.map_or(0, |m| u32::from(m.amount)))
}

/// Element boundaries of the incoming FFR scan, suppressed accesses and possible merges.
struct Fault {
    certain: u32,
    end: Option<u32>,
    clear: u32,
    merge: u32,
}

impl Fault {
    fn load(
        values: &impl RegisterValues,
        p: &Predicate,
        vl: Option<u32>,
        step: u32,
        first: bool,
    ) -> Self {
        let skip = u32::from(first);
        let lanes = vl.unwrap_or(MIN_PL) / step;
        // The first active LDFF1 access faults normally. Suppression can start at the next one.
        let clear = (0..lanes + u32::from(vl.is_none()) * skip)
            .filter(|&e| p.possible(e))
            .nth(skip as usize)
            .unwrap_or(lanes + u32::from(vl.is_none()) * skip);
        let mut end = vl.map(|_| lanes);
        let mut merge = clear.min(lanes);
        let mut certain = merge;
        for e in 0..lanes {
            if vl.is_some() && e + 1 == lanes && merge != lanes {
                break;
            }
            let bit = values
                .read(RegisterInput::Ffr { bit: e * step })
                .map(|v| v & 1);
            if bit != Some(1) {
                merge = merge.min(e);
                certain = certain.min(e + 1);
            }
            if bit == Some(0) {
                end = Some(e + 1);
                break;
            }
        }
        Self {
            certain,
            end,
            clear,
            merge,
        }
    }

    fn accesses(&self, step: u32, vl: Option<u32>) -> impl Iterator<Item = RegisterAccess> {
        let split = self.certain * step;
        [
            (Access::Read, 0, Some(split), step),
            (
                Access::ConditionalRead,
                split,
                self.end.map(|e| e * step),
                step,
            ),
            (Access::ConditionalWrite, self.clear * step, vl, 1),
        ]
        .into_iter()
        .filter_map(move |(access, first, end, stride)| {
            let bits = if let Some(end) = end {
                if first >= end {
                    return None;
                }
                Selection::Fixed(Runs {
                    first,
                    size: 1,
                    stride,
                    count: (end - first) / stride,
                })
            } else {
                Selection::PredicateBits { first, stride }
            };
            Some(RegisterAccess {
                storage: Storage::Ffr,
                access,
                lengths: if end.is_none() {
                    VectorLengths::above(first)
                } else {
                    VectorLengths::current(vl)
                },
                bits: Some(bits),
            })
        })
    }
}

pub(super) struct Transfer {
    rule: Lanes,
    data: Operand,
    memory: Memory,
    control: Register,
    vl: Option<u32>,
    mask: Predicate,
    lengths: VectorLengths,
    fault: Option<Fault>,
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn address_use(&self) -> Option<impl Iterator<Item = RegisterAccess>> {
        let inst = self.instruction;
        let (usage, memory) = registers::address_use(inst)?;
        let env = self.env;
        let access = if usage.load() {
            Access::Write
        } else {
            Access::Read
        };
        let lengths = usage.lengths(env);
        if lengths.0 == 0 {
            return None;
        }
        let base = memory.base.register.storage(env)?;
        let read = |storage, bits| RegisterAccess {
            storage,
            bits,
            access: Access::Read,
            lengths,
        };
        let mut index = None;
        if let Offset::Register(r) = memory.offset
            && r.register != memory.base.register
        {
            let stride = 8 * u32::from(memory.base.arrangement()?.element_bytes());
            let size = index_width(r, stride, stride);
            let bits = (size < stride).then_some(Selection::Elements {
                first: 0,
                size,
                stride,
            });
            index = Some(read(r.register.storage(env)?, bits));
        }
        let (storage, bits) = match inst.operand(0)? {
            Operand::Register(r) => {
                let bits = usage
                    .limit()
                    .filter(|_| access == Access::Read)
                    .map(|bytes| {
                        Selection::Fixed(Runs {
                            first: 0,
                            size: bytes * 8,
                            stride: 0,
                            count: 1,
                        })
                    });
                (r.register.storage(env)?, bits)
            }
            Operand::ArraySlice(slice) => {
                let svl = env.svl_bytes;
                let reg = slice.index.storage(env)?;
                if reg != base {
                    let selector = Selection::SliceIndex {
                        element: Arrangement::B,
                        above: None,
                    };
                    let bits = match svl {
                        Some(n) => Selection::Fixed(selector.resolve(0, n, |_| unreachable!())?),
                        None => selector,
                    };
                    index = Some(read(reg, Some(bits)));
                }
                (Storage::Za, Some(Selection::ArraySlice { slice, svl }))
            }
            Operand::Zt0(_) => (Storage::Zt0, None),
            _ => unreachable!(),
        };
        let data = RegisterAccess {
            storage,
            access,
            bits,
            lengths,
        };
        Some(
            [Some(read(base, None)), index, Some(data)]
                .into_iter()
                .flatten(),
        )
    }

    pub(super) fn lanes(&self) -> Option<Transfer> {
        let inst = self.instruction;
        let rule = registers::lanes(inst)?;
        let (control, memory) = registers::lane_address(inst)?;
        let (mask, lengths) = rule.mask(&self.values, control, self.env)?;
        let vl = rule.limit.or(self.env.vl_bytes);
        let data = inst.operand(0)?;
        let fault = matches!(rule.usage, Use::FirstFault | Use::NonFault).then(|| {
            Fault::load(
                &self.values,
                &mask,
                vl,
                rule.step,
                matches!(rule.usage, Use::FirstFault),
            )
        });
        Some(Transfer {
            rule,
            data,
            memory,
            control,
            vl,
            mask,
            lengths,
            fault,
        })
    }
}

impl Transfer {
    fn counter(&self) -> bool {
        self.control.class() == RegisterClass::PN
    }

    fn guard(&self) -> impl Iterator<Item = RegisterAccess> {
        let step = self.rule.step;
        (0..3).map_while(move |i| {
            if self.counter() {
                return Predicate::counter_read(
                    self.control.root().unwrap(),
                    Some(&self.mask),
                    self.vl,
                    i,
                );
            }
            let bits = match self.rule.limit {
                Some(len) => Some(Selection::Fixed(Runs {
                    first: 0,
                    size: 1,
                    stride: step,
                    count: len / step,
                })),
                None => Predicate::governing(self.vl, step),
            };
            (i == 0).then_some(RegisterAccess {
                storage: Storage::Register(self.control),
                access: Access::Read,
                lengths: self.lengths,
                bits,
            })
        })
    }

    fn activity(&self) -> impl Iterator<Item = (VectorLengths, Option<bool>)> {
        let count = if self.counter() {
            u32::from(self.rule.registers)
        } else {
            1
        };
        let fixed = self.vl.map(|n| self.mask.any(n * count, self.rule.step));
        self.lengths
            .groups(move |n| fixed.unwrap_or_else(|| self.mask.activity(n, count, self.rule.step)))
    }

    fn scalar(&self, env: Environment) -> impl Iterator<Item = RegisterAccess> {
        let base = self.memory.base.register;
        let offset = match self.memory.offset {
            Offset::Register(r) => Some(r),
            _ => None,
        };
        let tile = match self.data {
            Operand::TileSlice(s) => Some(s),
            _ => None,
        };
        let index = tile.and_then(|s| s.index.root());
        let sources = [Some(base), offset.map(|r| r.register), index];
        // A zeroing load selects the ZA slice even when it never forms an address.
        let load = matches!(self.rule.usage, Use::Load);
        let independent = tile.filter(|_| {
            load && self.vl.is_none()
                && (!sources[..2].contains(&index)
                    || self.mask.any(MIN_PL, self.rule.step) != Some(true))
        });
        let selector = independent.and_then(|s| {
            Some(RegisterAccess {
                storage: s.index.storage(env)?,
                access: Access::Read,
                lengths: VectorLengths::above(self.rule.step),
                bits: Some(Selection::SliceIndex {
                    element: s.tile.element(),
                    above: None,
                }),
            })
        });
        selector
            .into_iter()
            .chain(self.activity().flat_map(move |(lengths, active)| {
                sources
                    .into_iter()
                    .enumerate()
                    .filter_map(move |(i, r)| {
                        let r = r?;
                        if r.class() != RegisterClass::X || sources[..i].contains(&Some(r)) {
                            return None;
                        }
                        let storage = r.storage(env)?;
                        let mut width = if r == base { 64 } else { 0 };
                        if let Some(off) = offset.filter(|off| off.register == r) {
                            width =
                                width.max(64 - off.modifier().map_or(0, |m| u32::from(m.amount)));
                        }
                        let mut bits = Coverage::range(0, width).when(active);
                        if r == Register::SP && self.rule.check_sp {
                            bits = bits.together(Coverage::optional(4));
                        }
                        let mut selected = None;
                        if let Some(s) = tile.filter(|_| index == Some(r)) {
                            let element = s.tile.element();
                            let needed = if load { Some(true) } else { active };
                            if let Some(vl) = self.vl {
                                let n = (vl / u32::from(element.element_bytes())).ilog2();
                                bits = bits.together(Coverage::range(0, n).when(needed));
                            } else if independent.is_some() || width == 0 {
                                if active == Some(false) || (width == 0 && load) {
                                    return None;
                                }
                                let lengths = if width == 0 {
                                    VectorLengths(
                                        lengths.0 & VectorLengths::above(self.rule.step).0,
                                    )
                                } else {
                                    lengths
                                };
                                selected = (lengths.0 != 0).then_some(RegisterAccess {
                                    storage,
                                    lengths,
                                    access: if active == Some(true) {
                                        Access::Read
                                    } else {
                                        Access::ConditionalRead
                                    },
                                    bits: Some(Selection::SliceIndex {
                                        element,
                                        above: (width != 0).then_some(width),
                                    }),
                                });
                                bits = Coverage::default();
                            }
                        }
                        Some((storage, bits, selected))
                    })
                    .flat_map(move |(storage, bits, selected)| {
                        selected
                            .into_iter()
                            .chain(bits.accesses(storage, false, lengths).map(move |a| {
                                RegisterAccess {
                                    storage: a.storage,
                                    access: a.access,
                                    lengths,
                                    bits: a.bits.map(Selection::Fixed),
                                }
                            }))
                    })
            }))
    }

    fn prefix(&self) -> u32 {
        self.vl.unwrap_or_else(|| {
            if self.counter() || !self.mask.has_values() && self.fault.is_none() {
                0
            } else {
                MIN_PL
            }
        })
    }

    fn tile(&self, slice: TileSlice) -> impl Iterator<Item = RegisterAccess> {
        let load = matches!(self.rule.usage, Use::Load);
        let first = if load {
            0
        } else {
            self.prefix() / self.rule.step
        };
        (load || self.vl.is_none())
            .then_some(RegisterAccess {
                storage: Storage::Za,
                lengths: if load {
                    self.lengths
                } else {
                    VectorLengths::above(first * self.rule.step)
                },
                access: if load {
                    Access::Write
                } else {
                    Access::ConditionalRead
                },
                bits: Some(Selection::TileElements {
                    slice,
                    first,
                    count: None,
                    svl: self.vl,
                }),
            })
            .into_iter()
            .chain((!load).then_some(()).into_iter().flat_map(move |_| {
                self.mask
                    .active_lanes(self.prefix(), 0, self.rule.step)
                    .flat_map(move |(access, r)| {
                        r.ranges().map(move |range| RegisterAccess {
                            storage: Storage::Za,
                            access,
                            lengths: self.lengths,
                            bits: Some(Selection::TileElements {
                                slice,
                                first: range.start,
                                count: Some(range.end - range.start),
                                svl: self.vl,
                            }),
                        })
                    })
            }))
    }

    fn vectors(&self) -> impl Iterator<Item = RegisterAccess> {
        let stride = 8 * self.rule.step;
        let address = match self.memory.offset {
            Offset::Register(r) if r.register.class() == RegisterClass::Z => {
                Some((r.register, index_width(r, stride, 64)))
            }
            _ if self.memory.base.register.class() == RegisterClass::Z => {
                Some((self.memory.base.register, stride.min(64)))
            }
            _ => None,
        };
        let data = match self.data {
            Operand::List(g) => Some(g),
            _ => None,
        };
        let store = matches!(self.rule.usage, Use::Store);
        let stored = store.then_some(data).flatten();
        let merge = self
            .fault
            .as_ref()
            .zip(data)
            .map(|(f, g)| (g.first.register, f.merge));
        let addresses = address
            .filter(|&(r, _)| !stored.is_some_and(|g| g.registers().any(|op| op.register == r)));
        let reads =
            addresses
                .into_iter()
                .map(|(r, size)| (r, 0, size))
                .chain(stored.into_iter().flat_map(move |g| {
                    let size = self.rule.bits;
                    g.registers().enumerate().map(move |(j, op)| {
                        let width = address
                            .filter(|a| a.0 == op.register)
                            .map_or(size, |a| size.max(a.1));
                        (op.register, if self.counter() { j as u8 } else { 0 }, width)
                    })
                }));
        let reads = reads.flat_map(move |(r, member, size)| {
            let storage = Storage::Register(r);
            let first = self.prefix() * 8;
            let counter = self.vl.is_none() && self.counter();
            let tail = self.vl.is_none() && !counter && !merge.is_some_and(|(d, _)| d == r);
            let mut positions = CounterLanes::default();
            let groups = core::iter::from_fn(move || {
                if !counter {
                    return None;
                }
                let (lengths, access, bits) =
                    positions.next(&self.mask, member, self.rule.step, true)?;
                Some(RegisterAccess {
                    storage,
                    access,
                    lengths,
                    bits: Some(Selection::Fixed(bits)),
                })
            });
            tail.then_some(RegisterAccess {
                storage,
                access: Access::ConditionalRead,
                lengths: VectorLengths::above(first / 8),
                bits: (first != 0 || stride != size).then_some(Selection::Elements {
                    first,
                    size,
                    stride,
                }),
            })
            .into_iter()
            .chain(groups)
            .chain(
                self.mask
                    .active_lanes(self.prefix(), member, self.rule.step)
                    .flat_map(move |(access, lanes)| {
                        // Partial elements leave a gap even between adjacent selected lanes.
                        let split = size < stride && lanes.size > 1;
                        (0..if split { lanes.count } else { 1 }).map(move |i| RegisterAccess {
                            storage,
                            access,
                            lengths: self.lengths,
                            bits: Some(Selection::Fixed(Runs {
                                first: (lanes.first + i * lanes.stride) * stride,
                                size: if split { size } else { lanes.size * size },
                                stride: if split { stride } else { lanes.stride * stride },
                                count: if split { lanes.size } else { lanes.count },
                            })),
                        })
                    }),
            )
        });
        let writes = data
            .filter(|_| !store)
            .into_iter()
            .flat_map(|g| g.registers())
            .map(|r| RegisterAccess {
                storage: Storage::Register(r.register),
                access: Access::Write,
                lengths: self.lengths,
                bits: None,
            });
        let preserved = merge.into_iter().flat_map(move |(r, start)| {
            let storage = Storage::Register(r);
            let access = Access::ConditionalRead;
            let tied = address.filter(|a| a.0 == r).map_or(0, |a| a.1);
            let end = self.prefix() / self.rule.step;
            let rest = (start..end).filter_map(move |e| {
                let used = if tied != 0 && self.mask.possible(e) {
                    tied
                } else {
                    0
                };
                (used < stride).then_some(e * stride + used..(e + 1) * stride)
            });
            self.vl
                .is_none()
                .then_some(RegisterAccess {
                    storage,
                    access,
                    lengths: VectorLengths::above(end * self.rule.step),
                    bits: Some(Selection::VectorTail {
                        first: end * stride,
                    }),
                })
                .into_iter()
                .chain(Runs::group(rest).map(move |bits| RegisterAccess {
                    storage,
                    access,
                    lengths: self.lengths,
                    bits: Some(Selection::Fixed(bits)),
                }))
        });
        reads.chain(preserved).chain(writes)
    }

    pub(super) fn registers(&self, env: Environment) -> impl Iterator<Item = RegisterAccess> {
        self.guard()
            .chain(
                self.fault
                    .iter()
                    .flat_map(|f| f.accesses(self.rule.step, self.vl)),
            )
            .chain(self.scalar(env))
            .chain(self.vectors())
            .chain(
                match self.data {
                    Operand::TileSlice(s) => Some(s),
                    _ => None,
                }
                .into_iter()
                .flat_map(|s| self.tile(s)),
            )
    }
}
