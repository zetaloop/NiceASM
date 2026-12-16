use super::{
    Effects, Mode, MopsProgress, RegisterInput, RegisterValues, VectorLengths, cpu, generated,
    ranges::Coverage,
};
use crate::aarch64::{
    Feature, Memory, Offset, Operand, RegOperand, Register, RegisterClass, SysReg, Writeback,
};

const GRANULE: u32 = 16;

/// Size and natural alignment of a block, or its defining field on an unknown target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockSize {
    Bytes(u32),
    GmidBs,
    DczidBs,
    DczidTbs,
}

impl BlockSize {
    pub fn bytes(self, cpu: &impl cpu::Target) -> Option<u32> {
        let (register, shift) = match self {
            Self::Bytes(n) => return Some(n),
            Self::GmidBs => (SysReg::GMID_EL1, 0),
            Self::DczidBs => (SysReg::DCZID_EL0, 0),
            Self::DczidTbs => (SysReg::DCZID_EL0, 5),
        };
        let bs = (cpu.register(register)? >> shift) & 15;
        let valid = match self {
            Self::GmidBs => (2..=6).contains(&bs),
            Self::DczidTbs => (2..=9).contains(&bs),
            _ => bs <= 9,
        };
        valid.then_some(4 << bs)
    }
}

impl Coverage {
    pub(in crate::aarch64) fn tags(
        values: &impl RegisterValues,
        cpu: Option<&impl cpu::Target>,
        base: Register,
        source: Register,
    ) -> Self {
        let all = Self::range(0, 64);
        if base == source {
            return all;
        }
        let size = cpu.and_then(|cpu| BlockSize::GmidBs.bytes(cpu));
        if size == Some(256) {
            return all;
        }
        let Some(address) = values.read(RegisterInput::Register(base)) else {
            return Self::optional(64);
        };
        // Every possible naturally aligned block contains the addressed granule.
        let bytes = size.unwrap_or(GRANULE);
        let first = ((address as u32 & 255) & !(bytes - 1)) / GRANULE;
        let selected = Self::range(first * 4, bytes / GRANULE * 4);
        if size.is_some() {
            selected
        } else {
            selected.either(all)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryOrder {
    Relaxed,
    Acquire,
    AcquireRcpc,
    LimitedAcquire,
    LimitedRelease,
    Release,
}

/// Ordering applies only when this direction of the access takes place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryDirection {
    pub order: MemoryOrder,
    pub conditional: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryOperation {
    Transfer,
    /// Guarded control stack access. Successful reads also induce a write
    /// in the Arm memory model (SJPKS), distinct from an explicit store.
    Gcs,
    /// Atomic read-modify-write of a GCS cap by GCSSS1.
    GcsAtomic,
    /// Permission overlay table fetch (AccessType_OFETCH).
    OverlayFetch,
    Exclusive,
    /// Single-copy atomic 64-byte load or store.
    Block,
    /// Atomic read-modify-write, including a discarded result.
    Update,
    CompareExchange,
    CheckedUpdate,
    CheckedCompareExchange,
}

/// Byte scale of a `MUL VL` coefficient or a vector transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorUnit {
    Vl,
    Half,
    Quarter,
    Eighth,
    Svl,
}

impl VectorUnit {
    fn bytes(self, mode: Mode) -> Option<u32> {
        Some(match self {
            Self::Vl => mode.vl_bytes?,
            Self::Half => mode.vl_bytes? / 2,
            Self::Quarter => mode.vl_bytes? / 4,
            Self::Eighth => mode.vl_bytes? / 8,
            Self::Svl => mode.svl_bytes?,
        })
    }
}

/// Logical data elements, independent of how a memory system transfers them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryRange {
    Data {
        element_bytes: u16,
        /// Elements in one structure.
        elements: u16,
        structures: u32,
        /// Byte distance between consecutive structures.
        stride: u32,
    },
    /// One four-bit allocation tag per 16-byte granule.
    Tags(u32),
    /// Data covered by the corresponding MOPS progress.
    BulkData,
    /// One allocation tag per 16 bytes covered by the corresponding MOPS progress.
    BulkTags,
    /// Block sizes are identified by the aligned address.
    TagBlock,
    DataBlock {
        element_bytes: u16,
    },
    Scalable {
        unit: VectorUnit,
        element_bytes: u16,
        elements: u16,
        /// Structure count is `unit.bytes * vectors / element_bytes - skip`.
        vectors: u8,
        skip: u32,
    },
    /// Bit `e` selects logical lane `e`. Its vector operands start at byte `e * step`.
    Indexed {
        element_bytes: u8,
        step: u8,
        lanes: u64,
    },
}

impl MemoryRange {
    pub(in crate::aarch64) fn single(bytes: u16) -> Self {
        Self::contiguous(bytes, 1, 1)
    }

    pub(in crate::aarch64) fn contiguous(
        element_bytes: u16,
        elements: u16,
        structures: u32,
    ) -> Self {
        Self::Data {
            element_bytes,
            elements,
            structures,
            stride: u32::from(element_bytes) * u32::from(elements),
        }
    }

    pub(in crate::aarch64) fn list(operand: Operand, layout: Option<(u16, u16)>) -> Self {
        let group = operand.group();
        let width = u16::from(group.first.arrangement().unwrap().element_bytes());
        let count = u16::from(group.count);
        match layout {
            None => Self::contiguous(width, count, 1),
            Some((elements, bytes)) => Self::contiguous(
                width,
                elements,
                u32::from(count * bytes / (elements * width)),
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryAddress {
    Literal(u64),
    Base(Memory),
    /// Offset from the active GCSPR_ELx.
    Gcs {
        el: Option<super::ExceptionLevel>,
        offset: i8,
    },
    /// Outgoing cap address derived from the indexed read in this instruction.
    GcsCap {
        source: usize,
    },
    Transition(super::TransitionTable),
    Bulk {
        base: Register,
        progress: MopsProgress,
    },
    /// EL2 access through VNCR_EL2.BADDR, sign-extended at the target's effective width.
    Nested {
        offset: u16,
        min_bits: u8,
        max_bits: u8,
    },
    /// An active structure displaced from a register-indexed scalar address.
    Displaced {
        base: Register,
        index: RegOperand,
        bytes: u32,
    },
    /// Byte position of the selected address element in a Z register.
    Indexed {
        base: RegOperand,
        offset: Offset,
        byte: u8,
    },
    /// The displacement is `coefficient * unit + bytes`.
    Scalable {
        base: Register,
        unit: VectorUnit,
        coefficient: i16,
        bytes: i32,
    },
    Aligned {
        base: Memory,
        size: BlockSize,
    },
    /// The base is authenticated before adding the displacement.
    Authenticated(Memory),
}

impl MemoryAddress {
    /// Applies the address transformation to a preceding read's architectural value.
    pub fn resolve_read(self, value: u64) -> Option<u64> {
        match self {
            Self::GcsCap { .. } if value & 7 == 5 => Some((value & !7).wrapping_sub(8)),
            _ => None,
        }
    }

    pub(super) fn vector(m: Memory, unit: VectorUnit, bytes: u32) -> Self {
        match m.offset {
            Offset::VectorLength(0) => Self::Base(Memory::new(m.base, i64::from(bytes))),
            Offset::VectorLength(n) => Self::Scalable {
                base: m.base.register,
                unit,
                coefficient: n as i16,
                bytes: bytes as i32,
            },
            Offset::Immediate(n) => Self::Base(Memory::new(m.base, n + i64::from(bytes))),
            Offset::Register(index) if bytes != 0 => Self::Displaced {
                base: m.base.register,
                index,
                bytes,
            },
            Offset::Register(_) => Self::Base(m),
        }
    }

    /// Computes the first byte from the pre-instruction registers. Authentication
    /// requires a separately authenticated base.
    pub fn resolve(self, mut read: impl FnMut(RegisterInput) -> Option<u64>) -> Option<u64> {
        let (m, alignment) = match self {
            Self::Literal(v) => return Some(v),
            Self::Gcs { el, offset } => {
                let register = super::gcs::pointer(el?);
                let mut ptr = 0u64;
                for bit in 3..64 {
                    ptr |= (read(RegisterInput::System { register, bit })? & 1) << bit;
                }
                return Some(ptr.wrapping_add_signed(offset.into()));
            }
            Self::Bulk { base, progress } => {
                let offset = progress.offset()?;
                return Some(read(RegisterInput::Register(base))?.wrapping_add_signed(offset));
            }
            Self::Nested {
                offset,
                min_bits,
                max_bits,
            } => {
                let address = effective_base(SysReg::VNCR_EL2, 12, (min_bits, max_bits), read)?;
                return Some(address.wrapping_add(offset.into()));
            }
            Self::Base(m) => (m, 1),
            Self::Indexed { base, offset, .. } => (Memory::new(base, offset), 1),
            Self::Displaced { base, index, .. } => (Memory::new(base, index), 1),
            Self::Aligned {
                base,
                size: BlockSize::Bytes(bytes),
            } => (base, bytes),
            _ => return None,
        };
        let mut operand = |op: RegOperand| {
            let Some(register) = op.register.root() else {
                return Some(0);
            };
            if register.class() != RegisterClass::Z {
                return read(RegisterInput::Register(register));
            }
            let Self::Indexed { byte, .. } = self else {
                return None;
            };
            let bytes = op.arrangement()?.element_bytes();
            let raw = read(RegisterInput::VectorElement {
                register,
                index: usize::from(byte / bytes),
                bytes,
            })?;
            Some(if bytes == 4 {
                u64::from(raw as u32)
            } else {
                raw
            })
        };
        let value = operand(m.base)?;
        if m.writeback == Writeback::Post {
            return Some(value);
        }
        let delta = match m.offset {
            Offset::Immediate(n) => n as u64,
            Offset::Register(index) => {
                let raw = if index.register.root() == Some(m.base.register) {
                    value
                } else {
                    operand(index)?
                };
                index.extend(raw)
            }
            Offset::VectorLength(_) => return None,
        };
        let address = value.wrapping_add(delta);
        if let Self::Displaced { bytes, .. } = self {
            return Some(address.wrapping_add(bytes.into()));
        }
        Some(address & !u64::from(alignment.wrapping_sub(1)))
    }
}

pub(super) fn effective_base(
    register: SysReg,
    first: u8,
    (min, max): (u8, u8),
    mut read: impl FnMut(RegisterInput) -> Option<u64>,
) -> Option<u64> {
    let mut base = 0;
    for bit in first..max {
        base |= (read(RegisterInput::System {
            register,
            bit: bit.into(),
        })? & 1)
            << bit;
    }
    let extend = |n: u8| ((base << (64 - n)) as i64 >> (64 - n)) as u64;
    // A common sign extension at both extremes also covers intermediate widths.
    let address = extend(min);
    (address == extend(max)).then_some(address)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryAccess {
    pub address: MemoryAddress,
    pub range: MemoryRange,
    pub operation: MemoryOperation,
    /// The destination of an atomic read-modify-write is WZR or XZR.
    pub atomic_to_zero: bool,
    pub read: Option<MemoryDirection>,
    pub write: Option<MemoryDirection>,
    pub lengths: VectorLengths,
}

impl MemoryAccess {
    /// Counts as a preceding read for DMB LD against a later explicit memory effect.
    pub const fn is_dmb_ld_read(&self) -> bool {
        self.read.is_some()
            && !self.atomic_to_zero
            && !matches!(
                self.operation,
                MemoryOperation::Gcs | MemoryOperation::OverlayFetch
            )
    }

    /// May invalidate global reservations by physical address in shareable memory.
    /// Block loads and atomic operations can do so even without a data write.
    pub const fn may_clear_exclusives(&self) -> bool {
        match self.range {
            MemoryRange::Tags(_) | MemoryRange::TagBlock | MemoryRange::BulkTags => false,
            _ => self.write.is_some() || matches!(self.operation, MemoryOperation::Block),
        }
    }

    /// Selected logical lane numbers of an indexed transfer, in original order.
    pub fn lanes(self) -> impl Iterator<Item = u32> {
        let mut bits = match self.range {
            MemoryRange::Indexed { lanes, .. } => lanes,
            _ => 0,
        };
        core::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let lane = bits.trailing_zeros();
            bits &= bits - 1;
            Some(lane)
        })
    }

    /// Selects an address by original lane number, including repeated addresses.
    pub fn element(self, lane: u32) -> Option<MemoryAddress> {
        let MemoryRange::Indexed { lanes, step, .. } = self.range else {
            return None;
        };
        let MemoryAddress::Base(m) = self.address else {
            return None;
        };
        if lanes.checked_shr(lane)? & 1 == 0 {
            return None;
        }
        Some(MemoryAddress::Indexed {
            base: m.base,
            offset: m.offset,
            byte: (lane as u8).checked_mul(step)?,
        })
    }

    /// Specializes the recorded geometry without consulting any new register values.
    pub fn resolve(self, vl_bytes: u32, svl_bytes: u32) -> Option<Self> {
        self.at(Mode {
            vl_bytes: Some(vl_bytes),
            svl_bytes: Some(svl_bytes),
            ..Mode::default()
        })
    }

    pub(super) fn at(mut self, mode: Mode) -> Option<Self> {
        self.lengths.0 &= VectorLengths::current(mode.vl_bytes).0;
        if self.lengths.0 == 0 {
            return None;
        }
        if let MemoryAddress::Scalable {
            base,
            unit,
            coefficient,
            bytes,
        } = self.address
            && let Some(scale) = unit.bytes(mode)
        {
            let offset = i64::from(coefficient) * i64::from(scale) + i64::from(bytes);
            self.address = MemoryAddress::Base(Memory::new(base, offset));
        }
        if let MemoryRange::Scalable {
            unit,
            element_bytes,
            elements,
            vectors,
            skip,
        } = self.range
            && let Some(bytes) = unit.bytes(mode)
        {
            let total = bytes * u32::from(vectors) / u32::from(element_bytes);
            if total <= skip {
                return None;
            }
            self.range = MemoryRange::contiguous(element_bytes, elements, total - skip);
        }
        if let MemoryRange::Indexed {
            step,
            ref mut lanes,
            ..
        } = self.range
            && let Some(vl) = mode.vl_bytes
        {
            *lanes &= u64::MAX >> (64 - vl / u32::from(step));
            if *lanes == 0 {
                return None;
            }
        }
        Some(self)
    }
}

pub(in crate::aarch64) enum Plan {
    Fixed(MemoryAddress, Transfer),
    Guarded,
    GuardedSystem(super::gcs::Gcs),
    Mops,
    System,
    Transition,
    Whole,
    Predicated,
}

pub(in crate::aarch64) struct Transfer {
    range: MemoryRange,
    operation: MemoryOperation,
    read: Option<MemoryOrder>,
    write: Option<MemoryOrder>,
    tags: bool,
    atomic_to_zero: bool,
}

impl Transfer {
    pub(in crate::aarch64) fn direct(
        range: MemoryRange,
        operation: MemoryOperation,
        order: MemoryOrder,
        load: bool,
    ) -> Self {
        Self {
            range,
            tags: false,
            atomic_to_zero: false,
            operation,
            read: load.then_some(order),
            write: (!load).then_some(order),
        }
    }

    pub(in crate::aarch64) fn atomic(
        bytes: u16,
        operation: MemoryOperation,
        acquire: bool,
        release: bool,
        atomic_to_zero: bool,
    ) -> Self {
        use MemoryOrder::*;
        Self {
            range: MemoryRange::single(bytes),
            tags: false,
            atomic_to_zero,
            operation,
            read: Some(if acquire && !atomic_to_zero {
                Acquire
            } else {
                Relaxed
            }),
            write: Some(if release { Release } else { Relaxed }),
        }
    }

    pub(in crate::aarch64) fn tagged(mut self) -> Self {
        self.tags = true;
        self
    }
}

impl<V: RegisterValues, C: cpu::Target> Effects<'_, V, C> {
    pub(super) fn address_widths(&self) -> (u8, u8) {
        match self.feature(Feature::LVA3) {
            Some(true) => (57, 57),
            lva3 => match self.feature(Feature::LVA) {
                Some(false) => (49, 49),
                lva => (
                    if lva == Some(true) { 53 } else { 49 },
                    if lva3 == Some(false) { 53 } else { 57 },
                ),
            },
        }
    }

    /// Visits logical accesses on normal completion in memory supporting the operation.
    pub fn memory(&self, mut emit: impl FnMut(MemoryAccess)) {
        let inst = self.instruction;
        let Some(plan) = generated::transfer(inst) else {
            return;
        };
        let execution = generated::execution(inst);
        let Some((effects, tables)) = self.executing(&execution, &mut cpu::Inputs::default())
        else {
            return;
        };
        let (address, transfer) = match plan {
            Plan::Fixed(address, transfer) => (address, transfer),
            Plan::Guarded => {
                return execution
                    .gcs
                    .unwrap()
                    .memory(inst.fields, effects.mode, &mut emit);
            }
            Plan::GuardedSystem(op) => return op.memory(inst.fields, effects.mode, &mut emit),
            Plan::Mops => {
                execution.mops.unwrap().memory(&effects, &mut emit);
                return;
            }
            Plan::Transition => {
                let table = super::TransitionTable {
                    target: execution.transition.unwrap().target(inst.fields),
                    tables: tables.unwrap(),
                    widths: effects.address_widths(),
                };
                (
                    MemoryAddress::Transition(table),
                    Transfer::direct(
                        MemoryRange::single(1),
                        MemoryOperation::OverlayFetch,
                        MemoryOrder::Relaxed,
                        true,
                    ),
                )
            }
            Plan::System => {
                let Some((offset, bytes, load)) = effects.transfer().and_then(|t| t.nested())
                else {
                    return;
                };
                let (min_bits, max_bits) = self.address_widths();
                (
                    MemoryAddress::Nested {
                        offset,
                        min_bits,
                        max_bits,
                    },
                    Transfer::direct(
                        MemoryRange::single(bytes),
                        MemoryOperation::Transfer,
                        MemoryOrder::Relaxed,
                        load,
                    ),
                )
            }
            Plan::Whole => {
                let (usage, memory) = generated::registers::address_use(inst).unwrap();
                if let Some(access) = usage.memory(memory, effects.mode) {
                    emit(access);
                }
                return;
            }
            Plan::Predicated => {
                generated::registers::lanes(inst)
                    .unwrap()
                    .memory(&effects, &mut emit);
                return;
            }
        };
        let conditional = inst.unpredictable();
        let store = conditional
            || matches!(
                transfer.operation,
                MemoryOperation::CompareExchange | MemoryOperation::Exclusive
            )
            || execution.rcw.is_some_and(|rcw| !effects.rcw_store(rcw));
        let mut access = MemoryAccess {
            address,
            lengths: VectorLengths::current(effects.mode.vl_bytes),
            range: transfer.range,
            operation: transfer.operation,
            atomic_to_zero: transfer.atomic_to_zero,
            read: transfer
                .read
                .map(|order| MemoryDirection { order, conditional }),
            write: transfer.write.map(|order| MemoryDirection {
                order,
                conditional: store,
            }),
        };
        if let MemoryAddress::Aligned { size, .. } = &mut access.address
            && let Some(bytes) = self.cpu.and_then(|target| size.bytes(target))
        {
            *size = BlockSize::Bytes(bytes);
            access.range = match access.range {
                MemoryRange::TagBlock => MemoryRange::Tags(bytes / GRANULE),
                MemoryRange::DataBlock { element_bytes } => {
                    MemoryRange::contiguous(element_bytes, 1, bytes / u32::from(element_bytes))
                }
                range => range,
            };
        }
        emit(access);
        if transfer.tags {
            let range = match access.range {
                MemoryRange::Data {
                    stride, structures, ..
                } => MemoryRange::Tags(stride * structures / GRANULE),
                MemoryRange::DataBlock { .. } => MemoryRange::TagBlock,
                _ => unreachable!(),
            };
            emit(MemoryAccess { range, ..access });
        }
    }
}
