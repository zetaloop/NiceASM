use super::{Effects, RegisterInput, RegisterValues, cpu, generated, ranges::Coverage};
use crate::aarch64::{Memory, Offset, Operand, Register, SysReg, Writeback};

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
    Exclusive,
    /// Single-copy atomic 64-byte load or store.
    Block,
    /// Atomic read-modify-write, including a discarded result.
    Update,
    CompareExchange,
    CheckedUpdate,
    CheckedCompareExchange,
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
    /// Block sizes are identified by the aligned address.
    TagBlock,
    DataBlock {
        element_bytes: u16,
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
    Aligned {
        base: Memory,
        size: BlockSize,
    },
    /// The base is authenticated before adding the displacement.
    Authenticated(Memory),
}

impl MemoryAddress {
    /// Computes the first byte from the pre-instruction registers. Authentication
    /// requires a separately authenticated base.
    pub fn resolve(self, mut read: impl FnMut(Register) -> Option<u64>) -> Option<u64> {
        let (m, alignment) = match self {
            Self::Literal(v) => return Some(v),
            Self::Base(m) => (m, 1),
            Self::Aligned {
                base,
                size: BlockSize::Bytes(bytes),
            } => (base, bytes),
            _ => return None,
        };
        let base = m.base.register;
        let value = if base == Register::XZR {
            0
        } else {
            read(base)?
        };
        if m.writeback == Writeback::Post {
            return Some(value);
        }
        let delta = match m.offset {
            Offset::Immediate(n) => n as u64,
            Offset::Register(index) => {
                let raw = match index.register.root() {
                    None => 0,
                    Some(r) if r == base => value,
                    Some(r) => read(r)?,
                };
                index.extend(raw)
            }
            Offset::VectorLength(_) => return None,
        };
        Some(value.wrapping_add(delta) & !u64::from(alignment.wrapping_sub(1)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryAccess {
    pub address: MemoryAddress,
    pub range: MemoryRange,
    pub operation: MemoryOperation,
    pub read: Option<MemoryDirection>,
    pub write: Option<MemoryDirection>,
}

pub(in crate::aarch64) struct Transfer {
    range: MemoryRange,
    operation: MemoryOperation,
    read: Option<MemoryOrder>,
    write: Option<MemoryOrder>,
    tags: bool,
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
    ) -> Self {
        use MemoryOrder::*;
        Self {
            range: MemoryRange::single(bytes),
            tags: false,
            operation,
            read: Some(if acquire { Acquire } else { Relaxed }),
            write: Some(if release { Release } else { Relaxed }),
        }
    }

    pub(in crate::aarch64) fn tagged(mut self) -> Self {
        self.tags = true;
        self
    }
}

impl<V: RegisterValues, C: cpu::Target> Effects<'_, V, C> {
    /// Visits logical accesses on normal completion in memory supporting the operation.
    pub fn memory(&self, mut emit: impl FnMut(MemoryAccess)) {
        let inst = self.instruction;
        let Some((address, transfer)) = generated::transfer(inst) else {
            return;
        };
        let execution = generated::execution(inst);
        let Some(effects) = self.executing(&execution, &mut cpu::Inputs::default()) else {
            return;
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
            range: transfer.range,
            operation: transfer.operation,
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
