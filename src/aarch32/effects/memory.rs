use super::super::{
    BankedReg, Flag, Instruction, Memory, MemoryDirection, MemoryOrder, Mode, Offset, Operand,
    Register, Shift, ShiftKind, Storage, Writeback,
};
use super::{Data, Effects, RegisterInput, RegisterValues, Rule};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryOperation {
    Transfer,
    Exclusive,
}

/// Logical elements in address order, independent of the width of a bus request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryRange {
    Data {
        element_bytes: u8,
        elements: u8,
        structures: u8,
        stride: u16,
    },
    /// Union of possible transfers, starting at the lowest address of the largest list.
    Within { element_bytes: u8, max_elements: u8 },
}

impl MemoryRange {
    fn contiguous(element_bytes: u8, elements: u8, structures: u8) -> Self {
        Self::Data {
            element_bytes,
            elements,
            structures,
            stride: u16::from(element_bytes) * u16::from(elements),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryAddress {
    Literal(u32),
    Base(Memory),
    Banked {
        base: BankedReg,
        offset: i32,
    },
    /// The architecture permits an arbitrary address even with a complete register snapshot.
    Unknown,
}

impl Instruction {
    pub(super) fn data_address(&self) -> MemoryAddress {
        self.operands()
            .rev()
            .find_map(|op| match op {
                Operand::Address(a) => Some(MemoryAddress::Literal(a)),
                Operand::Memory(m) => Some(MemoryAddress::Base(m)),
                _ => None,
            })
            .unwrap()
    }
}

impl Offset {
    pub(super) fn delta(self, mut read: impl FnMut(RegisterInput) -> Option<u32>) -> Option<u32> {
        let (index, shift, subtract) = match self {
            Self::Immediate(n) => return Some(n as u32),
            Self::Transfer => return None,
            Self::Register {
                index,
                shift,
                subtract,
            } => (index, shift, subtract),
        };
        let x = read(RegisterInput::Register(index))?;
        let value = shift.apply(x, read)?;
        Some(if subtract {
            value.wrapping_neg()
        } else {
            value
        })
    }
}

impl Shift {
    pub(super) fn apply(
        self,
        x: u32,
        mut read: impl FnMut(RegisterInput) -> Option<u32>,
    ) -> Option<u32> {
        let shift = match self {
            Self::Register(kind, reg) => {
                Self::Immediate(kind, read(RegisterInput::Register(reg))? as u8)
            }
            shift => shift,
        };
        Some(match shift {
            Shift::Immediate(ShiftKind::Lsl, n) => x.checked_shl(n.into()).unwrap_or(0),
            Shift::Immediate(ShiftKind::Lsr, n) => x.checked_shr(n.into()).unwrap_or(0),
            Shift::Immediate(ShiftKind::Asr, n) => ((x as i32) >> n.min(31)) as u32,
            Shift::Immediate(ShiftKind::Ror, n) => x.rotate_right(n.into()),
            Shift::Rrx => (x >> 1) | (read(RegisterInput::Flag(Flag::C))? << 31),
            Shift::Register(..) => unreachable!(),
        })
    }
}

impl MemoryAddress {
    /// First byte of the access. Post-indexing affects only the subsequent writeback.
    pub fn resolve(self, mut read: impl FnMut(RegisterInput) -> Option<u32>) -> Option<u32> {
        match self {
            Self::Literal(address) => Some(address),
            Self::Unknown => None,
            Self::Banked { base, offset } => {
                Some(read(RegisterInput::Banked(base))?.wrapping_add_signed(offset))
            }
            Self::Base(m) => {
                let input = RegisterInput::Register(m.base);
                let base = read(input)?;
                if m.writeback == Writeback::Post {
                    return Some(base);
                }
                let delta = m
                    .offset
                    .delta(|i| if i == input { Some(base) } else { read(i) })?;
                Some(base.wrapping_add(delta))
            }
        }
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

impl MemoryAccess {
    fn transfer(
        address: MemoryAddress,
        range: MemoryRange,
        load: bool,
        direction: MemoryDirection,
    ) -> Self {
        Self {
            address,
            range,
            operation: MemoryOperation::Transfer,
            read: load.then_some(direction),
            write: (!load).then_some(direction),
        }
    }
}

impl<V: RegisterValues, C: super::super::cpu::Target + ?Sized> Effects<'_, V, C> {
    pub(super) fn structure(&self, bytes: u8, elements: u8) -> (u8, bool) {
        match self.instruction.operand(0).unwrap() {
            Operand::Vector(_) => (1, false),
            Operand::Vectors(list) => (
                list.count * 8 / (bytes * elements),
                list.registers().is_none(),
            ),
            Operand::Broadcast(list) | Operand::Lanes(list, _) => (1, list.registers().is_none()),
            _ => unreachable!(),
        }
    }

    /// Data accesses on normal completion, including conditional exclusive stores.
    pub fn memory(&self, mut emit: impl FnMut(MemoryAccess)) {
        let inst = self.instruction;
        let rule = inst.code.register_rule();
        let (address, range, load, maybe) = match rule {
            Rule::Address(Data::Preload) => return,
            Rule::Address(data) => {
                let execute = self.flag_access(true).1;
                if execute != Some(false) {
                    emit(self.direct(data, execute.is_none()));
                }
                return;
            }
            Rule::VectorMemory {
                load,
                width,
                elements,
            } => {
                let bytes = width / 8;
                let (structures, excess) = self.structure(bytes, elements);
                if load && excess {
                    return;
                }
                (
                    inst.data_address(),
                    MemoryRange::contiguous(bytes, elements, structures),
                    load,
                    excess || inst.unpredictable(),
                )
            }
            Rule::Vectors { load, limit, index } => {
                let list = inst.list();
                let excess = list.exceeds(limit);
                if list.count == 0 || load && excess {
                    return;
                }
                // FLDMX/FSTMX skip the last word of the address adjustment.
                let start = index.start(4 * (inst.fields & 255) as i32);
                let address = match inst.operand(0).unwrap() {
                    Operand::Address(a) => MemoryAddress::Literal(a),
                    Operand::Register(r) | Operand::Writeback(r) => {
                        MemoryAddress::Base(Memory::new(r, start))
                    }
                    _ => unreachable!(),
                };
                (
                    address,
                    MemoryRange::contiguous(list.first.bits() / 8, list.count, 1),
                    load,
                    excess || inst.unpredictable(),
                )
            }
            Rule::List { load, pair, index } => {
                let Some(list) = self.list_transfer(load, pair) else {
                    return;
                };
                let elements = list.mask.count_ones() as u8;
                let start = index.start(4 * i32::from(elements));
                let range = if list.variable {
                    MemoryRange::Within {
                        element_bytes: 4,
                        max_elements: elements,
                    }
                } else {
                    MemoryRange::contiguous(4, elements, 1)
                };
                (
                    MemoryAddress::Base(Memory::new(list.base, start)),
                    range,
                    load,
                    list.conditional,
                )
            }
            Rule::Rfe(index) => {
                let (Operand::Register(base) | Operand::Writeback(base)) = inst.operand(0).unwrap()
                else {
                    unreachable!()
                };
                let address = MemoryAddress::Base(Memory::new(base, index.start(8)));
                (
                    address,
                    MemoryRange::contiguous(4, 2, 1),
                    true,
                    inst.unpredictable(),
                )
            }
            Rule::Srs(index) => {
                let Some((target, maybe)) = self.srs_target() else {
                    return;
                };
                let address = match Register::SP.storage(target) {
                    Storage::Banked(base) => MemoryAddress::Banked {
                        base,
                        offset: index.start(8),
                    },
                    _ => MemoryAddress::Unknown,
                };
                (address, MemoryRange::contiguous(4, 2, 1), false, maybe)
            }
            _ => return,
        };
        let execute = self.flag_access(true).1;
        if execute != Some(false) {
            emit(MemoryAccess::transfer(
                address,
                range,
                load,
                MemoryDirection {
                    order: MemoryOrder::Relaxed,
                    conditional: maybe || execute.is_none(),
                },
            ));
        }
    }

    fn direct(&self, data: Data, mut conditional: bool) -> MemoryAccess {
        let inst = self.instruction;
        let mut address = inst.data_address();
        conditional |= inst.unpredictable();
        let (load, bytes, order, exclusive) = match data {
            Data::Core {
                load,
                bytes,
                order,
                exclusive,
                unprivileged,
                ..
            } => {
                conditional |= unprivileged && self.env.mode.is_none_or(|m| m == Mode::Hyp);
                if exclusive && !load {
                    conditional = true;
                    if let MemoryAddress::Base(m) = address
                        && self.reg(0) == m.base
                    {
                        address = MemoryAddress::Unknown;
                    }
                }
                (load, bytes, order, exclusive)
            }
            Data::Table(bytes) => (true, bytes, MemoryOrder::Relaxed, false),
            Data::Debug(load) => (load, 4, MemoryOrder::Relaxed, false),
            Data::Preload => unreachable!(),
        };
        let range = MemoryRange::contiguous(bytes.min(4), bytes.div_ceil(4), 1);
        let mut access =
            MemoryAccess::transfer(address, range, load, MemoryDirection { order, conditional });
        if exclusive {
            access.operation = MemoryOperation::Exclusive;
        }
        access
    }
}
