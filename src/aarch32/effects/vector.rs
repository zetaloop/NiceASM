use super::super::{Access, Offset, Operand, RegList, Register, Storage, VReg, Writeback};
use super::{Condition, Effects, RegisterAccess, RegisterInput, RegisterValues, Runs};

impl RegList {
    pub(in crate::aarch32) fn exceeds(self, limit: u16) -> bool {
        self.first.bits() == 64 && self.count > 16
            || u16::from(self.first.number()) + u16::from(self.count) > limit
    }
}

fn span(mut bit: u32, mut size: u32, access: Access, emit: &mut impl FnMut(RegisterAccess)) {
    while size != 0 {
        let q = VReg(VReg::Q0.0 + (bit / 128) as u8);
        let first = bit % 128;
        let width = size.min(128 - first);
        emit(RegisterAccess::new(
            Storage::Vector(q),
            access,
            first,
            width,
        ));
        size -= width;
        bit += width;
    }
}

fn unknown_vectors(emit: &mut impl FnMut(RegisterAccess)) {
    span(0, 16 * 128, Access::ConditionalWrite, emit);
}

fn bytes(q: VReg, mask: u16, access: Access, emit: &mut impl FnMut(RegisterAccess)) {
    for run in Runs::from_mask(mask.into()) {
        emit(RegisterAccess {
            storage: Storage::Vector(q),
            access,
            bits: Runs {
                first: run.first * 8,
                size: run.size * 8,
                stride: run.stride * 8,
                count: run.count,
            },
        });
    }
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn select(
        &self,
        c: Condition,
        width: u8,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let [dst, left, right] = [0, 1, 2].map(|i| {
            let Some(Operand::Vector(r)) = self.instruction.operand(i) else {
                unreachable!()
            };
            r
        });
        let select = if left == right {
            Some(true)
        } else {
            self.test(c)
        };
        let access = RegisterAccess::direction(false, conditional || select.is_none());
        for (r, take) in [(left, true), (right, false)] {
            if select.is_none_or(|v| v == take) {
                emit(RegisterAccess::new(
                    r.storage(),
                    access,
                    r.bit_offset(),
                    width.into(),
                ));
            }
        }
        emit(RegisterAccess::new(
            dst.storage(),
            RegisterAccess::direction(true, conditional),
            dst.bit_offset(),
            dst.bits().into(),
        ));
    }

    pub(super) fn lookup(
        &self,
        extend: bool,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let inst = self.instruction;
        let table = inst.list();
        if table.registers().is_none() {
            return unknown_vectors(emit);
        }
        let (Some(Operand::Vector(dst)), Some(Operand::Vector(idx))) =
            (inst.operand(0), inst.operand(2))
        else {
            unreachable!()
        };
        let start = table.first.number() * 8;
        let len = table.count * 8;
        let all = u32::MAX >> (32 - len);
        let mut selected = 0;
        let mut write = 0u16;
        let mut possible = 0u16;
        let index = idx.number() * 8;
        let index_q = VReg(VReg::Q0.0 + index / 16);
        if index.wrapping_sub(start) < len {
            selected = 255u32 << (index - start);
        }
        for lane in 0..8 {
            if !extend && selected == all {
                break;
            }
            match self.values.read(RegisterInput::VectorElement {
                register: index_q,
                index: usize::from(index % 16 + lane),
                bytes: 1,
            }) {
                Some(n) if (n as u8) < len => {
                    selected |= 1 << (n as u8);
                    write |= 1 << lane;
                }
                None => {
                    possible |= 1 << lane;
                }
                _ => {}
            }
        }
        // The table spans at most three Q registers, starting on either half.
        let mut read = u64::from(selected) << (start % 16);
        let mut maybe = if possible != 0 {
            u64::from(all & !selected) << (start % 16)
        } else {
            0
        };
        let mut q = VReg::Q0.0 + start / 16;
        let read_access = RegisterAccess::direction(false, conditional);
        if index.wrapping_sub(start) >= len {
            bytes(index_q, 255 << (index % 16), read_access, emit);
        }
        while read | maybe != 0 {
            bytes(VReg(q), read as u16, read_access, emit);
            bytes(VReg(q), maybe as u16, Access::ConditionalRead, emit);
            read >>= 16;
            maybe >>= 16;
            q += 1;
        }
        let q = VReg(VReg::Q0.0 + dst.number() / 2);
        let shift = dst.bit_offset() / 8;
        if !extend {
            write = 255;
            possible = 0;
        }
        bytes(
            q,
            write << shift,
            RegisterAccess::direction(true, conditional),
            emit,
        );
        bytes(q, possible << shift, Access::ConditionalWrite, emit);
    }
}

impl<V> Effects<'_, V> {
    pub(super) fn vector_memory(
        &self,
        load: bool,
        width: u8,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let inst = self.instruction;
        let (base, index, update) = match inst.operand(1).unwrap() {
            Operand::Memory(m) => {
                let index = match m.offset {
                    Offset::Register { index, .. } if index != m.base => Some(index),
                    _ => None,
                };
                (m.base, index, m.writeback != Writeback::None)
            }
            Operand::Address(_) => (Register::PC, None, false),
            _ => unreachable!(),
        };
        let (list, offset, width) = match inst.operand(0).unwrap() {
            Operand::Vector(r) => (RegList::new(r, 1), 0, if load { r.bits() } else { width }),
            Operand::Vectors(list) | Operand::Broadcast(list) => (list, 0, 64),
            Operand::Lanes(list, lane) => (list, lane * width, width),
            _ => unreachable!(),
        };
        let members = list.registers();
        let maybe = conditional || members.is_none();
        let skip = if base == Register::PC && inst.code.relative().is_some_and(|r| r.align) {
            2
        } else {
            0
        };
        let base = base.storage(self.env.mode);
        if members.is_some() || !load {
            emit(RegisterAccess::new(
                base,
                RegisterAccess::direction(false, maybe),
                skip,
                32 - skip,
            ));
        }
        if update {
            emit(RegisterAccess::word(base, true, maybe));
        }
        let Some(members) = members else {
            if load {
                unknown_vectors(emit);
            }
            return;
        };
        if let Some(index) = index {
            emit(RegisterAccess::word(
                index.storage(self.env.mode),
                false,
                conditional,
            ));
        }
        let access = RegisterAccess::direction(load, conditional);
        if list.stride == 1 && width == list.first.bits() {
            span(
                u32::from(list.first.position()),
                u32::from(list.count) * u32::from(width),
                access,
                emit,
            );
        } else {
            for r in members {
                emit(RegisterAccess::new(
                    r.storage(),
                    access,
                    r.bit_offset() + u32::from(offset),
                    u32::from(width),
                ));
            }
        }
    }

    pub(super) fn vectors(
        &self,
        load: bool,
        limit: u16,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let inst = self.instruction;
        let list = inst.list();
        let (base, wb) = match inst.operand(0).unwrap() {
            Operand::Address(_) => (Register::PC, false),
            Operand::Register(r) => (r, false),
            Operand::Writeback(r) => (r, true),
            _ => unreachable!(),
        };
        let base = base.storage(self.env.mode);
        let excess = list.exceeds(limit);
        let maybe = conditional || list.count == 0 || excess;
        // An excessive store still addresses memory. A zero count only uses
        // the base for writeback, including the extra word of FLDMX/FSTMX.
        if (list.count == 0 && wb) || (list.count != 0 && (!load || !excess)) {
            emit(RegisterAccess::word(base, false, maybe));
        }
        if wb {
            emit(RegisterAccess::word(base, true, maybe));
        }
        if excess {
            if load {
                unknown_vectors(emit);
            }
            return;
        }
        let size = u32::from(list.first.bits());
        span(
            u32::from(list.first.position()),
            size * u32::from(list.count),
            RegisterAccess::direction(load, conditional),
            emit,
        );
    }
}
