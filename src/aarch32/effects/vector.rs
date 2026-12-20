use super::super::{Access, Operand, RegList, Register, Storage, VReg};
use super::{Effects, RegisterAccess, RegisterInput, RegisterValues, Runs};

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
            size * u32::from(list.first.number()),
            size * u32::from(list.count),
            RegisterAccess::direction(load, conditional),
            emit,
        );
    }
}
