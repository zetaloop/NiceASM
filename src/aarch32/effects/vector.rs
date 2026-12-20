use super::super::{Access, Operand, RegList, Register, Storage, VReg};
use super::{Effects, RegisterAccess};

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
