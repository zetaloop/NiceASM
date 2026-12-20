use super::super::{BankedRegister, Mode, Operand, Psr, Register, Storage};
use super::{Effects, RegisterAccess};

pub(in crate::aarch32) enum Index {
    Ia,
    Ib,
    Da,
    Db,
}

impl Index {
    pub(super) fn start(&self, bytes: i32) -> i32 {
        match self {
            Self::Ia => 0,
            Self::Ib => 4,
            Self::Da => 4 - bytes,
            Self::Db => -bytes,
        }
    }
}

pub(super) struct List {
    pub base: Register,
    pub writeback: bool,
    pub mask: u16,
    pub variable: bool,
    pub conditional: bool,
    bank: Option<Mode>,
    restore: bool,
}

impl<V> Effects<'_, V> {
    pub(super) fn list_transfer(&self, load: bool, pair: bool) -> Option<List> {
        let inst = self.instruction;
        let (base, writeback, operand) = match inst.operand(0).unwrap() {
            op @ Operand::List(_) => (Register::SP, true, op),
            Operand::Register(r) => (r, false, inst.operand(1).unwrap()),
            Operand::Writeback(r) => (r, true, inst.operand(1).unwrap()),
            _ => unreachable!(),
        };
        let mode = self.env.mode;
        let mut bank = mode;
        let (Operand::UserList(mut mask)
        | Operand::ExceptionReturn(mut mask)
        | Operand::List(mut mask)) = operand
        else {
            unreachable!()
        };
        // The reserved P bit counts towards the list length, but stores an unknown word.
        let stored_pc = matches!(self.original, super::Original::ListPc);
        if stored_pc {
            mask |= 0x8000;
        }
        let mut arbitrary = mask.count_ones() < 1 + u32::from(pair);
        if matches!(operand, Operand::UserList(_)) {
            if mode == Some(Mode::Hyp) {
                return None;
            }
            bank = Some(Mode::User);
            arbitrary |= matches!(mode, None | Some(Mode::User | Mode::System));
        }
        // Thumb LDM may omit either or both of LR and PC, but no other members.
        let variable = arbitrary || pair && load && mask & 0xc000 == 0xc000;
        if arbitrary {
            mask = u16::MAX;
        }
        Some(List {
            base,
            writeback,
            mask,
            variable,
            conditional: arbitrary || stored_pc || inst.unpredictable(),
            bank,
            restore: matches!(operand, Operand::ExceptionReturn(_)),
        })
    }

    pub(super) fn multiple(
        &self,
        load: bool,
        pair: bool,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let Some(list) = self.list_transfer(load, pair) else {
            return;
        };
        let mode = self.env.mode;
        let conditional = conditional || list.conditional;
        if list.restore
            && let Some(status) = Psr::SPSR.storage(mode)
        {
            emit(RegisterAccess::word(status, false, conditional));
        }
        let address = list.base.storage(mode);
        emit(RegisterAccess::word(address, false, conditional));
        if list.writeback {
            emit(RegisterAccess::word(address, true, conditional));
        }
        let mut mask = list.mask;
        if !list.variable && matches!(self.original, super::Original::ListPc) {
            mask &= !0x8000;
        }
        while mask != 0 {
            let r = Register::ALL[mask.trailing_zeros() as usize].storage(list.bank);
            mask &= mask - 1;
            if r != address || load && !list.writeback {
                emit(RegisterAccess::word(r, load, conditional));
            }
        }
    }

    pub(super) fn eret(&self, conditional: bool, emit: &mut impl FnMut(RegisterAccess)) {
        let m = self.env.mode;
        if m != Some(Mode::Hyp) {
            emit(RegisterAccess::word(
                Register::LR.storage(m),
                false,
                conditional,
            ));
        }
        if m == Some(Mode::Hyp) || m.is_none() && self.env.secure != Some(true) {
            emit(RegisterAccess::word(
                Storage::Banked(BankedRegister::ELR_HYP),
                false,
                conditional,
            ));
        }
        if let Some(status) = Psr::SPSR.storage(m) {
            emit(RegisterAccess::word(status, false, conditional));
        }
        emit(RegisterAccess::word(
            Storage::Register(Register::PC),
            true,
            conditional,
        ));
    }

    pub(super) fn rfe(&self, conditional: bool, emit: &mut impl FnMut(RegisterAccess)) {
        let op = self.instruction.operand(0).unwrap();
        let (Operand::Register(base) | Operand::Writeback(base)) = op else {
            unreachable!()
        };
        let r = base.storage(self.env.mode);
        emit(RegisterAccess::word(r, false, conditional));
        if matches!(op, Operand::Writeback(_)) && base != Register::PC {
            emit(RegisterAccess::word(r, true, conditional));
        }
        emit(RegisterAccess::word(
            Storage::Register(Register::PC),
            true,
            conditional,
        ));
    }

    pub(super) fn srs_target(&self) -> Option<(Option<Mode>, bool)> {
        let mode = self.env.mode;
        if matches!(mode, Some(Mode::User | Mode::System | Mode::Hyp)) {
            return None;
        }
        let target = Mode::from_bits(self.instruction.fields);
        let mut conditional = mode.is_none() || target.is_none();
        match target {
            Some(Mode::Hyp) => return None,
            Some(Mode::Monitor) if mode != Some(Mode::Monitor) => {
                if self.env.secure == Some(false) || self.env.el3_aarch32 == Some(false) {
                    return None;
                }
                conditional |= self.env.secure.is_none();
            }
            _ => {}
        }
        Some((target, conditional))
    }

    pub(super) fn srs(&self, conditional: bool, emit: &mut impl FnMut(RegisterAccess)) {
        let Some((target, maybe)) = self.srs_target() else {
            return;
        };
        let mode = self.env.mode;
        let conditional = conditional || maybe;
        let base = Register::SP.storage(target.or(mode));
        emit(RegisterAccess::word(base, false, conditional));
        emit(RegisterAccess::word(
            Register::LR.storage(mode),
            false,
            conditional,
        ));
        if let Some(status) = Psr::SPSR.storage(mode) {
            emit(RegisterAccess::word(status, false, conditional));
        }
        if self.instruction.writeback().is_some() {
            if target.is_some() {
                emit(RegisterAccess::word(base, true, conditional));
            } else {
                for r in &Register::ALL[..15] {
                    emit(RegisterAccess::word(r.storage(mode), true, true));
                }
            }
        }
    }
}
