use super::super::{BankedRegister, Mode, Operand, Psr, Register, Storage};
use super::{Effects, RegisterAccess};

impl<V> Effects<'_, V> {
    pub(super) fn multiple(
        &self,
        load: bool,
        pair: bool,
        mut conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let inst = self.instruction;
        let (base, writeback, operand) = match inst.operand(0).unwrap() {
            op @ Operand::List(_) => (Register::SP, true, op),
            Operand::Register(r) => (r, false, inst.operand(1).unwrap()),
            Operand::Writeback(r) => (r, true, inst.operand(1).unwrap()),
            _ => unreachable!(),
        };
        let mode = self.env.mode;
        let mut bank = mode;
        let mut mask = match operand {
            Operand::UserList(mask) => {
                if mode == Some(Mode::Hyp) {
                    return;
                }
                bank = Some(Mode::User);
                if matches!(mode, None | Some(Mode::User | Mode::System)) {
                    conditional = true;
                    u16::MAX
                } else {
                    mask
                }
            }
            Operand::ExceptionReturn(mask) => {
                if let Some(status) = Psr::SPSR.storage(mode) {
                    emit(RegisterAccess::word(status, false, conditional));
                }
                mask
            }
            Operand::List(mask) => mask,
            _ => unreachable!(),
        };
        // Short lists permit an unspecified set, including PC. Other
        // constrained transfers still operate on the selected registers.
        if mask.count_ones() < 1 + u32::from(pair) {
            mask = u16::MAX;
            conditional = true;
        } else if matches!(operand, Operand::List(_)) {
            let sp = 1 << Register::SP as u8;
            let ends = (1 << Register::LR as u8) | (1 << Register::PC as u8);
            conditional |= pair && (mask & sp != 0 || mask & ends == ends)
                || writeback && (load || pair) && mask & (1 << base as u8) != 0;
        }
        conditional |= base == Register::PC;
        let address = base.storage(mode);
        emit(RegisterAccess::word(address, false, conditional));
        if writeback {
            emit(RegisterAccess::word(address, true, conditional));
        }
        while mask != 0 {
            let r = Register::ALL[mask.trailing_zeros() as usize].storage(bank);
            mask &= mask - 1;
            if r != address || load && !writeback {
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

    pub(super) fn srs(&self, mut conditional: bool, emit: &mut impl FnMut(RegisterAccess)) {
        let mode = self.env.mode;
        if matches!(mode, Some(Mode::User | Mode::System | Mode::Hyp)) {
            return;
        }
        let target = Mode::ALL
            .into_iter()
            .find(|m| *m as u32 == self.instruction.fields & 31);
        conditional |= mode.is_none() || target.is_none();
        match target {
            Some(Mode::Hyp) => return,
            Some(Mode::Monitor) if mode != Some(Mode::Monitor) => {
                if self.env.secure == Some(false) || self.env.el3_aarch32 == Some(false) {
                    return;
                }
                conditional |= self.env.secure.is_none();
            }
            _ => {}
        }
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
