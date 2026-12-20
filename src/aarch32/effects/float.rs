use super::super::{Access, Instruction, Mode, Operand, Register, Storage, SysReg, generated};
use super::{Effects, FlagEffects, RegisterAccess, RegisterInput, RegisterValues, ResultKind};
use generated::fpscr::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::aarch32) enum Float {
    FromHalf,
    ToHalf,
    ToBfloat,
    Widen,
    Narrow,
    Add,
    Product,
    Divide,
    Sqrt,
    Extremum,
    Compare,
}

pub(in crate::aarch32) struct Control {
    pub op: Float,
    pub half: bool,
    pub standard: bool,
}

impl<V: RegisterValues> Effects<'_, V> {
    fn fpscr(&self, bit: u32) -> Option<bool> {
        self.values
            .read(RegisterInput::System {
                register: SysReg::FPSCR,
                bit,
            })
            .map(|v| v & 1 != 0)
    }

    pub(super) fn scalar_enabled(&self) -> bool {
        let mut fields = generated::FP_VECTOR_MODE;
        while fields != 0 {
            if self.fpscr(fields.trailing_zeros()) == Some(true) {
                return false;
            }
            fields &= fields - 1;
        }
        true
    }

    pub(super) fn fp_control(
        &self,
        Control { op, half, standard }: Control,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        use Float::*;
        let mut read = 0;
        let mut sometimes = if op == Compare { 0 } else { DN };
        let mut status = IOC;
        let mut direct = 0;
        let convert_half = matches!(op, FromHalf | ToHalf);
        if convert_half {
            // FPUnpackCV and FPRoundCV override FZ16 but retain AHP.
            read |= AHP;
        }
        if op != FromHalf {
            let field = if half { FZ16 } else { FZ };
            read |= field;
            let flush = if standard && !half {
                Some(true)
            } else if half && (matches!(op, Sqrt | Compare) || standard && op != Add) {
                None
            } else {
                self.fpscr(field.trailing_zeros())
            };
            if !half && flush != Some(false) {
                status |= IDC;
            }
            if !matches!(op, Widen | Compare | Extremum) {
                read |= RMODE;
                status |= IXC;
                if op != Sqrt {
                    status |= OFC;
                }
            }
            if op == Divide {
                status |= DZC;
            }
            if op == ToHalf {
                status |= UFC;
            } else if !matches!(op, Widen | Compare | Sqrt) {
                // Same-format sums and selections cannot be inexact below the normal range.
                if flush != Some(true) {
                    sometimes |= UFC << ENABLE;
                    if !matches!(op, Add | Extremum) {
                        status |= UFC;
                    }
                }
                // Flushing a tiny result sets UFC even with UFE enabled. For
                // BF16 and extrema a tiny input would already have flushed.
                if flush != Some(false) && !matches!(op, ToBfloat | Extremum) {
                    direct |= UFC;
                }
            }
        }
        if convert_half && self.fpscr(AHP.trailing_zeros()) == Some(true) {
            sometimes &= !DN;
            status &= if op == FromHalf { 0 } else { !OFC };
        }
        if standard {
            read &= AHP | FZ16;
            sometimes = 0;
        } else {
            sometimes |= status << ENABLE;
            let mut mask = status & !direct;
            while mask != 0 {
                let bit = mask.trailing_zeros();
                if self.fpscr(bit + ENABLE) == Some(true) {
                    status &= !(1 << bit);
                }
                mask &= mask - 1;
            }
        }
        let fpscr = Storage::System(SysReg::FPSCR);
        RegisterAccess::mask(
            fpscr,
            RegisterAccess::direction(false, conditional),
            read,
            emit,
        );
        RegisterAccess::mask(fpscr, Access::ConditionalRead, sometimes, emit);
        RegisterAccess::mask(fpscr, Access::ConditionalWrite, status | direct, emit);
    }
}

impl Instruction {
    fn fp_selector(&self, write: bool) -> Option<SysReg> {
        let n = (self.fields >> 16 & 15) as u16;
        (generated::FP_ACCESS[write as usize] & (1 << n) != 0)
            .then(|| SysReg::decode(n, SysReg::FP, write))
    }

    pub(in crate::aarch32) fn fp_status_flags(&self) -> FlagEffects {
        if self.fields & 0xf000 != 0xf000 {
            return FlagEffects::default();
        }
        match self.fp_selector(false) {
            Some(SysReg::FPSCR) => FlagEffects::access(0, FlagEffects::NZCV),
            None => FlagEffects {
                conditional_write: FlagEffects::NZCV,
                ..FlagEffects::access(0, FlagEffects::NZCV)
            },
            _ => FlagEffects::default(),
        }
    }
}

impl<V> Effects<'_, V> {
    pub(super) fn fp_status(&self, conditional: bool, emit: &mut impl FnMut(RegisterAccess)) {
        let i = self.instruction;
        let write = i.fields & (1 << 20) == 0;
        let reg = Register::ALL[(i.fields >> 12 & 15) as usize];
        let selector = i.fp_selector(write);
        let user = self.env.mode == Some(Mode::User);
        if let Some(s) = selector
            && s != SysReg::FPSCR
            && (user || write && s == SysReg::FPSID)
        {
            return;
        }
        if reg == Register::PC {
            if !write && selector == Some(SysReg::FPSCR) {
                emit(RegisterAccess::new(
                    Storage::System(SysReg::FPSCR),
                    RegisterAccess::direction(false, conditional),
                    28,
                    4,
                ));
            }
            return;
        }
        let core = reg.storage(self.env.mode);
        emit(RegisterAccess::word(
            core,
            !write,
            conditional || selector.is_none(),
        ));
        if let Some(s) = selector {
            emit(RegisterAccess::word(Storage::System(s), write, conditional));
        } else if write {
            emit(RegisterAccess::word(
                Storage::System(SysReg::FPSCR),
                true,
                true,
            ));
            if !user {
                emit(RegisterAccess::word(
                    Storage::System(SysReg::FPEXC),
                    true,
                    true,
                ));
            }
        }
    }

    pub(super) fn scalar(
        &self,
        mut inputs: u8,
        width: u8,
        result: ResultKind,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let inst = self.instruction;
        let invalid = matches!(result, ResultKind::Fixed) && inst.code.constrained(inst);
        let register = |i| {
            let Some(Operand::Vector(r)) = inst.operand(i) else {
                unreachable!()
            };
            r
        };
        // All scalar inputs of a given form have the same view and width.
        let mut seen = 0u32;
        while inputs != 0 && !invalid {
            let r = register(inputs.trailing_zeros() as usize);
            inputs &= inputs - 1;
            let bit = 1 << r.number();
            if seen & bit == 0 {
                seen |= bit;
                emit(RegisterAccess::new(
                    r.storage(),
                    RegisterAccess::direction(false, conditional),
                    r.bit_offset(),
                    width.into(),
                ));
            }
        }
        let access = RegisterAccess::direction(true, conditional || invalid);
        if matches!(result, ResultKind::Compare | ResultKind::Convert) {
            emit(RegisterAccess::new(
                Storage::System(SysReg::FPSCR),
                access,
                28,
                4,
            ));
        }
        if !matches!(result, ResultKind::Compare) {
            let d = register(0);
            emit(RegisterAccess::new(
                d.storage(),
                access,
                d.bit_offset(),
                d.bits().into(),
            ));
        }
    }
}
