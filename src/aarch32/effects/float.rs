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
    LongProduct,
    Reciprocal,
    ReciprocalSqrt,
    Divide,
    Sqrt,
    Extremum,
    Compare,
    Round { exact: bool, rounding: bool },
    ToFixed { rounding: bool },
    FromFixed { significant: u8, rounding: bool },
}

pub(in crate::aarch32) struct Control {
    pub op: Float,
    pub half: bool,
    pub standard: bool,
}

#[derive(Default)]
struct Fields {
    read: u32,
    conditional: u32,
    exceptions: u32,
    direct: u32,
}

impl Fields {
    fn tiny(&mut self, flush: Option<bool>, inexact: bool, clear: bool) {
        if flush != Some(true) {
            self.conditional |= UFC << ENABLE;
            if inexact {
                self.exceptions |= UFC;
            }
        }
        // FPRoundBase flushes the result before testing UFE.
        if clear && flush != Some(false) {
            self.direct |= UFC;
        }
    }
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
        control: Control,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let standard = control.standard;
        let Fields {
            mut read,
            conditional: mut sometimes,
            exceptions: mut status,
            direct,
        } = self.fields(control);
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

    fn fields(&self, Control { op, half, standard }: Control) -> Fields {
        use Float::*;
        let mut f = Fields::default();
        let mut fraction = 0;
        if matches!(op, FromFixed { .. } | ToFixed { .. })
            && let Some(Operand::Immediate(n)) = self.instruction.operands().next_back()
        {
            let Ok(n) = u8::try_from(n.value()) else {
                return f;
            };
            fraction = n;
        }
        if let FromFixed {
            significant,
            rounding,
        } = op
        {
            f.exceptions = IXC;
            if rounding {
                f.read = RMODE;
            }
            if half {
                if significant >= 16 + fraction {
                    f.exceptions |= OFC;
                }
                if fraction > 14 {
                    f.read |= FZ16;
                    let flush = if standard && fraction > 24 {
                        None
                    } else {
                        self.fpscr(FZ16.trailing_zeros())
                    };
                    f.tiny(flush, fraction > 24, true);
                }
            }
            return f;
        }
        f.exceptions = IOC;
        // A half product is exact at FP32 precision and cannot overflow
        // or underflow an FP32 accumulator with standard rounding.
        if op == LongProduct {
            f.read = FZ16;
            f.exceptions |= IDC | IXC;
            return f;
        }
        // FPUnpackCV and FPRoundCV override FZ16 but retain AHP.
        if matches!(op, FromHalf | ToHalf) {
            f.read |= AHP;
            if self.fpscr(AHP.trailing_zeros()) == Some(true) {
                if op == FromHalf {
                    f.exceptions = 0;
                    return f;
                }
            } else {
                f.conditional |= DN;
                if op == ToHalf {
                    f.exceptions |= OFC
                }
            }
            if op == FromHalf {
                return f;
            }
        } else if !matches!(op, Compare | ToFixed { .. }) {
            f.conditional |= DN;
        }
        let field = if half { FZ16 } else { FZ };
        f.read |= field;
        let flush = if standard && !half {
            Some(true)
        } else if half
            && (matches!(op, Sqrt | Compare | Round { .. } | ToFixed { .. })
                || standard && !matches!(op, Add | Reciprocal))
        {
            None
        } else {
            self.fpscr(field.trailing_zeros())
        };
        if !half && flush != Some(false) {
            f.exceptions |= IDC;
        }
        match op {
            Compare | Widen => (),
            ReciprocalSqrt => f.exceptions |= DZC,
            Reciprocal => {
                f.exceptions |= DZC;
                if flush != Some(true) {
                    f.exceptions |= OFC | IXC;
                }
                if flush != Some(false) {
                    f.direct |= UFC;
                }
            }
            ToFixed { rounding } | Round { rounding, .. } => {
                if rounding {
                    f.read |= RMODE;
                }
                if !matches!(op, Round { exact: false, .. }) && (!half || fraction < 24) {
                    f.exceptions |= IXC;
                }
            }
            Extremum => f.tiny(flush, false, false),
            Sqrt => {
                f.read |= RMODE;
                f.exceptions |= IXC;
            }
            ToHalf => {
                f.read |= RMODE;
                f.exceptions |= IXC | UFC;
            }
            Narrow | ToBfloat | Product | Divide | Add => {
                f.read |= RMODE;
                f.exceptions |= OFC | IXC;
                if op == Divide {
                    f.exceptions |= DZC;
                }
                // Same-format sums are exact below the normal range. A tiny
                // BF16 result already has a subnormal FP32 input.
                f.tiny(flush, op != Add, op != ToBfloat);
            }
            LongProduct | FromHalf | FromFixed { .. } => unreachable!(),
        }
        f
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
