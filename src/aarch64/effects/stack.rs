use super::{
    Effects, ExceptionLevel, RegisterInput, RegisterValues, cpu, generated::registers, input,
};
use crate::aarch64::{
    Code, Mnemonic, Offset, Operand, PstateField, Register, RegisterClass, SysReg,
};

pub(in crate::aarch64) enum Stack {
    Writeback(Operand),
    Compute(Mnemonic, Operand, Operand),
}

impl<V: RegisterValues, C: cpu::Target + ?Sized> Effects<'_, V, C> {
    /// Byte adjustment of the current stack on normal completion, excluding tag and
    /// authentication changes. Returns `None` if the stack can change or the adjustment varies.
    pub fn stack_delta(&self) -> Option<i64> {
        let i = self.instruction;
        let (e, tables) =
            self.executing(&super::generated::execution(i), &mut cpu::Inputs::default())?;
        let env = e.env;
        match i.code() {
            Code::MSR_SI_PSTATE => {
                if env.el == Some(ExceptionLevel::EL0) && i.fields >> 16 & 7 != 3 {
                    return None;
                }
                if PstateField::read(i.fields) == Some(PstateField::SpSel) {
                    return (env.spsel? == (i.fields >> 8 & 1 != 0)).then_some(0);
                }
            }
            Code::MSR_SR_SYSTEMMOVE | Code::MRS_RS_SYSTEMMOVE => {
                if i.trace_transfer() && env.el == Some(ExceptionLevel::EL0) {
                    return None;
                }
                // SP_EL0 is accessible by name only when it is not the current stack.
                let write = i.code() == Code::MSR_SR_SYSTEMMOVE;
                let reg = SysReg::decode((i.fields >> 5) as u16 | 0x8000, write);
                if matches!(
                    reg,
                    SysReg::SP_EL0 | SysReg::SP_EL1 | SysReg::SP_EL2 | SysReg::SPSEL
                ) {
                    e.transfer()?;
                    if reg == SysReg::SPSEL && write {
                        let r = Register::new(RegisterClass::X, (i.fields & 31) as u8)?;
                        return (env.spsel? == (input::scalar(e.values, r.into())? & 1 != 0))
                            .then_some(0);
                    }
                }
            }
            Code::ERET_64E_BRANCH_REG
            | Code::ERETAA_64E_BRANCH_REG
            | Code::ERETAB_64E_BRANCH_REG
            | Code::DRPS_64E_BRANCH_REG
            | Code::TEXIT_TE_BRANCH_REG => {
                let selected = env.spsel?;
                let levels = match tables {
                    Some(t) => t.levels(),
                    None => 1 << env.el? as u8,
                };
                for (bank, [_, register, ..]) in registers::BANKS.into_iter().enumerate() {
                    let el = bank + 1;
                    if levels & (1 << el) == 0 {
                        continue;
                    }
                    let bit = |bit| {
                        e.values
                            .read(RegisterInput::System { register, bit })
                            .map(|v| v & 1 != 0)
                    };
                    if bit(4)? || bit(0)? != selected {
                        return None;
                    }
                    if selected && (bit(2)? != (el & 1 != 0) || bit(3)? != (el & 2 != 0)) {
                        return None;
                    }
                }
            }
            Code::DCPS1_DC_EXCEPTION | Code::DCPS2_DC_EXCEPTION | Code::DCPS3_DC_EXCEPTION => {
                return (env.spsel? && env.el? as u32 >= i.fields & 3 && e.debug_levels() != 0)
                    .then_some(0);
            }
            Code::TENTER_TE_EXCEPTION => return env.spsel?.then_some(0),
            Code::SMC_EX_EXCEPTION
            | Code::HVC_EX_EXCEPTION
            | Code::SVC_EX_EXCEPTION
            | Code::BRK_EX_EXCEPTION => return e.same_stack().then_some(0),
            code if registers::fault(code) => {
                return (e.same_stack() || registers::control(i, e.values).taken == Some(false))
                    .then_some(0);
            }
            _ => (),
        }
        match super::generated::stack(i) {
            None => Some(0),
            Some(Stack::Writeback(Operand::Memory(m))) => {
                let delta = match m.offset {
                    Offset::Immediate(n) => n.signed(),
                    Offset::Register(r) => input::scalar(e.values, r.into())? as i64,
                    Offset::VectorLength(_) => unreachable!(),
                };
                (delta == 0 || !i.unpredictable()).then_some(delta)
            }
            Some(Stack::Compute(mnemonic, Operand::Register(base), op)) => {
                e.arithmetic(mnemonic, base.register, op)
            }
            _ => unreachable!(),
        }
    }

    fn same_stack(&self) -> bool {
        self.env.spsel == Some(true)
            && self
                .env
                .el
                .is_some_and(|el| el != ExceptionLevel::EL0 && self.entry_levels() == 1 << el as u8)
    }

    fn arithmetic(&self, mnemonic: Mnemonic, base: Register, op: Operand) -> Option<i64> {
        // A full-width SP-relative adjustment is independent of the initial address.
        let sp = if base == Register::SP {
            0
        } else {
            self.values.read(RegisterInput::Register(Register::SP))?
        };
        let left = if base.root() == Some(Register::SP) {
            sp
        } else {
            input::scalar(&self.values, base.into())?
        };
        let arg = match (mnemonic, op) {
            (Mnemonic::IRG, _) => 0,
            (
                Mnemonic::ADDVL | Mnemonic::ADDPL | Mnemonic::ADDSVL | Mnemonic::ADDSPL,
                Operand::Immediate(n),
            ) if n != 0 => {
                let length = match mnemonic {
                    Mnemonic::ADDVL => self.env.vl_bytes?,
                    Mnemonic::ADDPL => self.env.vl_bytes? / 8,
                    Mnemonic::ADDSVL => self.env.svl_bytes?,
                    _ => self.env.svl_bytes? / 8,
                };
                n.wrapping_mul(length.into())
            }
            (_, Operand::Immediate(n)) => n,
            (_, Operand::ShiftedImmediate(n)) => n.value() << n.shift.get(),
            (_, Operand::Register(r)) => {
                let value = if r.register.root() == base.root() {
                    left
                } else {
                    input::scalar(&self.values, r.into())?
                };
                r.extend(value)
            }
            _ => unreachable!(),
        };
        let result = match mnemonic {
            Mnemonic::SUB | Mnemonic::SUBG | Mnemonic::SUBPT => left.wrapping_sub(arg),
            Mnemonic::AND => left & arg,
            Mnemonic::ORR => left | arg,
            Mnemonic::EOR => left ^ arg,
            _ => left.wrapping_add(arg),
        };
        let result = if base.class() == RegisterClass::W {
            u64::from(result as u32)
        } else {
            result
        };
        Some(result.wrapping_sub(sp) as i64)
    }
}
