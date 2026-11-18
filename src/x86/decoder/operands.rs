use super::{
    Code, DISTINCT_DESTINATION, DecodeError, Decoder, Instruction, LOCKED, MANDATORY_REP, Register,
};
use crate::x86::instruction::VectorControl;

#[derive(Clone, Copy)]
pub(crate) enum FormTable {
    General,
    Integer,
    Vector,
    Mixed,
}

pub(crate) struct IntegerForm {
    pub lanes: [[(Code, Register); 4]; 3],
    pub flags: u16,
}

pub(crate) struct VectorForm {
    pub code: Code,
    pub banks: [Register; 3],
    pub contexts: u16,
    pub controls: [VectorControl; 2],
    pub flags: u16,
}

fn gpr(bank: Register, number: u8, high_bytes: bool) -> Register {
    if bank == Register::AL && high_bytes && (4..8).contains(&number) {
        Register(Register::AH.0 + u16::from(number - 4))
    } else {
        Register(bank.0 + u16::from(number))
    }
}

impl Decoder<'_> {
    #[inline]
    fn read_address(
        &mut self,
        instruction: &mut Instruction,
        sib: u8,
        disp8_scale: u8,
    ) -> Result<(), DecodeError> {
        let state = &self.state;
        let mode = state.r#mod;
        let rm = state.rm;
        let mut scale = 0;
        let (base, index, disp_only) = if state.easz == 1 {
            const BASE: [Register; 8] = [
                Register::BX,
                Register::BX,
                Register::BP,
                Register::BP,
                Register::SI,
                Register::DI,
                Register::BP,
                Register::BX,
            ];
            const INDEX: [Register; 8] = [
                Register::SI,
                Register::DI,
                Register::SI,
                Register::DI,
                Register::INVALID,
                Register::INVALID,
                Register::INVALID,
                Register::INVALID,
            ];
            let disp_only = mode == 0 && rm == 6;
            let base = if disp_only {
                Register::INVALID
            } else {
                BASE[usize::from(rm)]
            };
            (base, INDEX[usize::from(rm)], disp_only)
        } else {
            let bank = if state.easz == 3 {
                Register::RAX
            } else {
                Register::EAX
            };
            let extension = (state.rexb << 3) | (state.rexb4 << 4);
            if rm == 4 {
                let b = sib & 7;
                let x = ((sib >> 3) & 7) | (state.rexx << 3) | (state.rexx4 << 4);
                let disp_only = mode == 0 && b == 5;
                let base = if disp_only {
                    Register::INVALID
                } else {
                    Register(bank.0 + u16::from(b | extension))
                };
                let index = if x == 4 {
                    Register::INVALID
                } else {
                    scale = sib >> 6;
                    Register(bank.0 + u16::from(x))
                };
                (base, index, disp_only)
            } else if mode == 0 && rm == 5 {
                let base = match (state.mode, state.easz) {
                    (2, 2) => Register::EIP,
                    (2, _) => Register::RIP,
                    _ => Register::INVALID,
                };
                (base, Register::INVALID, true)
            } else {
                let number = if state.mode == 2 { rm | extension } else { rm };
                (
                    Register(bank.0 + u16::from(number)),
                    Register::INVALID,
                    false,
                )
            }
        };
        let bytes = if mode == 1 {
            1
        } else if mode == 2 || disp_only {
            if state.easz == 1 { 2 } else { 4 }
        } else {
            0
        };
        let start = (self.position - self.start) as u8;
        let mut displacement = match bytes {
            0 => 0,
            1 => i64::from(self.byte()? as i8) * i64::from(disp8_scale),
            2 => i64::from(i16::from_le_bytes(self.read()?)),
            _ => i64::from(i32::from_le_bytes(self.read()?)),
        };
        if bytes != 0 {
            self.offsets.displacement = start..start + bytes;
        }
        if base == Register::RIP || base == Register::EIP {
            let target = self.next_ip().wrapping_add_signed(displacement);
            displacement = if base == Register::EIP {
                i64::from(target as u32)
            } else {
                target as i64
            };
        }
        instruction.decoded_address::<0>(base, index, scale, bytes, displacement);
        Ok(())
    }

    pub(super) fn integer(
        &mut self,
        form: &IntegerForm,
        sib: u8,
    ) -> Result<Instruction, DecodeError> {
        let mut instruction = Instruction::default();
        let memory = self.state.r#mod != 3;
        if memory {
            self.read_address(&mut instruction, sib, 1)?;
        }
        let state = &self.state;
        let (code, bank) = form.lanes[usize::from(state.mode)][usize::from(state.eosz)];
        if code == Code::INVALID || (state.lock != 0 && form.flags & LOCKED == 0) {
            return Err(DecodeError::InvalidInstruction);
        }
        let high_bytes = state.rex == 0 && state.rex2 == 0;
        instruction.registers[1] = gpr(
            bank,
            state.reg | (state.rexr << 3) | (state.rexr4 << 4),
            high_bytes,
        );
        if !memory {
            instruction.registers[0] = gpr(
                bank,
                state.rm | (state.rexb << 3) | (state.rexb4 << 4),
                high_bytes,
            );
        }
        let rep = if form.flags & MANDATORY_REP != 0 {
            0
        } else {
            state.rep
        };
        instruction.decoded_integer(state, code, memory, rep);
        Ok(instruction)
    }

    pub(super) fn vector(
        &mut self,
        form: &VectorForm,
        sib: u8,
    ) -> Result<Instruction, DecodeError> {
        let mut instruction = Instruction::default();
        let memory = self.state.r#mod != 3;
        let control = form.controls[usize::from(self.state.bcrc)];
        if control.scale == 0 {
            return Err(DecodeError::InvalidInstruction);
        }
        if memory {
            self.read_address(&mut instruction, sib, control.scale)?;
        }
        let state = &self.state;
        if (state.lock != 0 && form.flags & LOCKED == 0)
            || form.contexts & (1 << (state.mode * 4 + state.eosz)) == 0
        {
            return Err(DecodeError::InvalidInstruction);
        }
        let (r, n, b) = if state.mode == 2 {
            (
                state.reg | (state.rexr << 3) | (state.rexr4 << 4),
                (state.vexdest210 | (state.vexdest3 << 3) | (state.vexdest4 << 4)) ^ 15,
                state.rm | (state.rexb << 3) | (state.rexx << 4),
            )
        } else {
            (state.reg, state.vexdest210 ^ 7, state.rm)
        };
        let regs = &mut instruction.registers;
        regs[0] = Register(form.banks[0].0 + u16::from(r));
        regs[1] = Register(form.banks[1].0 + u16::from(n));
        if !memory {
            regs[2] = Register(form.banks[2].0 + u16::from(b));
        }
        if form.flags & DISTINCT_DESTINATION != 0
            && (regs[0] == regs[1] || (!memory && regs[0] == regs[2]))
        {
            return Err(DecodeError::InvalidInstruction);
        }
        instruction.decoded_vector(state, form.code, memory, control);
        Ok(instruction)
    }
}
