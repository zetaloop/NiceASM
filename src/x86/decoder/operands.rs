use super::{Code, DecodeError, Decoder, Instruction, Register, handler::Decode};
use crate::x86::instruction::VectorControl;
use crate::x86::metadata::OperandLayout;
use crate::x86::{
    Bitness,
    generated::{
        decode::{VECTOR_PAIRS, VECTOR_TRIPLES},
        vex,
    },
    vex::Head,
};

pub(crate) struct VectorTriple {
    pub banks: [Register; 3],
    pub controls: [VectorControl; 2],
}

pub(crate) struct VectorPair {
    pub banks: [Register; 2],
    pub controls: [[VectorControl; 2]; 2],
}

#[derive(Clone, Copy)]
pub(crate) struct EvexForm {
    pub code: Code,
    pub row: u16,
}

pub(crate) struct Pair<const TAIL: usize, const REG: usize>;

impl<const TAIL: usize, const REG: usize> Decode for Pair<TAIL, REG> {
    type Params = EvexForm;

    #[inline(always)]
    fn read(
        params: &EvexForm,
        decoder: &mut Decoder<'_>,
        _: (),
        instruction: &mut Instruction,
    ) -> Result<(), DecodeError> {
        let form = &VECTOR_PAIRS[usize::from(params.row)];
        let memory = decoder.state.r#mod != 3;
        let control = form.controls[usize::from(memory)][usize::from(decoder.state.bcrc)];
        decoder.read_vector::<2, false, TAIL, REG>(
            instruction,
            params.code,
            &form.banks,
            control,
            memory,
        )
    }
}

pub(crate) struct Triple<const MEMORY: bool, const DISTINCT: bool, const TAIL: usize>;

impl<const MEMORY: bool, const DISTINCT: bool, const TAIL: usize> Decode
    for Triple<MEMORY, DISTINCT, TAIL>
{
    type Params = EvexForm;

    #[inline(always)]
    fn read(
        params: &EvexForm,
        decoder: &mut Decoder<'_>,
        _: (),
        instruction: &mut Instruction,
    ) -> Result<(), DecodeError> {
        let form = &VECTOR_TRIPLES[usize::from(params.row)];
        decoder.read_vector::<3, DISTINCT, TAIL, 0>(
            instruction,
            params.code,
            &form.banks,
            form.controls[usize::from(decoder.state.bcrc)],
            MEMORY,
        )
    }
}

impl Decoder<'_> {
    #[inline]
    pub(crate) fn read_address(
        &mut self,
        instruction: &mut Instruction,
        disp8_scale: i64,
        index_bank: Register,
        tail: u8,
    ) -> Result<(), DecodeError> {
        let state = &self.state;
        let sib = state.sib;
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
            if rm == 4 {
                let b = sib & 7;
                let x = ((sib >> 3) & 7) | state.index_ext;
                let disp_only = mode == 0 && b == 5;
                let base = if disp_only {
                    Register::INVALID
                } else {
                    Register(bank.0 + u16::from(b | state.base_ext))
                };
                let index = if index_bank != Register::INVALID {
                    scale = sib >> 6;
                    Register(index_bank.0 + u16::from((x & 15) | (state.vvvv & 16)))
                } else if x == 4 {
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
                (
                    Register(bank.0 + u16::from(rm | state.base_ext)),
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
        let mut displacement = self.read_displacement(bytes)?;
        if bytes == 1 {
            displacement *= disp8_scale;
        }
        if base == Register::RIP || base == Register::EIP {
            let target = self
                .next_ip()
                .wrapping_add(u64::from(tail))
                .wrapping_add_signed(displacement);
            displacement = if base == Register::EIP {
                i64::from(target as u32)
            } else {
                target as i64
            };
        }
        instruction.decoded_address(base, index, scale, bytes, displacement);
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn read_displacement(&mut self, bytes: u8) -> Result<i64, DecodeError> {
        let start = self.length;
        let value = match bytes {
            0 => return Ok(0),
            1 => i64::from(self.byte()? as i8),
            2 => i64::from(i16::from_le_bytes(self.read()?)),
            4 => i64::from(i32::from_le_bytes(self.read()?)),
            8 => i64::from_le_bytes(self.read()?),
            _ => unreachable!("invalid displacement width"),
        };
        self.offsets.displacement = start..start + bytes;
        Ok(value)
    }

    pub(crate) fn read_moffs(&mut self, instruction: &mut Instruction) -> Result<(), DecodeError> {
        let bytes = 1 << self.state.easz;
        let offset = self.read_displacement(bytes)?;
        instruction.decoded_address(Register::INVALID, Register::INVALID, 0, bytes, offset);
        Ok(())
    }

    #[inline]
    fn read_vector<const N: usize, const DISTINCT: bool, const TAIL: usize, const REG: usize>(
        &mut self,
        instruction: &mut Instruction,
        code: Code,
        banks: &[Register; N],
        control: VectorControl,
        memory: bool,
    ) -> Result<(), DecodeError> {
        if control.scale == 0 {
            return Err(DecodeError::InvalidInstruction);
        }
        if memory {
            self.read_address(
                instruction,
                i64::from(control.scale),
                Register::INVALID,
                TAIL as u8,
            )?;
        }
        if TAIL != 0 {
            instruction.values[0] = u64::from(self.vex_tail::<TAIL, true>()?);
        }
        let state = &self.state;
        let regs = &mut instruction.registers;
        regs[REG] = Register(banks[0].0 + u16::from(state.reg | state.reg_ext));
        if N == 3 {
            let n = if state.mode == 2 {
                state.vvvv
            } else {
                state.vvvv & 7
            };
            regs[1] = Register(banks[1].0 + u16::from(n));
        }
        if !memory {
            regs[N - 1 - REG] =
                Register(banks[N - 1].0 + u16::from(state.rm | state.vector_rm_ext));
        }
        if DISTINCT && ((N == 3 && regs[0] == regs[1]) || (!memory && regs[0] == regs[N - 1])) {
            return Err(DecodeError::InvalidInstruction);
        }
        let layout = match (N, memory, TAIL != 0) {
            (2, false, false) => OperandLayout::RR,
            (2, true, false) if REG == 1 => OperandLayout::MR,
            (2, true, false) => OperandLayout::RM,
            (3, false, false) => OperandLayout::RRR,
            (3, true, false) => OperandLayout::RRM,
            (2, false, true) => OperandLayout::RRI,
            (2, true, true) if REG == 1 => OperandLayout::MRI,
            (2, true, true) => OperandLayout::RMI,
            (3, false, true) => OperandLayout::RRRI,
            (3, true, true) => OperandLayout::RRMI,
            _ => unreachable!("unknown vector operand layout"),
        };
        instruction.decoded_vector(state, code, layout, control);
        Ok(())
    }

    pub(super) fn vex(
        &mut self,
        head: &Head,
        instruction: &mut Instruction,
    ) -> Result<(), DecodeError> {
        self.read_modrm(u8::from(head.modrm))?;
        let form = head.identify(&self.state)?;
        vex::READERS[usize::from(form.shape)](form, self, (), instruction)
    }

    pub(crate) fn bitness(&self) -> Bitness {
        self.bitness
    }

    #[inline]
    pub(crate) fn vex_tail<const N: usize, const IMM: bool>(&mut self) -> Result<u32, DecodeError> {
        let start = self.length;
        let tail = match N {
            1 => u32::from(self.byte()?),
            4 => u32::from_le_bytes(self.read()?),
            _ => unreachable!("invalid immediate width"),
        };
        if IMM {
            self.offsets.immediate = start..self.length;
        }
        Ok(tail)
    }
}
