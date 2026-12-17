use super::{DecodeError, Decoder, Instruction, Register};
use crate::x86::{Bitness, generated::vex, vex::Head};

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
        instruction.set_address_size_bits(state.easz);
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
        instruction.set_address_size_bits(self.state.easz);
        instruction.decoded_address(Register::INVALID, Register::INVALID, 0, bytes, offset);
        Ok(())
    }

    pub(super) fn vex(
        &mut self,
        head: Head,
        instruction: &mut Instruction,
    ) -> Result<(), DecodeError> {
        self.read_modrm((head.0 >> 15) as u8)?;
        let (code, form) = head.identify(&self.state)?;
        vex::READERS[usize::from(form.shape)](form, self, code, instruction)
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
