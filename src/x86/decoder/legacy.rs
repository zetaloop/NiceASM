use super::{DecodeError, Decoder, Instruction, Register, sign_extend};
use crate::x86::{Code, generated::legacy::MAPS};

#[derive(Clone, Copy)]
pub(crate) struct Head {
    pub base: u16,
    pub modrm: u8,
    pub read: fn(&mut Decoder<'_>, u16, u8, &mut Instruction) -> Result<(), DecodeError>,
}

pub(crate) struct Form {
    pub code: Code,
    pub regs: [Register; 3],
    pub read: fn(&mut Decoder<'_>, &Form, u8, &mut Instruction) -> Result<(), DecodeError>,
}

impl Decoder<'_> {
    pub(super) fn legacy(&mut self, mut op: u8) -> Result<Instruction, DecodeError> {
        let map = MAPS[usize::from(self.state.map)];
        let mut head = map[usize::from(op)];
        self.read_modrm(head.modrm)?;
        let mut instruction = Instruction::default();
        if self.state.map == 4 {
            if self.state.r#mod != 3 {
                self.read_address(&mut instruction, 1, Register::INVALID, 1)?;
            }
            op = self.byte()?;
            head = map[usize::from(op)];
        }
        (head.read)(self, head.base, op, &mut instruction)?;
        Ok(instruction)
    }

    #[inline]
    pub(crate) fn legacy_immediate<const BITS: u8, const SIGNED: bool>(
        &mut self,
    ) -> Result<u64, DecodeError> {
        let start = (self.position - self.start) as u8;
        let v = self.value(BITS)?;
        self.offsets.immediate = start..start + BITS / 8;
        Ok(if SIGNED {
            sign_extend(v, BITS) as u64
        } else {
            v
        })
    }

    #[inline]
    pub(crate) fn legacy_second(&mut self) -> Result<u8, DecodeError> {
        let start = (self.position - self.start) as u8;
        let value = self.byte()?;
        self.offsets.immediate2 = start..start + 1;
        Ok(value)
    }
}
