use super::{DecodeError, Decoder, Instruction, Register, handler::Decode};
use crate::x86::{
    Bitness,
    generated::legacy::{MODRM, SECONDARY, extended, lockable, raw},
};

#[inline]
fn raw_opcode(d: &mut Decoder<'_>, input: u16, inst: &mut Instruction) -> Result<(), DecodeError> {
    let (kind, handler) = raw(d.bitness as usize, input as u8);
    d.read_modrm(kind)?;
    handler.run(d, input, inst)
}

pub(crate) struct Invalid;

impl Decode<u16> for Invalid {
    type Params = ();
    fn read(_: &(), _: &mut Decoder<'_>, _: u16, _: &mut Instruction) -> Result<(), DecodeError> {
        Err(DecodeError::InvalidInstruction)
    }
}

pub(crate) struct Prefix;

impl Decode<u16> for Prefix {
    type Params = u8;
    fn read(
        &segment: &u8,
        d: &mut Decoder<'_>,
        input: u16,
        inst: &mut Instruction,
    ) -> Result<(), DecodeError> {
        let op = input as u8;
        match op {
            0x66 => {
                d.state.osz = 1;
                d.state.prefix66 = 1;
            }
            0x67 => {
                d.state.asz = 1;
                d.asz_nonterm()?;
                inst.set_address_size_bits(d.state.easz);
            }
            0xf2 | 0xf3 => {
                if !d.options.pentium || inst.repeat_prefix() == 0 {
                    inst.set_repeat_prefix(op & 3);
                }
            }
            _ => {
                if d.bitness != Bitness::Bits64 || matches!(segment, 4 | 5) {
                    inst.set_segment_index(segment);
                }
                if segment == 2
                    && (d.bitness != Bitness::Bits64 || !matches!(inst.segment_index(), 4 | 5))
                {
                    d.state.hint = 2;
                } else if segment == 1 {
                    if d.bitness != Bitness::Bits64 || d.state.hint != 2 {
                        d.state.hint = 1;
                    }
                } else if d.bitness != Bitness::Bits64 || matches!(segment, 4 | 5) {
                    d.state.hint = 0;
                }
            }
        }
        after_prefix(d, inst)
    }
}

pub(crate) struct Lock;

impl Decode<u16> for Lock {
    type Params = ();
    fn read(
        _: &(),
        d: &mut Decoder<'_>,
        _: u16,
        inst: &mut Instruction,
    ) -> Result<(), DecodeError> {
        inst.set_lock();
        after_prefix(d, inst)?;
        if d.state.r#mod == 3 || !lockable(inst.code()) {
            return Err(DecodeError::InvalidInstruction);
        }
        Ok(())
    }
}

#[inline]
fn after_prefix(d: &mut Decoder<'_>, inst: &mut Instruction) -> Result<(), DecodeError> {
    d.state.rex = 0;
    d.state.rexw = 0;
    d.state.reg_ext = 0;
    d.state.index_ext = 0;
    d.state.base_ext = 0;
    d.primary_prefixed(inst, d.state.osz)
}

pub(crate) struct Escape;

impl Decode<u16> for Escape {
    type Params = ();
    fn read(
        _: &(),
        d: &mut Decoder<'_>,
        input: u16,
        inst: &mut Instruction,
    ) -> Result<(), DecodeError> {
        let op = d.byte()?;
        let (handler, op) = match op {
            0x38 | 0x3a => {
                let map = if op == 0x38 { 2 } else { 3 };
                let op = d.byte()?;
                d.read_modrm(MODRM[map][usize::from(op)])?;
                (extended(d.bitness as usize, map, op), op)
            }
            0x0f => {
                d.read_modrm(MODRM[4][0])?;
                if d.state.r#mod != 3 {
                    d.read_address(inst, 1, Register::INVALID, 1)?;
                }
                let op = d.byte()?;
                (extended(d.bitness as usize, 4, op), op)
            }
            _ => {
                d.read_modrm(MODRM[1][usize::from(op)])?;
                (&SECONDARY[d.bitness as usize][usize::from(op)], op)
            }
        };
        handler.run(d, (input & 0xff00) | u16::from(op), inst)
    }
}

pub(crate) struct VectorPrefix;

impl Decode<u16> for VectorPrefix {
    type Params = ();
    fn read(
        _: &(),
        d: &mut Decoder<'_>,
        input: u16,
        inst: &mut Instruction,
    ) -> Result<(), DecodeError> {
        let op = input as u8;
        let next = d.window.get(usize::from(d.length));
        let vector = if op == 0x8f {
            next.is_some_and(|b| b & 0x18 != 0)
        } else {
            d.bitness == Bitness::Bits64 || next.is_some_and(|b| b & 0xc0 == 0xc0)
        };
        if vector {
            d.extended(op, inst)
        } else {
            raw_opcode(d, input, inst)
        }
    }
}

pub(crate) struct Rex2;

impl Decode<u16> for Rex2 {
    type Params = ();
    fn read(
        _: &(),
        d: &mut Decoder<'_>,
        input: u16,
        inst: &mut Instruction,
    ) -> Result<(), DecodeError> {
        if !d.apx() {
            return raw_opcode(d, input, inst);
        }
        if d.state.rex != 0 {
            return Err(DecodeError::InvalidInstruction);
        }
        let p = d.byte()?;
        d.state.rex2 = 1;
        d.state.rexw = (p >> 3) & 1;
        d.state.reg_ext = ((p & 4) << 1) | ((p & 0x40) >> 2);
        d.state.index_ext = ((p & 2) << 2) | ((p & 0x20) >> 1);
        d.state.base_ext = ((p & 1) << 3) | (p & 0x10);
        let op = d.byte()?;
        let input = u16::from_le_bytes([op, 6 + d.state.osz + 2 * d.state.rexw]);
        if p >> 7 == 0 {
            raw_opcode(d, input, inst)
        } else {
            d.read_modrm(MODRM[1][usize::from(op)])?;
            SECONDARY[d.bitness as usize][usize::from(op)].run(d, input, inst)
        }
    }
}

impl Decoder<'_> {
    #[inline(always)]
    pub(super) fn primary(&mut self, inst: &mut Instruction) -> Result<(), DecodeError> {
        self.primary_prefixed(inst, 0)
    }

    #[inline(always)]
    fn primary_prefixed(&mut self, inst: &mut Instruction, osz: u8) -> Result<(), DecodeError> {
        // The high byte selects a prefix context: none, REX, or REX2, then W and 66.
        let mut context = osz;
        let mut op = self.byte()?;
        if self.bitness == Bitness::Bits64 {
            while op & 0xf0 == 0x40 {
                self.state.rex = 1;
                self.state.rexw = (op >> 3) & 1;
                context = 2 + osz + 2 * self.state.rexw;
                self.state.reg_ext = (op & 4) << 1;
                self.state.index_ext = (op & 2) << 2;
                self.state.base_ext = (op & 1) << 3;
                op = self.byte()?;
            }
        }
        self.read_modrm(MODRM[0][usize::from(op)])?;
        self.primary_map[usize::from(op)].run(self, u16::from_le_bytes([op, context]), inst)
    }

    #[inline]
    pub(crate) fn legacy_immediate<const N: usize>(&mut self) -> Result<[u8; N], DecodeError> {
        let start = self.length;
        let bytes = self.read()?;
        self.offsets.immediate = start..self.length;
        Ok(bytes)
    }

    #[inline]
    pub(crate) fn legacy_second(&mut self) -> Result<u8, DecodeError> {
        let start = self.length;
        let value = self.byte()?;
        self.offsets.immediate2 = start..start + 1;
        Ok(value)
    }
}
