use super::{DecodeError, Decoder, Instruction, Register, sign_extend};
use crate::x86::{
    Bitness, Code,
    generated::legacy::{MAPS, opcode},
};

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

impl Head {
    #[inline]
    fn decode(
        &self,
        d: &mut Decoder<'_>,
        op: u8,
        inst: &mut Instruction,
    ) -> Result<(), DecodeError> {
        d.read_modrm(self.modrm)?;
        (self.read)(d, self.base, op, inst)
    }
}

pub(crate) fn prefix(
    d: &mut Decoder<'_>,
    segment: u16,
    op: u8,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    match op {
        0x66 => {
            d.state.osz = 1;
            d.state.prefix66 = 1;
        }
        0x67 => {
            d.state.asz = 1;
            d.asz_nonterm()?;
        }
        0xf0 => d.state.lock = 1,
        0xf2 | 0xf3 => {
            if !d.options.pentium || d.state.rep == 0 {
                d.state.rep = op & 3;
            }
        }
        _ => {
            let segment = segment as u8;
            if d.bitness != Bitness::Bits64 || matches!(segment, 4 | 5) {
                d.state.seg_ovd = segment;
            }
            if segment == 2 && (d.bitness != Bitness::Bits64 || !matches!(d.state.seg_ovd, 4 | 5)) {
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
    d.state.rex = 0;
    d.state.rexw = 0;
    d.state.rexr = 0;
    d.state.rexx = 0;
    d.state.rexb = 0;
    d.primary(inst)
}

pub(crate) fn escape(
    d: &mut Decoder<'_>,
    _: u16,
    _: u8,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    let op = d.byte()?;
    let (map, op) = match op {
        0x38 => (2, d.byte()?),
        0x3a => (3, d.byte()?),
        0x0f => {
            d.state.map = 4;
            d.read_modrm(MAPS[4][0].modrm)?;
            if d.state.r#mod != 3 {
                d.read_address(inst, 1, Register::INVALID, 1)?;
            }
            let op = d.byte()?;
            let head = &MAPS[4][usize::from(op)];
            return (head.read)(d, head.base, op, inst);
        }
        _ => (1, op),
    };
    d.state.map = map;
    MAPS[usize::from(map)][usize::from(op)].decode(d, op, inst)
}

pub(crate) fn vector_prefix(
    d: &mut Decoder<'_>,
    _: u16,
    op: u8,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    let next = d.data.get(d.position);
    let vector = if op == 0x8f {
        next.is_some_and(|b| b & 0x18 != 0)
    } else {
        d.bitness == Bitness::Bits64 || next.is_some_and(|b| b & 0xc0 == 0xc0)
    };
    if vector {
        d.extended(op, inst)
    } else {
        opcode(op).decode(d, op, inst)
    }
}

pub(crate) fn rex2(
    d: &mut Decoder<'_>,
    _: u16,
    op: u8,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    if d.bitness != Bitness::Bits64 || !d.options.apx {
        return opcode(op).decode(d, op, inst);
    }
    if d.state.rex != 0 {
        return Err(DecodeError::InvalidInstruction);
    }
    let p = d.byte()?;
    d.state.rex2 = 1;
    d.state.map = p >> 7;
    d.state.rexr4 = (p >> 6) & 1;
    d.state.rexx4 = (p >> 5) & 1;
    d.state.rexb4 = (p >> 4) & 1;
    d.state.rexw = (p >> 3) & 1;
    d.state.rexr = (p >> 2) & 1;
    d.state.rexx = (p >> 1) & 1;
    d.state.rexb = p & 1;
    let op = d.byte()?;
    let head = if d.state.map == 0 {
        opcode(op)
    } else {
        &MAPS[1][usize::from(op)]
    };
    head.decode(d, op, inst)
}

impl Decoder<'_> {
    #[inline]
    pub(super) fn primary(&mut self, inst: &mut Instruction) -> Result<(), DecodeError> {
        let mut op = self.byte()?;
        if self.bitness == Bitness::Bits64 {
            while op & 0xf0 == 0x40 {
                self.state.rex = 1;
                self.state.rexw = (op >> 3) & 1;
                self.state.rexr = (op >> 2) & 1;
                self.state.rexx = (op >> 1) & 1;
                self.state.rexb = op & 1;
                op = self.byte()?;
            }
        }
        MAPS[0][usize::from(op)].decode(self, op, inst)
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
