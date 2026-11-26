use super::{DecodeError, Decoder, Instruction, Register};
use crate::x86::{
    Bitness,
    generated::legacy::{MAPS, lockable, opcode},
    instruction::Header,
};

#[derive(Clone, Copy)]
pub(crate) struct Head {
    pub base: u16,
    pub modrm: u8,
    pub read: fn(&mut Decoder<'_>, u16, u8, &mut Instruction) -> Result<(), DecodeError>,
}

pub(crate) type Reader =
    fn(&mut Decoder<'_>, &Form, u8, &mut Instruction) -> Result<(), DecodeError>;

#[repr(C)]
pub(crate) struct Form {
    pub header: Header,
    pub regs: [Register; 3],
    pub reader: u16,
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
            inst.set_address_size_bits(d.state.easz);
        }
        0xf2 | 0xf3 => {
            if !d.options.pentium || inst.repeat_prefix() == 0 {
                inst.set_repeat_prefix(op & 3);
            }
        }
        _ => {
            let segment = segment as u8;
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

pub(crate) fn lock(
    d: &mut Decoder<'_>,
    _: u16,
    _: u8,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    inst.set_lock();
    after_prefix(d, inst)?;
    if d.state.r#mod == 3 || !lockable(inst.code()) {
        return Err(DecodeError::InvalidInstruction);
    }
    Ok(())
}

#[inline]
fn after_prefix(d: &mut Decoder<'_>, inst: &mut Instruction) -> Result<(), DecodeError> {
    d.state.rex = 0;
    d.state.rexw = 0;
    d.state.reg_ext = 0;
    d.state.index_ext = 0;
    d.state.base_ext = 0;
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
    MAPS[map][usize::from(op)].decode(d, op, inst)
}

pub(crate) fn vector_prefix(
    d: &mut Decoder<'_>,
    _: u16,
    op: u8,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    let next = d.window.get(usize::from(d.length));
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
    if !d.apx() {
        return opcode(op).decode(d, op, inst);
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
    let head = if p >> 7 == 0 {
        opcode(op)
    } else {
        &MAPS[1][usize::from(op)]
    };
    head.decode(d, op, inst)
}

impl Decoder<'_> {
    #[inline(always)]
    pub(super) fn primary(&mut self, inst: &mut Instruction) -> Result<(), DecodeError> {
        let mut op = self.byte()?;
        if self.bitness == Bitness::Bits64 {
            while op & 0xf0 == 0x40 {
                self.state.rex = 1;
                self.state.rexw = (op >> 3) & 1;
                self.state.reg_ext = (op & 4) << 1;
                self.state.index_ext = (op & 2) << 2;
                self.state.base_ext = (op & 1) << 3;
                op = self.byte()?;
            }
        }
        MAPS[0][usize::from(op)].decode(self, op, inst)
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
