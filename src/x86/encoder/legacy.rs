use super::{Address, EncodeError, number, register_size};
use crate::x86::{
    Bitness, Instruction, Modifiers, Register, Repeat, decoder::legacy::repeat_allowed,
    generated::legacy,
};

pub(crate) struct Encoding {
    pub banks: [Register; legacy::BANK_COUNT],
    pub shape: u8,
    pub size: u8,
    pub imm: i8,
    pub digit: u8,
    pub repeat: u8,
    pub flags: u8,
}

impl Encoding {
    const MODRM: u8 = 1;
    const LOCK: u8 = 2;
    const REX2: u8 = 4;
    const MOFFS: u8 = 8;
    const REQUIRE_REX2: u8 = 16;
}

pub(crate) struct Fields {
    pub r: u8,
    pub b: u8,
    pub op: u8,
    pub memory: bool,
    imm: u64,
    high_byte: bool,
    rex_byte: bool,
}

impl Fields {
    pub(crate) fn new(form: &Encoding) -> Self {
        Self {
            r: form.digit,
            b: 0,
            op: 0,
            memory: false,
            imm: 0,
            high_byte: false,
            rex_byte: false,
        }
    }

    pub(crate) fn number(
        &mut self,
        r: Register,
        bank: Register,
        count: u8,
        bits: Bitness,
    ) -> Result<u8, EncodeError> {
        if bank == Register::AL
            && let Some(n) = number(r, Register::AH, 4)
        {
            self.high_byte = true;
            return Ok(4 + n);
        }
        let n = number(
            r,
            bank,
            if bits == Bitness::Bits64 {
                count
            } else {
                count.min(8)
            },
        )
        .ok_or(EncodeError::Operands)?;
        if bank == Register::AL && (4..8).contains(&n) {
            if bits != Bitness::Bits64 {
                return Err(EncodeError::Operands);
            }
            self.rex_byte = true;
        }
        Ok(n)
    }

    pub(crate) fn immediate(&mut self, val: u64, width: i8) -> Result<(), EncodeError> {
        let shift = 64 - 8 * u32::from(width.unsigned_abs());
        let field = val << shift;
        if (if width < 0 {
            ((field as i64) >> shift) as u64
        } else {
            field >> shift
        }) != val
        {
            return Err(EncodeError::Operands);
        }
        self.imm = val;
        Ok(())
    }
}

pub(super) fn encode(
    form: &Encoding,
    bits: Bitness,
    inst: &Instruction,
    ip: u64,
    out: &mut Vec<u8>,
) -> Result<usize, EncodeError> {
    let f = legacy::fields(form, bits, inst)?;
    let modifiers = inst.modifiers();
    let rep = inst.repeat_prefix();
    if (modifiers.lock && (form.flags & Encoding::LOCK == 0 || !f.memory))
        || (rep != 0 && !repeat_allowed(form.repeat, rep, modifiers.lock, f.memory))
        || modifiers
            != (Modifiers {
                lock: modifiers.lock,
                repeat: modifiers.repeat,
                ..Modifiers::default()
            })
    {
        return Err(EncodeError::Modifiers);
    }
    let memory = f.memory.then(|| inst.memory());
    let size = inst
        .address_size()
        .or_else(|| memory.and_then(|m| register_size(m.base).or_else(|| register_size(m.index))))
        .unwrap_or(bits);
    if matches!(
        (bits, size),
        (Bitness::Bits64, Bitness::Bits16) | (Bitness::Bits16 | Bitness::Bits32, Bitness::Bits64)
    ) {
        return Err(EncodeError::Address);
    }
    let segment = super::segment_byte(inst.segment(), bits, 0)?;
    let mut mr = 0xc0 | (f.b & 7);
    let mut b = f.b | f.op;
    let mut x = 0;
    let mut sib = None;
    let mut displacement = 0;
    let mut width = 0;
    let mut relative = Register::INVALID;
    if let Some(m) = memory {
        if form.flags & Encoding::MOFFS != 0 {
            width = size.bits() / 8;
            if m.base != Register::INVALID || m.index != Register::INVALID || m.scale != 1 {
                return Err(EncodeError::Address);
            }
            if (m.displacement_size != 0 && m.displacement_size != width)
                || (width == 2
                    && i16::try_from(m.displacement).is_err()
                    && u16::try_from(m.displacement).is_err())
                || (width == 4
                    && i32::try_from(m.displacement).is_err()
                    && u32::try_from(m.displacement).is_err())
            {
                return Err(EncodeError::Displacement);
            }
            displacement = m.displacement as u64;
        } else {
            let a = Address::new(bits, size, m, Register::INVALID, false, 32)?;
            b = a.b << 3;
            x = a.x << 3;
            mr = a.mr;
            sib = a.sib;
            width = a.width;
            relative = a.relative;
            displacement = a.disp;
        }
    }
    let prefix = legacy::SIZES[usize::from(form.size)][bits as usize];
    let rex = ((prefix >> 1) << 3) | ((f.r >> 3 & 1) << 2) | ((x >> 3 & 1) << 1) | (b >> 3 & 1);
    let high = ((f.r >> 4) << 6) | ((x >> 4) << 5) | ((b >> 4) << 4);
    let rex_len = if high != 0 || form.flags & Encoding::REQUIRE_REX2 != 0 {
        2
    } else {
        usize::from(rex != 0 || f.rex_byte)
    };
    if (rex_len != 0 && f.high_byte) || (rex_len == 2 && form.flags & Encoding::REX2 == 0) {
        return Err(EncodeError::Operands);
    }
    let immediate = form.imm.unsigned_abs() as usize;
    let len = usize::from(segment.is_some())
        + usize::from(modifiers.lock)
        + usize::from(modifiers.repeat != Repeat::None)
        + usize::from(prefix & 1 != 0)
        + usize::from(size != bits)
        + rex_len
        + 1
        + usize::from(form.flags & Encoding::MODRM != 0)
        + usize::from(sib.is_some())
        + usize::from(width)
        + immediate;
    if len > 15 {
        return Err(EncodeError::TooLong);
    }
    displacement = super::displacement(relative, displacement, ip.wrapping_add(len as u64))?;
    out.reserve(len);
    if let Some(seg) = segment {
        out.push(seg);
    }
    if modifiers.repeat != Repeat::None {
        out.push(if modifiers.repeat == Repeat::Rep {
            0xf3
        } else {
            0xf2
        });
    }
    if modifiers.lock {
        out.push(0xf0);
    }
    if prefix & 1 != 0 {
        out.push(0x66);
    }
    if size != bits {
        out.push(0x67);
    }
    if rex_len == 2 {
        out.extend_from_slice(&[0xd5, high | rex]);
    } else if rex_len == 1 {
        out.push(0x40 | rex);
    }
    out.push(inst.code().opcode().byte | (f.op & 7));
    if form.flags & Encoding::MODRM != 0 {
        out.push(mr | (f.r & 7) << 3);
    }
    if let Some(s) = sib {
        out.push(s);
    }
    out.extend_from_slice(&displacement.to_le_bytes()[..usize::from(width)]);
    out.extend_from_slice(&f.imm.to_le_bytes()[..immediate]);
    Ok(len)
}
