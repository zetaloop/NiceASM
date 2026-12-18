use super::{Address, EncodeError, number, register_size};
use crate::x86::{
    Bitness, Instruction, Register, decoder::legacy::repeat_allowed, generated::legacy,
};

pub(crate) struct Encoding {
    pub banks: [Register; legacy::BANK_COUNT],
    pub shape: u8,
    pub size: u8,
    pub imm: u8,
    pub group: u8,
    pub extra: u8,
    pub flags: u8,
}

impl Encoding {
    const MODRM: u8 = 1;
    const LOCK: u8 = 2;
    const REX2: u8 = 4;
    const MOFFS: u8 = 8;
    const REQUIRE_REX2: u8 = 16;
    const IMM2: u8 = 32;
    const NO_RIP: u8 = 64;
    const NOTRACK: u8 = 128;
}

pub(crate) struct Fields {
    pub r: u8,
    pub b: u8,
    pub op: u8,
    pub imm2: u8,
    pub memory: bool,
    pub mem_b: bool,
    pub addr_size: Option<Bitness>,
    pub imm: u64,
    high_byte: bool,
    rex_byte: bool,
}

impl Fields {
    pub(crate) fn new(form: &Encoding) -> Self {
        Self {
            r: form.group >> 3,
            b: form.group & 7,
            op: 0,
            imm2: 0,
            memory: false,
            mem_b: false,
            addr_size: None,
            imm: 0,
            high_byte: false,
            rex_byte: false,
        }
    }

    #[inline]
    pub(crate) fn number(
        &mut self,
        r: Register,
        bank: Register,
        count: u8,
        bits: Bitness,
    ) -> Result<u8, EncodeError> {
        let count = if bits == Bitness::Bits64 {
            count
        } else {
            count.min(8)
        };
        if bank == Register::AL {
            return self.byte_number(r, count, bits);
        }
        number(r, bank, count).ok_or(EncodeError::Operands)
    }

    fn byte_number(&mut self, r: Register, count: u8, bits: Bitness) -> Result<u8, EncodeError> {
        if let Some(n) = number(r, Register::AH, 4) {
            self.high_byte = true;
            return Ok(4 + n);
        }
        let n = number(r, Register::AL, count).ok_or(EncodeError::Operands)?;
        if (4..8).contains(&n) {
            if bits != Bitness::Bits64 {
                return Err(EncodeError::Operands);
            }
            self.rex_byte = true;
        }
        Ok(n)
    }

    pub(crate) fn mapped(
        reg: Register,
        registers: &[Register],
        bits: Bitness,
    ) -> Result<u8, EncodeError> {
        let count = if bits == Bitness::Bits64 {
            registers.len()
        } else {
            registers.len().min(8)
        };
        registers[..count]
            .iter()
            .position(|&r| r == reg && r != Register::INVALID)
            .map(|n| n as u8)
            .ok_or(EncodeError::Operands)
    }

    pub(crate) fn addr_number(&mut self, r: Register, bits: Bitness) -> Result<u8, EncodeError> {
        let (bank, count, size) = match register_size(r) {
            Some(Bitness::Bits16) => (Register::AX, 8, Bitness::Bits16),
            Some(Bitness::Bits32) => (
                Register::EAX,
                if bits == Bitness::Bits64 { 32 } else { 8 },
                Bitness::Bits32,
            ),
            Some(Bitness::Bits64) if bits == Bitness::Bits64 => {
                (Register::RAX, 32, Bitness::Bits64)
            }
            _ => return Err(EncodeError::Operands),
        };
        self.addr_size = Some(size);
        number(r, bank, count).ok_or(EncodeError::Operands)
    }

    pub(crate) fn addr_fixed(&mut self, r: Register) -> Result<(), EncodeError> {
        self.addr_size = Some(match r {
            Register::AX => Bitness::Bits16,
            Register::EAX => Bitness::Bits32,
            Register::RAX => Bitness::Bits64,
            _ => return Err(EncodeError::Operands),
        });
        Ok(())
    }

    pub(crate) fn far(&mut self, val: u64, width: u8) -> Result<(), EncodeError> {
        let offset = val as u32;
        let segment = val >> 32;
        if width == 4 && offset > u32::from(u16::MAX) {
            return Err(EncodeError::Operands);
        }
        self.imm = if width == 4 {
            u64::from(offset) | (segment << 16)
        } else {
            u64::from(offset) | (segment << 32)
        };
        Ok(())
    }
}

#[inline]
pub(super) fn encode(
    form: &Encoding,
    bits: Bitness,
    inst: &Instruction,
    ip: u64,
    buf: &mut super::Buffer,
) -> Result<usize, EncodeError> {
    let mut f = Fields::new(form);
    legacy::fields(form, bits, inst, &mut f)?;
    let lock = inst.has_lock();
    let rep = inst.repeat_prefix();
    if inst.has_evex_modifiers()
        || (lock && (form.flags & Encoding::LOCK == 0 || !f.memory))
        || (rep != 0 && !repeat_allowed(form.extra & 7, rep, lock, f.memory))
    {
        return Err(EncodeError::Modifiers);
    }
    let memory = f.memory.then(|| inst.memory_fields());
    let allowed = match (form.extra >> 3) & 7 {
        1 => 0b110,
        2 if f.memory => 0b110,
        3 => 0b100,
        4 => 0b011,
        _ => 0b111,
    };
    let requested = match (inst.address_size(), f.addr_size) {
        (Some(a), Some(b)) if a != b => return Err(EncodeError::Address),
        (a, b) => a.or(b).or_else(|| memory.and_then(|m| m.register_size())),
    };
    let size = match requested {
        Some(s) => s,
        None if allowed & (1 << (bits as u8)) != 0 => bits,
        None => Bitness::Bits32,
    };
    if allowed & (1 << (size as u8)) == 0
        || matches!(
            (bits, size),
            (Bitness::Bits64, Bitness::Bits16)
                | (Bitness::Bits16 | Bitness::Bits32, Bitness::Bits64)
        )
    {
        return Err(EncodeError::Address);
    }
    let segment = if inst.has_segment_prefix() {
        let segment = inst.segment();
        let notrack = inst.notrack();
        let indirect = form.flags & Encoding::NOTRACK != 0;
        if notrack || (indirect && segment == Register::DS) {
            // Outside 64-bit mode, 3E also overrides an implicit SS.
            let ss = bits != Bitness::Bits64
                && memory.is_some_and(|m| m.default_segment() == Register::SS);
            match (segment, notrack) {
                (Register::DS, false) if !ss => None,
                (Register::DS, true) if indirect => Some(0x3e),
                (Register::INVALID, true) if indirect && !ss => Some(0x3e),
                _ => return Err(EncodeError::Modifiers),
            }
        } else {
            super::segment_byte(segment, bits, 0)?
        }
    } else {
        None
    };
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
            if form.flags & Encoding::NO_RIP != 0
                && bits == Bitness::Bits64
                && matches!(m.base, Register::RIP | Register::EIP)
            {
                return Err(EncodeError::Address);
            }
            let force_sib = f.mem_b && f.b & 7 == 4 && size != Bitness::Bits16;
            let a = Address::new(bits, size, m, Register::INVALID, force_sib, 32, 1)?;
            if f.mem_b {
                let gpr_base = size != Bitness::Bits16
                    && !matches!(m.base, Register::INVALID | Register::RIP | Register::EIP);
                if (f.b & 7) != (a.mr & 7) || (gpr_base && (f.b >> 3) != a.b) {
                    return Err(EncodeError::Operands);
                }
                b = f.b & 0x18;
            } else {
                b = a.b << 3;
            }
            x = a.x << 3;
            mr = a.mr;
            sib = a.sib;
            width = a.width;
            relative = a.relative;
            displacement = a.disp;
        }
    }
    let prefix = legacy::SIZES[usize::from(form.size)][bits as usize];
    let rex = ((prefix & 2) << 2) | ((f.r >> 3 & 1) << 2) | ((x >> 3 & 1) << 1) | (b >> 3 & 1);
    let high = ((f.r >> 4) << 6) | ((x >> 4) << 5) | ((b >> 4) << 4);
    let rex_len = if high != 0 || form.flags & Encoding::REQUIRE_REX2 != 0 {
        2
    } else {
        usize::from(rex != 0 || f.rex_byte)
    };
    if (rex_len != 0 && f.high_byte) || (rex_len == 2 && form.flags & Encoding::REX2 == 0) {
        return Err(EncodeError::Operands);
    }
    let opcode = inst.code().opcode();
    let op = opcode.byte | (f.op & 7);
    let mut n = 0;
    if let Some(seg) = segment {
        buf[n] = seg;
        n += 1;
    }
    let emit_rep = rep | (prefix >> 2);
    if emit_rep != 0 {
        buf[n] = 0xf0 | emit_rep;
        n += 1;
    }
    if lock {
        buf[n] = 0xf0;
        n += 1;
    }
    if prefix & 1 != 0 {
        buf[n] = 0x66;
        n += 1;
    }
    if size != bits {
        buf[n] = 0x67;
        n += 1;
    }
    if rex_len == 2 {
        buf[n] = 0xd5;
        buf[n + 1] = opcode.map << 7 | high | rex;
        n += 2;
    } else {
        if rex_len == 1 {
            buf[n] = 0x40 | rex;
            n += 1;
        }
        if opcode.map != 0 {
            buf[n] = 0x0f;
            n += 1;
            if opcode.map >= 2 {
                buf[n] = [0x38, 0x3a, 0x0f][usize::from(opcode.map - 2)];
                n += 1;
            }
        }
    }
    if opcode.map != 4 {
        buf[n] = op;
        n += 1;
    }
    if form.flags & Encoding::MODRM != 0 {
        buf[n] = mr | (f.r & 7) << 3;
        n += 1;
    }
    if let Some(s) = sib {
        buf[n] = s;
        n += 1;
    }
    let disp_pos = n;
    buf[n..n + 8].copy_from_slice(&displacement.to_le_bytes());
    n += usize::from(width);
    buf[n..n + 8].copy_from_slice(&f.imm.to_le_bytes());
    n += usize::from(form.imm);
    if form.flags & Encoding::IMM2 != 0 {
        buf[n] = f.imm2;
        n += 1;
    }
    if opcode.map == 4 {
        buf[n] = op;
        n += 1;
    }
    if n > 15 {
        return Err(EncodeError::TooLong);
    }
    if relative != Register::INVALID {
        let rel = super::displacement(relative, displacement, ip.wrapping_add(n as u64))? as u32;
        buf[disp_pos..disp_pos + 4].copy_from_slice(&rel.to_le_bytes());
    }
    Ok(n)
}
