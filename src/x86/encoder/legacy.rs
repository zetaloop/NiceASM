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

    pub(crate) const fn moffs(&self) -> bool {
        self.flags & Self::MOFFS != 0
    }

    #[cfg(feature = "alloc")]
    pub(super) fn tail(&self, map: u8) -> u8 {
        self.imm + u8::from(self.flags & Self::IMM2 != 0) + u8::from(map == 4)
    }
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
    pub(crate) const fn new(form: &Encoding) -> Self {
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
    pub(crate) const fn number(
        &mut self,
        r: Register,
        bank: Register,
        count: u8,
        bits: Bitness,
    ) -> Result<u8, EncodeError> {
        let count = if matches!(bits, Bitness::Bits64) || count < 8 {
            count
        } else {
            8
        };
        if bank.0 == Register::AL.0 {
            return self.byte_number(r, count, bits);
        }
        Ok(need!(number(r, bank, count), Operands))
    }

    const fn byte_number(
        &mut self,
        r: Register,
        count: u8,
        bits: Bitness,
    ) -> Result<u8, EncodeError> {
        if let Some(n) = number(r, Register::AH, 4) {
            self.high_byte = true;
            return Ok(4 + n);
        }
        let n = need!(number(r, Register::AL, count), Operands);
        if n >= 4 && n < 8 {
            if !matches!(bits, Bitness::Bits64) {
                return Err(EncodeError::Operands);
            }
            self.rex_byte = true;
        }
        Ok(n)
    }

    pub(crate) const fn mapped(
        reg: Register,
        registers: &[Register],
        bits: Bitness,
    ) -> Result<u8, EncodeError> {
        let mut n = 0;
        while n < registers.len() && (matches!(bits, Bitness::Bits64) || n < 8) {
            if registers[n].0 == reg.0 && reg.0 != Register::INVALID.0 {
                return Ok(n as u8);
            }
            n += 1;
        }
        Err(EncodeError::Operands)
    }

    pub(crate) const fn addr_number(
        &mut self,
        r: Register,
        bits: Bitness,
    ) -> Result<u8, EncodeError> {
        let (bank, count, size) = match register_size(r) {
            Some(Bitness::Bits16) => (Register::AX, 8, Bitness::Bits16),
            Some(Bitness::Bits32) => (
                Register::EAX,
                if matches!(bits, Bitness::Bits64) {
                    32
                } else {
                    8
                },
                Bitness::Bits32,
            ),
            Some(Bitness::Bits64) if matches!(bits, Bitness::Bits64) => {
                (Register::RAX, 32, Bitness::Bits64)
            }
            _ => return Err(EncodeError::Operands),
        };
        self.addr_size = Some(size);
        Ok(need!(number(r, bank, count), Operands))
    }

    pub(crate) const fn addr_fixed(&mut self, r: Register) -> Result<(), EncodeError> {
        self.addr_size = Some(match r {
            Register::AX => Bitness::Bits16,
            Register::EAX => Bitness::Bits32,
            Register::RAX => Bitness::Bits64,
            _ => return Err(EncodeError::Operands),
        });
        Ok(())
    }

    pub(crate) const fn far(&mut self, val: u64, width: u8) -> Result<(), EncodeError> {
        let offset = val as u32;
        let segment = val >> 32;
        if width == 4 && offset > u16::MAX as u32 {
            return Err(EncodeError::Operands);
        }
        self.imm = if width == 4 {
            (offset as u64) | (segment << 16)
        } else {
            (offset as u64) | (segment << 32)
        };
        Ok(())
    }
}

#[inline]
pub(super) const fn encode(
    form: &Encoding,
    bits: Bitness,
    inst: &Instruction,
    ip: u64,
    buf: &mut super::Buffer,
) -> Result<usize, EncodeError> {
    if form.extra >= 64
        && matches!(bits, Bitness::Bits64)
        && inst.raw_flags() == 0
        && !inst.has_memory()
    {
        let reg = (form.extra >> 7) as usize;
        let rm = reg ^ 1;
        let r = need!(number(inst.registers[reg], form.banks[reg], 32), Operands);
        let b = need!(number(inst.registers[rm], form.banks[rm], 32), Operands);
        let opcode = inst.code().opcode();
        if r | b < 16 && opcode.map == 0 {
            let prefix = legacy::SIZES[form.size as usize][bits as usize];
            let rex = ((prefix & 2) << 2) | ((r >> 3) << 2) | (b >> 3);
            let n = (rex != 0) as usize;
            buf[0] = 0x40 | rex;
            buf[n] = opcode.byte;
            buf[n + 1] = 0xc0 | ((r & 7) << 3) | (b & 7);
            return Ok(n + 2);
        }
    }
    let mut f = Fields::new(form);
    pass!(legacy::fields(form, bits, inst, &mut f));
    let lock = inst.has_lock();
    let rep = inst.repeat_prefix();
    if inst.has_evex_modifiers()
        || (lock && (form.flags & Encoding::LOCK == 0 || !f.memory))
        || (rep != 0 && !repeat_allowed(form.extra & 7, rep, lock, f.memory))
    {
        return Err(EncodeError::Modifiers);
    }
    let memory = if f.memory { Some(inst) } else { None };
    let allowed = match (form.extra >> 3) & 7 {
        1 => 0b110,
        2 if f.memory => 0b110,
        3 => 0b100,
        4 => 0b011,
        _ => 0b111,
    };
    let size = pass!(inst.encoding_size(bits, f.memory, f.addr_size, allowed));
    let segment = if inst.has_segment_prefix() {
        let segment = inst.segment();
        let notrack = inst.notrack();
        let indirect = form.flags & Encoding::NOTRACK != 0;
        if notrack || (indirect && segment.0 == Register::DS.0) {
            // Outside 64-bit mode, 3E also overrides an implicit SS.
            let ss = !matches!(bits, Bitness::Bits64)
                && f.memory
                && inst.default_segment().0 == Register::SS.0;
            match (segment, notrack) {
                (Register::DS, false) if !ss => None,
                (Register::DS, true) if indirect => Some(0x3e),
                (Register::INVALID, true) if indirect && !ss => Some(0x3e),
                _ => return Err(EncodeError::Modifiers),
            }
        } else {
            pass!(super::segment_byte(segment, bits, 0))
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
        if form.moffs() {
            width = size.bits() / 8;
            if m.base.0 != Register::INVALID.0
                || m.index.0 != Register::INVALID.0
                || m.scale_bits() != 0
            {
                return Err(EncodeError::Address);
            }
            let offset = m.displacement();
            if (m.displacement_size() != 0 && m.displacement_size() != width)
                || (width == 2 && (offset < i16::MIN as i64 || offset > u16::MAX as i64))
                || (width == 4 && (offset < i32::MIN as i64 || offset > u32::MAX as i64))
            {
                return Err(EncodeError::Displacement);
            }
            displacement = offset as u64;
        } else {
            if form.flags & Encoding::NO_RIP != 0
                && matches!(bits, Bitness::Bits64)
                && matches!(m.base, Register::RIP | Register::EIP)
            {
                return Err(EncodeError::Address);
            }
            let force_sib = f.mem_b && f.b & 7 == 4 && !matches!(size, Bitness::Bits16);
            let a = pass!(Address::new(
                bits,
                size,
                m,
                Register::INVALID,
                force_sib,
                32,
                1
            ));
            if f.mem_b {
                let gpr_base = !matches!(size, Bitness::Bits16)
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
    let prefix = legacy::SIZES[form.size as usize][bits as usize];
    let rex = ((prefix & 2) << 2) | ((f.r >> 3 & 1) << 2) | ((x >> 3 & 1) << 1) | (b >> 3 & 1);
    let high = ((f.r >> 4) << 6) | ((x >> 4) << 5) | ((b >> 4) << 4);
    let rex_len = if high != 0 || form.flags & Encoding::REQUIRE_REX2 != 0 {
        2
    } else {
        (rex != 0 || f.rex_byte) as usize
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
    if size as u8 != bits as u8 {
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
                buf[n] = [0x38, 0x3a, 0x0f][(opcode.map - 2) as usize];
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
    super::put(buf, n, &displacement.to_le_bytes());
    n += width as usize;
    super::put(buf, n, &f.imm.to_le_bytes());
    n += form.imm as usize;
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
    if relative.0 != Register::INVALID.0 {
        let rel = pass!(super::displacement(
            relative,
            displacement,
            ip.wrapping_add(n as u64)
        )) as u32;
        super::put(buf, disp_pos, &rel.to_le_bytes());
    }
    Ok(n)
}
