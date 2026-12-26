#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;

pub(crate) mod evex;
pub(crate) mod legacy;
pub(crate) mod relative;

use super::{
    Bitness, Code, Encoding, Instruction, Register,
    address::register_size,
    generated::{ENCODER_BITS, ENCODERS, LITERALS, evex as evex_forms, legacy as forms, vex},
    vex::{Fields, Form},
};

// Displacements and immediates are stored as full words before the encoded length is known.
pub(super) type Buffer = [u8; 32];

pub(crate) struct Literal {
    pub field: u8,
    pub widths: [i8; 3],
}

impl Literal {
    const fn interpret(value: u64, width: i8) -> u64 {
        let shift = 64 - width.unsigned_abs();
        let low = value << shift;
        let signed = ((low as i64) >> shift) as u64;
        let unsigned = low >> shift;
        match width < 0 {
            true if value == unsigned => signed,
            false if value == signed => unsigned,
            _ => value,
        }
    }

    pub(super) fn unbound(&self, value: u64) -> u64 {
        let [a, b, c] = self.widths;
        if a == b && b == c {
            Self::interpret(value, a)
        } else {
            value
        }
    }

    pub(super) const fn value(&self, value: u64, bits: Bitness) -> u64 {
        Self::interpret(value, self.widths[bits as usize])
    }

    const fn encode(&self, value: u64, bits: Bitness) -> Result<u64, EncodeError> {
        let width = self.widths[bits as usize];
        let shift = 64 - self.field;
        let field = value << shift;
        let extended = if width < 0 {
            ((field as i64) >> shift) as u64
        } else {
            field >> shift
        };
        if value == extended || Self::interpret(value, width) == extended {
            Ok(extended)
        } else {
            Err(EncodeError::Operands)
        }
    }
}

impl Code {
    pub(super) const VEX_START: usize = forms::ENCODINGS.len() + forms::BRANCHES.len();
    pub(super) const EVEX_START: usize = Self::VEX_START + vex::FORMS.len();

    #[inline]
    pub(super) const fn encoding_index(self) -> Option<usize> {
        ((ENCODERS[self.0 as usize] as usize) & ((1 << ENCODER_BITS) - 1)).checked_sub(1)
    }

    #[inline]
    pub(super) const fn literals(self) -> &'static [Literal] {
        LITERALS[(ENCODERS[self.0 as usize] >> ENCODER_BITS) as usize]
    }

    pub(super) fn evex_form(self) -> Option<&'static super::evex::Form> {
        evex_forms::FORMS.get(self.encoding_index()?.checked_sub(Self::EVEX_START)?)
    }

    #[cfg(feature = "alloc")]
    pub(super) fn memory_tail(self) -> u8 {
        let id = self.encoding_index().expect("encoded instruction");
        if id < Self::VEX_START {
            forms::ENCODINGS[id].tail(self.opcode().map)
        } else if id < Self::EVEX_START {
            vex::FORMS[id - Self::VEX_START].tail
        } else {
            evex_forms::FORMS[id - Self::EVEX_START].tail.unsigned_abs()
        }
    }
}

impl Instruction {
    #[inline]
    const fn encoding_size(
        &self,
        bits: Bitness,
        memory: bool,
        operand: Option<Bitness>,
        allowed: u8,
    ) -> Result<Bitness, EncodeError> {
        let requested = match (self.address_size(), operand) {
            (Some(a), Some(b)) if a as u8 != b as u8 => return Err(EncodeError::Address),
            (Some(a), _) | (_, Some(a)) => Some(a),
            _ if memory => self.register_size(),
            _ => None,
        };
        let size = match requested {
            Some(s) => s,
            None if allowed & (1 << bits as u8) != 0 => bits,
            None => Bitness::Bits32,
        };
        if allowed & (1 << size as u8) == 0
            || matches!(
                (bits, size),
                (Bitness::Bits64, Bitness::Bits16)
                    | (Bitness::Bits16 | Bitness::Bits32, Bitness::Bits64)
            )
        {
            return Err(EncodeError::Address);
        }
        Ok(size)
    }

    #[inline]
    pub(super) const fn encoded_literal(
        &self,
        bits: Bitness,
        index: usize,
    ) -> Result<u64, EncodeError> {
        self.code().literals()[index].encode(self.values[index], bits)
    }

    pub(super) fn disp8_scale(&self) -> u8 {
        self.code().evex_form().map_or(1, |form| {
            if form.ctrl & 3 == 0 {
                form.scale(u8::from(
                    self.raw_flags() & (1 << super::instruction::BROADCAST) != 0,
                ))
            } else {
                1
            }
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeError {
    InvalidCode,
    Bitness,
    Operands,
    Modifiers,
    Address,
    Displacement,
    TooLong,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidCode => "invalid instruction code",
            Self::Bitness => "instruction unavailable in this mode",
            Self::Operands => "operands do not fit the encoding",
            Self::Modifiers => "modifiers do not fit the encoding",
            Self::Address => "address cannot be encoded",
            Self::Displacement => "displacement is out of range",
            Self::TooLong => "instruction exceeds 15 bytes",
        })
    }
}
impl core::error::Error for EncodeError {}

pub(super) const fn number(reg: Register, bank: Register, count: u8) -> Option<u8> {
    let n = reg.0.wrapping_sub(bank.0);
    if n < count as u16 {
        Some(n as u8)
    } else {
        None
    }
}

#[inline]
const fn put<const N: usize>(out: &mut Buffer, pos: usize, bytes: &[u8; N]) {
    out.split_at_mut(pos)
        .1
        .split_at_mut(N)
        .0
        .copy_from_slice(bytes)
}

struct Address {
    mr: u8,
    sib: Option<u8>,
    b: u8,
    x: u8,
    width: u8,
    disp: u64,
    relative: Register,
}

pub(super) const fn disp8(value: i64, scale: i64) -> Option<i8> {
    let d = value / scale;
    if value % scale == 0 && d as i8 as i64 == d {
        Some(d as i8)
    } else {
        None
    }
}

pub(super) const fn address_delta(value: i64, size: Bitness) -> i64 {
    match size {
        Bitness::Bits16 if value as u16 as i64 == value => value as i16 as i64,
        Bitness::Bits32 if value as u32 as i64 == value => value as i32 as i64,
        _ => value,
    }
}

impl Address {
    const fn new(
        bits: Bitness,
        size: Bitness,
        m: &Instruction,
        vsib: Register,
        force_sib: bool,
        gprs: u8,
        disp_scale: i64,
    ) -> Result<Self, EncodeError> {
        let none = Register::INVALID;
        let long = matches!(bits, Bitness::Bits64);
        let scale = m.scale_bits();
        if m.index.0 == none.0 && (scale != 0 || vsib.0 != none.0) {
            return Err(EncodeError::Address);
        }
        let (rm, sib, b, x, absolute, need_disp, relative) = if matches!(size, Bitness::Bits16) {
            if vsib.0 != none.0 || force_sib || scale != 0 {
                return Err(EncodeError::Address);
            }
            use Register as R;
            let rm = match (m.base, m.index) {
                (R::BX, R::SI) | (R::SI, R::BX) => 0,
                (R::BX, R::DI) | (R::DI, R::BX) => 1,
                (R::BP, R::SI) | (R::SI, R::BP) => 2,
                (R::BP, R::DI) | (R::DI, R::BP) => 3,
                (R::SI, R::INVALID) | (R::INVALID, R::SI) => 4,
                (R::DI, R::INVALID) | (R::INVALID, R::DI) => 5,
                (R::BP, R::INVALID) | (R::INVALID, R::BP) | (R::INVALID, R::INVALID) => 6,
                (R::BX, R::INVALID) | (R::INVALID, R::BX) => 7,
                _ => return Err(EncodeError::Address),
            };
            (
                rm,
                None,
                0,
                0,
                m.base.0 == none.0 && m.index.0 == none.0,
                rm == 6,
                none,
            )
        } else if matches!(m.base, Register::RIP | Register::EIP) {
            if !long
                || !matches!(register_size(m.base), Some(b) if b as u8 == size as u8)
                || m.index.0 != none.0
                || force_sib
            {
                return Err(EncodeError::Address);
            }
            (5, None, 0, 0, true, false, m.base)
        } else {
            let bank = if matches!(size, Bitness::Bits64) {
                Register::RAX
            } else {
                Register::EAX
            };
            let count = if long { gprs } else { 8 };
            let b = if m.base.0 == none.0 {
                5
            } else {
                need!(number(m.base, bank, count), Address)
            };
            let x = if m.index.0 == none.0 {
                4
            } else {
                let i = need!(
                    number(m.index, if vsib.0 == none.0 { bank } else { vsib }, count),
                    Address
                );
                if vsib.0 == none.0 && i == 4 {
                    return Err(EncodeError::Address);
                }
                i
            };
            let sib =
                if m.index.0 != none.0 || b & 7 == 4 || (m.base.0 == none.0 && long) || force_sib {
                    Some(scale << 6 | (x & 7) << 3 | (b & 7))
                } else {
                    None
                };
            (
                if sib.is_some() { 4 } else { b & 7 },
                sib,
                b >> 3,
                x >> 3,
                m.base.0 == none.0,
                b & 7 == 5,
                none,
            )
        };
        let full = if matches!(size, Bitness::Bits16) {
            2
        } else {
            4
        };
        let d = if relative.0 == none.0 {
            address_delta(m.displacement(), size)
        } else {
            m.displacement()
        };
        let scaled = disp8(d, disp_scale);
        let width = match m.displacement_size() {
            0 if absolute => full,
            0 if d == 0 && !need_disp => 0,
            0 if scaled.is_some() => 1,
            0 => full,
            1 if !absolute && scaled.is_some() => 1,
            n if n == full => full,
            _ => return Err(EncodeError::Displacement),
        };
        if relative.0 == none.0 && width == full {
            let fits = match size {
                Bitness::Bits16 => d as i16 as i64 == d,
                Bitness::Bits32 | Bitness::Bits64 => d as i32 as i64 == d,
            };
            if !fits {
                return Err(EncodeError::Displacement);
            }
        }
        let disp = if width == 1 {
            scaled.expect("validated disp8") as u8 as u64
        } else {
            d as u64
        };
        let mod_bits = if absolute || width == 0 {
            0
        } else if width == 1 {
            1
        } else {
            2
        };
        Ok(Self {
            mr: mod_bits << 6 | rm,
            sib,
            b,
            x,
            width,
            disp,
            relative,
        })
    }
}

pub(super) const fn segment_byte(
    segment: Register,
    bits: Bitness,
    hints: u8,
) -> Result<Option<u8>, EncodeError> {
    Ok(match segment {
        Register::INVALID => None,
        Register::FS => Some(0x64),
        Register::GS => Some(0x65),
        Register::CS if !matches!(bits, Bitness::Bits64) || hints & 1 != 0 => Some(0x2e),
        Register::DS if !matches!(bits, Bitness::Bits64) || hints & 2 != 0 => Some(0x3e),
        Register::ES if !matches!(bits, Bitness::Bits64) => Some(0x26),
        Register::SS if !matches!(bits, Bitness::Bits64) => Some(0x36),
        _ => return Err(EncodeError::Modifiers),
    })
}

const fn displacement(base: Register, target: u64, next_ip: u64) -> Result<u64, EncodeError> {
    Ok(match base {
        Register::RIP => {
            let d = target.wrapping_sub(next_ip);
            if d as i32 as u64 != d {
                return Err(EncodeError::Displacement);
            }
            d as u32 as u64
        }
        Register::EIP if target <= u32::MAX as u64 => {
            (target as u32).wrapping_sub(next_ip as u32) as u64
        }
        Register::EIP => return Err(EncodeError::Displacement),
        _ => target,
    })
}

#[inline]
pub(super) const fn branch_form(code: Code) -> Option<&'static relative::Branch> {
    let Some(id) = code.encoding_index() else {
        return None;
    };
    let index = id.wrapping_sub(forms::ENCODINGS.len());
    if index < forms::BRANCHES.len() {
        Some(&forms::BRANCHES[index])
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Encoded {
    bytes: [u8; 15],
    len: u8,
}

impl Encoded {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Self {
        let mut output = [0; 15];
        output[..bytes.len()].copy_from_slice(bytes);
        Self {
            bytes: output,
            len: bytes.len() as u8,
        }
    }

    pub const fn byte_len(&self) -> usize {
        self.len as usize
    }

    pub const fn bytes(&self) -> &[u8] {
        self.bytes.split_at(self.byte_len()).0
    }
}

impl AsRef<[u8]> for Encoded {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

#[inline]
pub fn encode(bits: Bitness, instruction: &Instruction, ip: u64) -> Result<Encoded, EncodeError> {
    let mut buf = Buffer::default();
    let len = encode_raw(bits, instruction, ip, &mut buf)?;
    Ok(Encoded::from_bytes(&buf[..len]))
}

/// Appends the encoding at `ip` and returns its length. An error leaves `output` unchanged.
#[inline]
#[cfg(feature = "alloc")]
pub fn encode_into(
    bits: Bitness,
    instruction: &Instruction,
    ip: u64,
    output: &mut Vec<u8>,
) -> Result<usize, EncodeError> {
    let mut buf = Buffer::default();
    let len = encode_raw(bits, instruction, ip, &mut buf)?;
    output.extend_from_slice(&buf[..len]);
    Ok(len)
}

impl Instruction {
    /// CPU requirements of the canonical encoding that `encode` would return at `ip`.
    pub fn requirements(&self, bits: Bitness, ip: u64) -> Result<super::Requirements, EncodeError> {
        let mut bytes = Buffer::default();
        let n = encode_raw(bits, self, ip, &mut bytes)?;
        Ok(encoding_requirements(bits, self.code(), &bytes[..n]))
    }
}

pub(crate) fn encoding_requirements(
    bits: Bitness,
    code: Code,
    bytes: &[u8],
) -> super::Requirements {
    // The canonical writer emits at most one repeat prefix.
    super::decoder::requirements(bits, bytes, code, Default::default(), |_| true)
}

#[inline]
pub(crate) const fn encode_raw(
    bits: Bitness,
    instruction: &Instruction,
    ip: u64,
    output: &mut Buffer,
) -> Result<usize, EncodeError> {
    let code = instruction.code();
    let id = need!(code.encoding_index(), InvalidCode);
    if !code.supports_bitness(bits) {
        return Err(EncodeError::Bitness);
    }
    if id < forms::ENCODINGS.len() {
        let form = &forms::ENCODINGS[id];
        return legacy::encode(form, bits, instruction, ip, output);
    }
    let id = id - forms::ENCODINGS.len();
    if id < forms::BRANCHES.len() {
        let form = &forms::BRANCHES[id];
        return relative::encode(form, bits, instruction, ip, output);
    }
    let id = id - forms::BRANCHES.len();
    if id >= vex::FORMS.len() {
        return evex::encode(
            &evex_forms::FORMS[id - vex::FORMS.len()],
            bits,
            instruction,
            ip,
            output,
        );
    }
    encode_vex(&vex::FORMS[id], bits, instruction, ip, output)
}

#[inline]
const fn encode_vex(
    form: &Form,
    bits: Bitness,
    instruction: &Instruction,
    ip: u64,
    output: &mut Buffer,
) -> Result<usize, EncodeError> {
    if instruction.has_any_modifiers() {
        return Err(EncodeError::Modifiers);
    }
    let opcode = instruction.code().opcode();
    let Fields {
        r,
        n,
        mut b,
        suffix,
        memory,
    } = pass!(vex::fields(form, bits, instruction));
    if !form.distinct(instruction) {
        return Err(EncodeError::Operands);
    }
    let size = pass!(instruction.encoding_size(bits, memory, None, 0b111));
    let address = if memory {
        Some(pass!(Address::new(
            bits,
            size,
            instruction,
            form.index_bank(),
            form.flags & Form::SIB != 0,
            16,
            1,
        )))
    } else {
        None
    };
    let (mr, x) = if let Some(a) = &address {
        b = a.b << 3;
        (a.mr, a.x)
    } else {
        (0xc0 | b & 7, 0)
    };
    let segment = pass!(segment_byte(instruction.segment(), bits, 0));
    let pp = form.prefix | ((!n & 15) << 3);
    let short = matches!(opcode.encoding, Encoding::Vex)
        && opcode.map == 1
        && pp & 128 == 0
        && b < 8
        && x == 0;
    let len = segment.is_some() as usize
        + (size as u8 != bits as u8) as usize
        + if short { 2 } else { 3 }
        + 1
        + (form.flags & Form::MODRM != 0) as usize
        + match &address {
            Some(a) => a.sib.is_some() as usize + a.width as usize,
            None => 0,
        }
        + form.tail as usize;
    if len > 15 {
        return Err(EncodeError::TooLong);
    }
    let disp = if let Some(a) = &address {
        pass!(displacement(
            a.relative,
            a.disp,
            ip.wrapping_add(len as u64)
        )) as u32
    } else {
        0
    };
    let mut n = 0;
    if let Some(seg) = segment {
        output[n] = seg;
        n += 1;
    }
    if bits as u8 != size as u8 {
        output[n] = 0x67;
        n += 1;
    }
    if short {
        output[n] = 0xc5;
        output[n + 1] = (!r & 8) << 4 | pp;
        n += 2;
    } else {
        output[n] = if matches!(opcode.encoding, Encoding::Xop) {
            0x8f
        } else {
            0xc4
        };
        output[n + 1] = (!r & 8) << 4 | (!x & 1) << 6 | (!b & 8) << 2 | opcode.map;
        output[n + 2] = pp;
        n += 3;
    }
    output[n] = opcode.byte;
    n += 1;
    if form.flags & Form::MODRM != 0 {
        output[n] = mr | ((r & 7) << 3);
        n += 1;
    }
    if let Some(a) = address {
        if let Some(sib) = a.sib {
            output[n] = sib;
            n += 1;
        }
        put(output, n, &disp.to_le_bytes());
        n += a.width as usize;
    }
    put(output, n, &suffix.to_le_bytes());
    Ok(len)
}
