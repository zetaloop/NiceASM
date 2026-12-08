use super::{Error, Operand};

/// An exact floating-point operand value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FloatImm(u64);

impl FloatImm {
    pub const fn new(value: f64) -> Self {
        Self(value.to_bits())
    }

    pub const fn value(self) -> f64 {
        f64::from_bits(self.0)
    }

    pub(super) fn expand(raw: u8) -> Self {
        let sign = u64::from(raw >> 7) << 63;
        let exponent = 1020 + u64::from((raw >> 4 & 7) ^ 4);
        Self(sign | (exponent << 52) | (u64::from(raw & 15) << 48))
    }

    pub(super) fn encode(self) -> Option<u8> {
        let raw = ((self.0 >> 56) as u8 & 0x80) | ((self.0 >> 48) as u8 & 0x7f);
        (Self::expand(raw) == self).then_some(raw)
    }
}

impl From<f64> for Operand {
    fn from(value: f64) -> Self {
        Self::Float(FloatImm::new(value))
    }
}

fn low(width: u32) -> u64 {
    u64::MAX >> (64 - width)
}

fn sized(value: u64, width: u32) -> Option<u64> {
    let v = value & low(width);
    (v == value || ((v << (64 - width)) as i64 >> (64 - width)) as u64 == value).then_some(v)
}

fn element(raw: u32) -> Option<u32> {
    let length = ((raw >> 12 & 1) << 6 | !raw & 63).checked_ilog2()?;
    let size = 1 << length;
    (size > 1 && raw & (size - 1) != size - 1).then_some(size)
}

pub(super) fn unused_rotation(word: u32, start: u8) -> Option<u32> {
    let size = element(word >> start)?;
    Some((64 - size) << (start + 6))
}

pub(super) fn vector_width(raw: u32) -> u32 {
    element(raw).expect("allocated logical mask").max(8)
}

pub(super) fn mask(raw: u32, width: u32) -> u64 {
    let mut size = element(raw).unwrap();
    let mut bits = low((raw & (size - 1)) + 1);
    while size < 64 {
        bits |= bits << size;
        size *= 2;
    }
    bits.rotate_right((raw >> 6) & 63) & low(width)
}

pub(super) fn encode_mask(value: u64, width: u32) -> Option<u32> {
    let mut v = sized(value, width)?;
    let mut repeated = width;
    while repeated < 64 {
        v |= v << repeated;
        repeated *= 2;
    }
    // A bitmask has one circular run of ones per repeated element.
    let edges = v & !v.rotate_left(1);
    let repeats = edges.count_ones();
    if !repeats.is_power_of_two() {
        return None;
    }
    let size = 64 / repeats;
    if size > width || v.rotate_left(size) != v {
        return None;
    }
    let rotation = edges.trailing_zeros().wrapping_neg() & (size - 1);
    let ones = v.count_ones() / repeats;
    Some(
        (u32::from(size == 64) << 12)
            | rotation << 6
            | ((size * 2).wrapping_neg() | (ones - 1)) & 63,
    )
}

pub(super) fn wide_value(op: Operand, width: u32, invert: bool) -> u64 {
    let value = match op {
        Operand::Immediate(v) => v,
        Operand::ShiftedImmediate(imm) => imm.value << imm.shift.get(),
        _ => unreachable!(),
    };
    (if invert { !value } else { value }) & low(width)
}

pub(super) fn wide(value: u64, width: u32, invert: bool) -> Result<Operand, Error> {
    let value = sized(value, width).ok_or(Error::Operand)? ^ if invert { low(width) } else { 0 };
    let shift = if value == 0 {
        0
    } else {
        value.trailing_zeros() & !15
    };
    if value >> shift > u64::from(u16::MAX) {
        return Err(Error::Operand);
    }
    Ok(Operand::shifted(value >> shift, shift as u8))
}

pub(super) fn wide_preferred(sf: u32, n: u32, s: u32, r: u32) -> bool {
    let width = 32 << sf;
    let value = mask(n << 12 | r << 6 | s, width);
    wide(value, width, false).is_ok() || wide(value, width, true).is_ok()
}
