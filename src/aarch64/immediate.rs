use super::{Error, FloatImm, Operand};
use crate::arm::sized;

impl From<f64> for Operand {
    fn from(value: f64) -> Self {
        Self::Float(FloatImm::new(value))
    }
}

fn low(width: u32) -> u64 {
    u64::MAX >> (64 - width)
}

const fn element(raw: u32) -> Option<u32> {
    let Some(length) = ((raw >> 12 & 1) << 6 | !raw & 63).checked_ilog2() else {
        return None;
    };
    let size = 1 << length;
    if size > 1 && raw & (size - 1) != size - 1 {
        Some(size)
    } else {
        None
    }
}

pub(super) fn unused_rotation(word: u32, start: u8) -> Option<u32> {
    let size = element(word >> start)?;
    Some((64 - size) << (start + 6))
}

pub(super) const fn vector_width(raw: u32) -> u32 {
    let n = element(raw).expect("allocated logical mask");
    if n < 8 { 8 } else { n }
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

pub(super) const fn encode_mask(value: u64, width: u32) -> Option<u32> {
    let Some(mut v) = sized(value, width) else {
        return None;
    };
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
        (((size == 64) as u32) << 12)
            | rotation << 6
            | ((size * 2).wrapping_neg() | (ones - 1)) & 63,
    )
}

pub(super) fn wide_value(op: Operand, width: u32, invert: bool) -> u64 {
    let value = match op {
        Operand::Immediate(v) => v,
        Operand::ShiftedImmediate(imm) => imm.value() << imm.shift.get(),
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
