/// An exact floating-point operand value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FloatImm([u8; 8]);

impl FloatImm {
    pub const fn new(value: f64) -> Self {
        Self(value.to_le_bytes())
    }

    pub const fn value(self) -> f64 {
        f64::from_le_bytes(self.0)
    }

    pub(super) fn expand(raw: u8) -> Self {
        let sign = u64::from(raw >> 7) << 63;
        let exponent = 1020 + u64::from((raw >> 4 & 7) ^ 4);
        Self((sign | (exponent << 52) | (u64::from(raw & 15) << 48)).to_le_bytes())
    }

    pub(super) fn encode(self) -> Option<u8> {
        let raw = (self.0[7] & 0x80) | (self.0[6] & 0x7f);
        (Self::expand(raw) == self).then_some(raw)
    }
}

pub(super) fn expand_bytes(raw: u8) -> u64 {
    u64::from_le_bytes(core::array::from_fn(|i| 0u8.wrapping_sub(raw >> i & 1)))
}

pub(super) fn byte_mask(value: u64) -> Option<u8> {
    let mut raw = 0;
    for (i, b) in value.to_le_bytes().into_iter().enumerate() {
        match b {
            255 => raw |= 1 << i,
            0 => {}
            _ => return None,
        }
    }
    Some(raw)
}

pub(super) fn sized(value: u64, width: u32) -> Option<u64> {
    let mask = u64::MAX >> (64 - width);
    (value <= mask || value >= !(mask >> 1)).then_some(value & mask)
}
