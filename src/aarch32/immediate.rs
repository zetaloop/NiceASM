use super::{Error, FloatImm, Instruction, Operand};

/// An integer operand before the encoding selects its element width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Imm([u8; 8]);

impl Imm {
    pub const fn new(value: u64) -> Self {
        Self(value.to_le_bytes())
    }

    pub const fn value(self) -> u64 {
        u64::from_le_bytes(self.0)
    }

    pub(super) fn sized(self, bits: u32) -> Result<u64, Error> {
        crate::arm::sized(self.value(), bits).ok_or(Error::Operand)
    }
}

impl From<u64> for Imm {
    fn from(value: u64) -> Self {
        Self::new(value)
    }
}

impl From<Imm> for Operand {
    fn from(value: Imm) -> Self {
        Self::Immediate(value)
    }
}

impl From<f64> for Operand {
    fn from(value: f64) -> Self {
        Self::Float(FloatImm::new(value))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Expansion {
    Arm,
    Thumb,
    Vector { high: u8, cmode: u8 },
}

pub(super) fn rotate(value: u32, nonzero: bool) -> Result<u32, Error> {
    for r in u32::from(nonzero)..16 {
        let byte = value.rotate_left(2 * r);
        if byte <= 255 {
            return Ok(r << 8 | byte);
        }
    }
    Err(Error::Operand)
}

pub(super) fn expand(bits: u32) -> u32 {
    (bits & 255).rotate_right((bits >> 8 & 15) * 2)
}

impl Expansion {
    pub(super) fn rotates(self, word: u32) -> bool {
        match self {
            Self::Arm => word & 0xf00 != 0,
            Self::Thumb => word & 0x0400_4000 != 0,
            Self::Vector { .. } => false,
        }
    }

    fn mask(self) -> u32 {
        match self {
            Self::Arm => 0xfff,
            Self::Thumb => 0x0400_70ff,
            Self::Vector { high, cmode } => {
                let variable = match cmode {
                    0 => 6,
                    8 => 2,
                    _ => 1,
                };
                (1 << high) | 0x7000f | (variable << 8)
            }
        }
    }
    pub fn read(self, inst: &Instruction, word: u32) -> Operand {
        let value = match self {
            Self::Vector { high, cmode } => {
                let byte = ((word >> high & 1) << 7) | (word >> 12 & 0x70) | (word & 15);
                if cmode == 12 {
                    let shift = 8 << (word >> 8 & 1);
                    ((byte + 1) << shift) - 1
                } else {
                    byte << (8 * (word >> 9 & 3))
                }
            }
            Self::Arm => {
                let value = expand(word);
                if value <= 255 && self.rotates(word) && inst.code.uses_carry(inst) {
                    return Operand::RotatedImmediate(value as u8);
                }
                value
            }
            Self::Thumb => {
                let byte = word & 255;
                let top = (word >> 23 & 8) | (word >> 12 & 7);
                match top {
                    0 => byte,
                    1 => byte * 0x00010001,
                    2 => byte * 0x01000100,
                    3 => byte * 0x01010101,
                    _ => (byte | 128).rotate_right(top * 2 + (byte >> 7)),
                }
            }
        };
        value.into()
    }

    pub fn encode(self, inst: &Instruction, op: Operand) -> Result<u32, Error> {
        if let Self::Vector { high, cmode } = self {
            let Operand::Immediate(imm) = op else {
                return Err(Error::Operand);
            };
            let value = imm.sized(if cmode == 8 { 16 } else { 32 })? as u32;
            let (byte, field) = if cmode == 12 {
                let shift = if value <= 0xffff { 8 } else { 16 };
                if value.trailing_ones() < shift {
                    return Err(Error::Operand);
                }
                (value >> shift, u32::from(shift == 16))
            } else {
                let index = if value == 0 {
                    0
                } else {
                    value.trailing_zeros() / 8
                };
                (value >> (8 * index), index << 1)
            };
            if byte > 255 {
                return Err(Error::Operand);
            }
            return Ok((byte >> 7) << high | (byte & 0x70) << 12 | field << 8 | byte & 15);
        }
        let (value, rotated) = match op {
            Operand::Immediate(v) => (v.sized(32)? as u32, false),
            Operand::RotatedImmediate(v) => (u32::from(v), inst.code.uses_carry(inst)),
            _ => return Err(Error::Operand),
        };
        if self == Self::Arm {
            return rotate(value, rotated);
        }
        if rotated {
            return Err(Error::Operand);
        }
        let byte = value & 255;
        if value <= 255 {
            return Ok(value);
        }
        if value == byte * 0x00010001 {
            return Ok(0x1000 | byte);
        }
        if value == (value >> 24) * 0x01000100 {
            return Ok(0x2000 | value >> 24);
        }
        if value == byte * 0x01010101 {
            return Ok(0x3000 | byte);
        }
        let r = value.leading_zeros() + 8;
        let v = value.rotate_left(r);
        if v > 255 {
            return Err(Error::Operand);
        }
        Ok((r & 16) << 22 | (r & 14) << 11 | (r & 1) << 7 | (v & 127))
    }

    pub fn normalize(self, inst: &mut Instruction) {
        let word = inst.fields;
        match self {
            Self::Thumb if word & 0x040040ff == 0 => inst.fields &= !self.mask(),
            Self::Arm | Self::Vector { .. } if word & 0xf00 != 0 => {
                let op = self.read(inst, word);
                inst.fields = word & !self.mask() | self.encode(inst, op).unwrap();
            }
            _ => {}
        }
    }

    // Changing the destination to or from PC can change whether carry is consumed.
    pub fn inherit(self, inst: &Instruction, raw: u32) -> u32 {
        if self.read(inst, raw) == self.read(inst, inst.fields) {
            self.mask()
        } else {
            0
        }
    }
}
