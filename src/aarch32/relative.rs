use super::{
    Error, immediate,
    operand::{self, Wire},
};

#[derive(PartialEq, Eq)]
pub(super) enum OffsetKind {
    Signed,
    Unsigned,
    Add,
    Sub,
    AddRotated,
    SubRotated,
    Literal(u8),
}

pub(super) struct Relative {
    pub wire: Wire,
    pub shift: u8,
    pub kind: OffsetKind,
    pub invert: u32,
    pub align: bool,
}

impl Relative {
    pub fn is_branch(&self) -> bool {
        matches!(self.kind, OffsetKind::Signed | OffsetKind::Unsigned)
    }
    pub(super) fn base(&self, pc: u32) -> u32 {
        if self.align { pc & !3 } else { pc }
    }

    // In wide Thumb branches J1:J2 encode I1:I2 complemented when S is clear.
    fn transform(&self, bits: u32) -> u32 {
        if self.invert != 0 && bits & (1 << self.wire[0].0) == 0 {
            bits ^ self.invert
        } else {
            bits
        }
    }

    pub fn extract(&self, word: u32, pc: u32) -> (u32, u32) {
        let bits = operand::read(self.wire, self.transform(word));
        let mut mask = 0;
        let mut width = 0;
        for &(pos, n) in self.wire {
            mask |= ((1 << n) - 1) << pos;
            width += n;
        }
        let delta = match self.kind {
            OffsetKind::Literal(pos) => {
                mask |= 1 << pos;
                if word >> pos & 1 == 0 {
                    bits.wrapping_neg()
                } else {
                    bits
                }
            }
            OffsetKind::Signed => (((bits << (32 - width)) as i32) >> (32 - width)) as u32,
            OffsetKind::AddRotated => immediate::expand(bits),
            OffsetKind::SubRotated => immediate::expand(bits).wrapping_neg(),
            OffsetKind::Sub => bits.wrapping_neg(),
            _ => bits,
        };
        (
            word & !mask,
            self.base(pc).wrapping_add(delta << self.shift),
        )
    }

    pub fn encode(&self, pc: u32, target: u32) -> Result<u32, Error> {
        let mut delta = target.wrapping_sub(self.base(pc));
        if delta & ((1 << self.shift) - 1) != 0 {
            return Err(Error::Alignment);
        }
        if let OffsetKind::Literal(pos) = self.kind {
            let signed = delta as i32;
            let value = operand::write(self.wire, signed.unsigned_abs() >> self.shift)
                .map_err(|_| Error::Displacement)?;
            return Ok(value | (u32::from(signed >= 0) << pos));
        }
        if matches!(self.kind, OffsetKind::Sub | OffsetKind::SubRotated) {
            delta = delta.wrapping_neg();
        }
        if matches!(self.kind, OffsetKind::AddRotated | OffsetKind::SubRotated) {
            return immediate::rotate(delta, false).map_err(|_| Error::Displacement);
        }
        let width: u8 = self.wire.iter().map(|&(_, n)| n).sum();
        let scale = 1u32 << (width + self.shift);
        let bias = if self.kind == OffsetKind::Signed {
            scale / 2
        } else {
            0
        };
        if delta.wrapping_add(bias) >= scale {
            return Err(Error::Displacement);
        }
        Ok(self.transform(operand::write(
            self.wire,
            (delta & (scale - 1)) >> self.shift,
        )?))
    }
}
