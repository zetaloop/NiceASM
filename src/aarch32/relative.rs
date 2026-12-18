use super::{
    Error,
    operand::{self, Wire},
};

pub(super) struct Relative {
    pub wire: Wire,
    pub shift: u8,
    pub signed: bool,
    pub invert: u32,
    pub align: bool,
}

impl Relative {
    fn base(&self, pc: u32) -> u32 {
        if self.align { pc & !3 } else { pc }
    }

    // In wide Thumb branches J1:J2 encode I1:I2 complemented when S is clear.
    fn transform(&self, bits: u32) -> u32 {
        if bits & (1 << self.wire[0].0) == 0 {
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
        let delta = if self.signed {
            (((bits << (32 - width)) as i32) >> (32 - width)) as u32
        } else {
            bits
        };
        (
            word & !mask,
            self.base(pc).wrapping_add(delta << self.shift),
        )
    }

    pub fn encode(&self, pc: u32, target: u32) -> Result<u32, Error> {
        let delta = target.wrapping_sub(self.base(pc));
        if delta & ((1 << self.shift) - 1) != 0 {
            return Err(Error::Alignment);
        }
        let width: u8 = self.wire.iter().map(|&(_, n)| n).sum();
        let scale = 1u32 << (width + self.shift);
        let bias = if self.signed { scale / 2 } else { 0 };
        if delta.wrapping_add(bias) >= scale {
            return Err(Error::Displacement);
        }
        Ok(self.transform(operand::write(
            self.wire,
            (delta & (scale - 1)) >> self.shift,
        )?))
    }
}
