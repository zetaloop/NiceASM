use super::{
    Error,
    operand::{Wire, deposit},
};

pub(super) struct Relative {
    pub wire: Wire,
    pub width: u8,
    pub shift: u8,
    pub signed: bool,
    pub subtract: bool,
    pub base_mask: u16,
}

impl Relative {
    pub fn base(&self, ip: u64) -> u64 {
        ip & !u64::from(self.base_mask)
    }

    pub fn offset(&self, raw: u32) -> u64 {
        let mut value = u64::from(raw);
        if self.signed {
            let extend = 64 - self.width;
            value = (((value << extend) as i64) >> extend) as u64;
        }
        value <<= self.shift;
        if self.subtract {
            value.wrapping_neg()
        } else {
            value
        }
    }

    pub fn encode(&self, word: u32, ip: u64, target: u64) -> Result<u32, Error> {
        let delta = target.wrapping_sub(self.base(ip));
        if delta & ((1 << self.shift) - 1) != 0 {
            return Err(Error::Alignment);
        }
        let unsigned = if self.subtract {
            delta.wrapping_neg()
        } else {
            delta
        };
        let raw = (unsigned >> self.shift) as u32 & (u32::MAX >> (32 - self.width));
        if self.offset(raw) != delta {
            return Err(Error::Displacement);
        }
        let (bits, mask) = deposit(self.wire, u64::from(raw)).unwrap();
        Ok((word & !mask) | bits)
    }
}
