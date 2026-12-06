use super::{
    Arrangement, Error, RegOperand, Register, RegisterClass,
    operand::{Wire, deposit, extract},
};

#[derive(Clone, Copy)]
pub(super) enum Lane {
    None,
    Fixed(u8),
    Field(Wire),
}

#[derive(Clone, Copy)]
pub(super) struct VectorForm {
    pub register: u8,
    pub shape: Wire,
    pub arrangements: &'static [Option<Arrangement>],
    pub lane: Lane,
}

impl VectorForm {
    #[inline(always)]
    pub fn read(self, word: u32) -> RegOperand {
        let reg = Register {
            class: RegisterClass::V,
            number: (word >> self.register) as u8 & 31,
        };
        let arrangement =
            self.arrangements[extract(self.shape, word).0 as usize].expect("allocated arrangement");
        let index = match self.lane {
            Lane::None => None,
            Lane::Fixed(i) => Some(i),
            Lane::Field(wire) => Some(extract(wire, word).0 as u8),
        };
        RegOperand::vector(reg, Some(arrangement), index)
    }

    pub fn encode(self, r: RegOperand) -> Result<(u32, u32), Error> {
        let arrangement = r.arrangement().ok_or(Error::Operand)?;
        if r.register.class != RegisterClass::V {
            return Err(Error::Operand);
        }
        let shape = self
            .arrangements
            .iter()
            .position(|&v| v == Some(arrangement))
            .ok_or(Error::Operand)?;
        let (shape_bits, shape_mask) = deposit(self.shape, shape as u64).ok_or(Error::Operand)?;
        let (lane_bits, lane_mask) = match (self.lane, r.index()) {
            (Lane::None, None) => (0, 0),
            (Lane::Fixed(i), Some(n)) if i == n => (0, 0),
            (Lane::Field(w), Some(n)) => deposit(w, u64::from(n)).ok_or(Error::Operand)?,
            _ => return Err(Error::Operand),
        };
        Ok((
            u32::from(r.register.number) << self.register | shape_bits | lane_bits,
            31 << self.register | shape_mask | lane_mask,
        ))
    }
}
