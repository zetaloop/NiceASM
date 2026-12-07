use super::{
    Arrangement, Error, Operand, RegOperand, Register, RegisterClass,
    operand::{Wire, deposit, extract},
};

/// Consecutive vector registers with a common arrangement and optional element index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegList {
    pub first: RegOperand,
    pub count: u8,
}

impl RegList {
    pub fn registers(self) -> impl ExactSizeIterator<Item = RegOperand> {
        (0..self.count).map(move |i| {
            let mut reg = self.first;
            reg.register.number = reg.register.number.wrapping_add(i) & 31;
            reg
        })
    }
}

impl From<RegList> for Operand {
    fn from(value: RegList) -> Self {
        Self::List(value)
    }
}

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
    pub arrangements: &'static [(Option<Arrangement>, u8)],
    pub lane: Lane,
}

impl VectorForm {
    #[inline(always)]
    pub fn read(self, word: u32) -> RegOperand {
        let reg = Register {
            class: RegisterClass::V,
            number: (word >> self.register) as u8 & 31,
        };
        let arrangement = self.arrangements[extract(self.shape, word).0 as usize].0;
        let index = match self.lane {
            Lane::None => None,
            Lane::Fixed(i) => Some(i),
            Lane::Field(wire) => Some(extract(wire, word).0 as u8),
        };
        RegOperand::vector(reg, arrangement, index)
    }

    pub fn encode(self, r: RegOperand) -> Result<(u32, u32), Error> {
        let arrangement = r.arrangement();
        if r.register.class != RegisterClass::V
            || r.modifier().is_some()
            || (arrangement.is_none() && !self.shape.is_empty())
        {
            return Err(Error::Operand);
        }
        let shape = self
            .arrangements
            .iter()
            .position(|&(v, _)| v == arrangement)
            .ok_or(Error::Operand)?;
        let (shape_bits, mut shape_mask) =
            deposit(self.shape, shape as u64).ok_or(Error::Operand)?;
        let ignored = self.arrangements[shape].1;
        if ignored != 0 {
            shape_mask &= !deposit(self.shape, u64::from(ignored))
                .ok_or(Error::Operand)?
                .0;
        }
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
