use super::{
    Arrangement, Error, Operand, RegOperand, Register, RegisterClass,
    operand::{Wire, deposit, extract},
};

/// An ordered register group with a common arrangement and optional element index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegList {
    pub first: RegOperand,
    pub count: u8,
    pub stride: u8,
}

impl RegList {
    pub fn new(first: impl Into<RegOperand>, count: u8) -> Self {
        Self {
            first: first.into(),
            count,
            stride: 1,
        }
    }

    pub fn registers(self) -> impl ExactSizeIterator<Item = RegOperand> {
        (0..self.count).map(move |i| {
            let mut reg = self.first;
            reg.register.number = reg
                .register
                .number
                .wrapping_add(i.wrapping_mul(self.stride))
                & (reg.register.class.count() - 1);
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
pub(super) struct Element {
    pub arrangement: Option<Arrangement>,
    pub unbound: u8,
    pub register_mask: u8,
    pub lane: super::generated::Lane,
}

#[derive(Clone, Copy)]
pub(super) struct VectorForm {
    pub class: RegisterClass,
    pub register: u8,
    pub fixed: u8,
    pub shape: Wire,
    pub elements: &'static [Element],
}

impl VectorForm {
    #[inline(always)]
    pub fn read(self, word: u32) -> RegOperand {
        let element = &self.elements[extract(self.shape, word).0 as usize];
        let reg = Register {
            class: self.class,
            number: (word >> self.register) as u8 & element.register_mask | self.fixed,
        };
        RegOperand::vector(reg, element.arrangement, element.lane.read(word))
    }

    pub fn encode(self, r: RegOperand) -> Result<(u32, u32), Error> {
        let arrangement = r.arrangement();
        if r.register.class != self.class
            || r.modifier().is_some()
            || r.predication().is_some()
            || (arrangement.is_none() && !self.shape.is_empty())
        {
            return Err(Error::Operand);
        }
        let (shape, element) = self
            .elements
            .iter()
            .enumerate()
            .find(|(_, e)| e.arrangement == arrangement)
            .ok_or(Error::Operand)?;
        if r.register.number & !element.register_mask != self.fixed {
            return Err(Error::Operand);
        }
        let (shape_bits, mut shape_mask) =
            deposit(self.shape, shape as u64).ok_or(Error::Operand)?;
        let ignored = element.unbound;
        if ignored != 0 {
            shape_mask &= !deposit(self.shape, u64::from(ignored))
                .ok_or(Error::Operand)?
                .0;
        }
        let (lane_bits, lane_mask) = element.lane.encode(r.index()).ok_or(Error::Operand)?;
        Ok((
            u32::from(r.register.number & element.register_mask) << self.register
                | shape_bits
                | lane_bits,
            u32::from(element.register_mask) << self.register | shape_mask | lane_mask,
        ))
    }
}
