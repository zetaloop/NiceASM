use super::{Error, Instruction, Mnemonic, Operand, Register, RegisterClass, encode, generated};

pub(super) struct Spelling {
    pub mnemonic: Mnemonic,
    pub len: u8,
    pub read: fn(&Instruction, usize) -> Operand,
}

/// The preferred assembly mnemonic and its operands, in assembly order.
#[derive(Clone, Copy)]
pub struct Preferred<'a> {
    instruction: &'a Instruction,
    spelling: Option<&'static Spelling>,
}

impl Preferred<'_> {
    pub fn mnemonic(&self) -> Mnemonic {
        self.spelling
            .map_or_else(|| self.instruction.mnemonic(), |s| s.mnemonic)
    }

    pub fn operand(&self, index: usize) -> Option<Operand> {
        match self.spelling {
            Some(s) => (index < usize::from(s.len)).then(|| (s.read)(self.instruction, index)),
            None => self.instruction.operand(index),
        }
    }

    pub fn operands(&self) -> impl ExactSizeIterator<Item = Operand> + '_ {
        let len = self
            .spelling
            .map_or_else(|| self.instruction.operands().len(), |s| usize::from(s.len));
        (0..len).map(|index| self.operand(index).unwrap())
    }
}

impl Instruction {
    pub fn preferred(&self) -> Preferred<'_> {
        Preferred {
            instruction: self,
            spelling: generated::preferred(self),
        }
    }

    pub fn assemble(mnemonic: Mnemonic, operands: &[Operand], ip: u64) -> Result<Self, Error> {
        select(mnemonic, operands, ip).map(|(i, _)| i)
    }
}

pub fn assemble(mnemonic: Mnemonic, operands: &[Operand], ip: u64) -> Result<u32, Error> {
    select(mnemonic, operands, ip).map(|(_, word)| word)
}

fn select(mnemonic: Mnemonic, operands: &[Operand], ip: u64) -> Result<(Instruction, u32), Error> {
    let mut error = Error::OperandCount;
    for &code in generated::candidates(mnemonic) {
        match generated::construct(mnemonic, code, operands).and_then(|i| Ok((i, encode(&i, ip)?)))
        {
            Ok(value) => return Ok(value),
            Err(Error::OperandCount) => {}
            Err(Error::Operand) if error != Error::OperandCount => {}
            Err(e) => error = e,
        }
    }
    Err(error)
}

pub(super) fn number(op: Operand) -> Result<u64, Error> {
    match op {
        Operand::Immediate(v) => Ok(v),
        _ => Err(Error::Operand),
    }
}

pub(super) fn immediate(inst: &Instruction, index: usize) -> u64 {
    let Some(Operand::Immediate(v)) = inst.operand(index) else {
        unreachable!()
    };
    v
}

pub(super) fn range(lsb: Operand, width: Operand, size: u64) -> Result<(u64, u64), Error> {
    let (lsb, width) = (number(lsb)?, number(width)?);
    if lsb < size && width > 0 && width <= size - lsb {
        Ok((lsb, width))
    } else {
        Err(Error::Operand)
    }
}

pub(super) fn narrow(op: Operand) -> Operand {
    let Operand::Register(r) = op else {
        unreachable!()
    };
    Register {
        class: RegisterClass::W,
        ..r
    }
    .into()
}

pub(super) fn widen(op: Operand) -> Result<Operand, Error> {
    if let Operand::Register(r) = op
        && r.class() == RegisterClass::W
        && r.number < 32
    {
        Ok(Register {
            class: RegisterClass::X,
            ..r
        }
        .into())
    } else {
        Err(Error::Operand)
    }
}

pub(super) fn extract_preferred(sf: u32, unsigned: u32, end: u32, start: u32) -> bool {
    start <= end
        && end != (sf << 5 | 31)
        && !(start == 0
            && match (sf, unsigned) {
                (0, _) => matches!(end, 7 | 15),
                (1, 0) => matches!(end, 7 | 15 | 31),
                _ => false,
            })
}
