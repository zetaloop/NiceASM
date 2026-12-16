use super::{
    Error, Instruction, Mnemonic, Operand, Register, RegisterClass, Slot, cpu, encode, generated,
};

/// An assembly mnemonic, optionally paired with a borrowed CPU target.
pub trait AssemblyTarget {
    fn mnemonic(&self) -> Mnemonic;
    fn cpu(&self) -> Option<&dyn cpu::Target>;
}

impl AssemblyTarget for Mnemonic {
    fn mnemonic(&self) -> Mnemonic {
        *self
    }
    fn cpu(&self) -> Option<&dyn cpu::Target> {
        None
    }
}

impl<C: cpu::Target> AssemblyTarget for (Mnemonic, &C) {
    fn mnemonic(&self) -> Mnemonic {
        self.0
    }
    fn cpu(&self) -> Option<&dyn cpu::Target> {
        Some(self.1)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Spelling(pub u16);

#[derive(Clone, Copy)]
pub(super) enum Reader {
    Register(RegisterClass, u8),
    StackRegister(RegisterClass, u8),
    Vector(u16),
    Computed(u16),
}

impl Reader {
    #[inline(never)]
    fn get(self, inst: &Instruction) -> Operand {
        match self {
            Self::Register(class, start) => Slot::Register(class, start).read(inst),
            Self::StackRegister(class, start) => Slot::StackRegister(class, start).read(inst),
            Self::Vector(i) => generated::read_vector(i, inst.fields).into(),
            Self::Computed(i) => generated::COMPUTED[i as usize](inst),
        }
    }
}

/// The preferred assembly mnemonic and its operands, in assembly order.
#[derive(Clone, Copy)]
pub struct Preferred<'a> {
    instruction: &'a Instruction,
    spelling: Spelling,
}

impl Preferred<'_> {
    pub fn mnemonic(&self) -> Mnemonic {
        self.instruction
            .spell(generated::MNEMONICS[self.spelling.0 as usize])
    }

    #[inline]
    pub fn operand(&self, index: usize) -> Option<Operand> {
        self.spelling
            .operands()
            .get(index)
            .map(|reader| reader.get(self.instruction))
    }

    #[inline]
    pub fn operands(&self) -> impl ExactSizeIterator<Item = Operand> + DoubleEndedIterator + '_ {
        self.spelling
            .operands()
            .iter()
            .map(|reader| reader.get(self.instruction))
    }
}

impl Instruction {
    #[inline]
    pub fn preferred(&self) -> Preferred<'_> {
        Preferred {
            instruction: self,
            spelling: generated::preferred(self),
        }
    }

    /// Selects a base encoding for the supplied assembly mnemonic and operands.
    pub fn assemble(mnemonic: impl AssemblyTarget, operands: &[Operand]) -> Result<Self, Error> {
        select(mnemonic, operands, Ok)
    }
}

pub fn assemble(
    mnemonic: impl AssemblyTarget,
    operands: &[Operand],
    ip: u64,
) -> Result<u32, Error> {
    select(mnemonic, operands, |inst| encode(&inst, ip))
}

fn select<T>(
    target: impl AssemblyTarget,
    operands: &[Operand],
    finish: impl Fn(Instruction) -> Result<T, Error>,
) -> Result<T, Error> {
    let mut error = Error::OperandCount;
    let mnemonic = target.mnemonic();
    let cpu = target.cpu();
    let mut inputs = cpu::Inputs::default();
    let (base, candidates) = generated::candidates(mnemonic);
    for &code in candidates {
        match generated::construct(base, code, operands).and_then(|i| {
            if i.spell(base) != mnemonic {
                return Err(Error::Operand);
            }
            let value = finish(i)?;
            if let Some(cpu) = cpu
                && i.requirements().evaluate(cpu, &mut inputs) != Some(true)
            {
                return Err(Error::UnsupportedTarget);
            }
            Ok(value)
        }) {
            Ok(value) => return Ok(value),
            Err(_) if error == Error::UnsupportedTarget => {}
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

pub(super) fn register_view(
    op: Operand,
    from: super::register::RegisterView,
    to: super::register::RegisterView,
) -> Result<Operand, Error> {
    if let Operand::Register(mut r) = op
        && r.view == from
    {
        r.view = to;
        Ok(r.into())
    } else {
        Err(Error::Operand)
    }
}

pub(super) fn vector_element(op: Operand) -> Result<Operand, Error> {
    let r = op.bare()?;
    let element = match r.class {
        RegisterClass::B => super::Arrangement::B,
        RegisterClass::H => super::Arrangement::H,
        RegisterClass::S => super::Arrangement::S,
        RegisterClass::D => super::Arrangement::D,
        RegisterClass::Q => super::Arrangement::Q,
        _ => return Err(Error::Operand),
    };
    Ok(super::RegOperand::vector(
        Register {
            class: RegisterClass::Z,
            ..r
        },
        Some(element),
        Some(0),
    )
    .into())
}

pub(super) fn invert(op: Operand) -> Result<Operand, Error> {
    use super::Condition;
    match op {
        Operand::Condition(c) if !matches!(c, Condition::Al | Condition::Nv) => {
            Ok(Operand::Condition(Condition::ALL[c as usize ^ 1]))
        }
        _ => Err(Error::Operand),
    }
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
    let r = op.bare().unwrap();
    Register {
        class: RegisterClass::W,
        ..r
    }
    .into()
}

pub(super) fn widen(op: Operand) -> Result<Operand, Error> {
    if let Ok(r) = op.bare()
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

pub(super) fn sve_mask_preferred(field: u32) -> bool {
    let value = super::immediate::mask(field, 64);
    for width in [8, 16, 32, 64] {
        if value.rotate_left(width) != value {
            continue;
        }
        let signed = ((value << (64 - width)) as i64) >> (64 - width);
        if i8::try_from(signed).is_ok() || signed % 256 == 0 && i8::try_from(signed / 256).is_ok() {
            return false;
        }
    }
    true
}

pub(super) fn vector_complement(value: Operand, register: Operand) -> Result<Operand, Error> {
    let Operand::Register(r) = register else {
        return Err(Error::Operand);
    };
    let width = match r.arrangement() {
        Some(super::Arrangement::B) => 8,
        Some(super::Arrangement::H) => 16,
        Some(super::Arrangement::S) => 32,
        Some(super::Arrangement::D) => 64,
        _ => return Err(Error::Operand),
    };
    Ok(Operand::Immediate(
        !number(value)? & (u64::MAX >> (64 - width)),
    ))
}
