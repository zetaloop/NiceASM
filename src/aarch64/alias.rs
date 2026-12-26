use super::{
    Arrangement, Code, Error, Instruction, Mnemonic, Operand, Register, RegisterClass, Slot, cpu,
    encode, generated,
};

crate::macros::assembly_target!(
    /// An assembly mnemonic, optionally paired with a borrowed CPU target.
    AssemblyRequest,
    Mnemonic,
    mnemonic
);

#[derive(Clone, Copy)]
pub(super) struct Spelling(pub u16);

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
            .map(|&i| generated::READERS[i as usize](self.instruction))
    }

    #[inline]
    pub fn operands(&self) -> impl ExactSizeIterator<Item = Operand> + DoubleEndedIterator + '_ {
        self.spelling
            .operands()
            .iter()
            .map(|&i| generated::READERS[i as usize](self.instruction))
    }
}

impl Instruction {
    #[inline]
    pub fn preferred(&self) -> Preferred<'_> {
        let code = self.code.0 as usize;
        Preferred {
            instruction: self,
            spelling: if generated::ALIAS_CODES[code >> 6] & (1 << (code & 63)) == 0 {
                Spelling(self.code.0)
            } else {
                generated::preferred(self)
            },
        }
    }

    /// Selects a base encoding for the supplied assembly mnemonic and operands.
    pub fn assemble(mnemonic: impl AssemblyRequest, operands: &[Operand]) -> Result<Self, Error> {
        select(mnemonic, operands, Ok)
    }

    #[doc(hidden)]
    pub const fn template(mnemonic: Mnemonic, operands: &mut [Operand]) -> Result<Self, Error> {
        mnemonic.resolve_address(operands);
        Selection::new(mnemonic, operands).next()
    }
}

pub fn assemble(
    mnemonic: impl AssemblyRequest,
    operands: &[Operand],
    ip: u64,
) -> Result<u32, Error> {
    select(mnemonic, operands, |inst| encode(&inst, ip))
}

pub(super) struct Candidate {
    code: Code,
    shape: u8,
    transform: u8,
    first: u32,
}

const LAST_REGISTER: u8 = 1 << 7;

// Plain register classes and vector arrangements occupy opposite ends of the mask.
const fn signature(class: RegisterClass, arrangement: Option<Arrangement>) -> u32 {
    match arrangement {
        None => 2 << class as u8,
        Some(a) => 0x8000_0000 >> a as u8,
    }
}

impl Candidate {
    pub(super) const fn new(code: Code, count: u8, transform: u8, direct: bool) -> Self {
        let first = if direct {
            match code.slots()[0] {
                Slot::Register(c, _) | Slot::StackRegister(c, _) => signature(c, None),
                Slot::Vector(v) => {
                    let mut mask = 0;
                    let mut i = 0;
                    while i < v.elements.len() {
                        mask |= signature(v.class, v.elements[i].arrangement);
                        i += 1;
                    }
                    mask
                }
                Slot::List(..)
                | Slot::ArraySlice(_)
                | Slot::Tile(_)
                | Slot::TileSlice(_)
                | Slot::Zt0(_) => 1,
                _ => u32::MAX,
            }
        } else {
            u32::MAX
        };
        let mut shape = count;
        if transform == 0
            && matches!(
                code.slots().last(),
                Some(
                    Slot::Register(..)
                        | Slot::StackRegister(..)
                        | Slot::BitRegister(..)
                        | Slot::Modified(_)
                        | Slot::Vector(_)
                        | Slot::Scalar(..)
                        | Slot::Next(..)
                        | Slot::Predicate { .. }
                        | Slot::Fixed(Operand::Register(_))
                )
            )
        {
            shape |= LAST_REGISTER;
        }
        Self {
            code,
            shape,
            transform,
            first,
        }
    }
}

struct Selection<'a> {
    mnemonic: Mnemonic,
    base: Mnemonic,
    operands: &'a [Operand],
    remaining: &'static [Candidate],
    first: u32,
    error: Error,
}

impl<'a> Selection<'a> {
    const fn new(mnemonic: Mnemonic, operands: &'a [Operand]) -> Self {
        let (base, remaining) = generated::candidates(mnemonic);
        let first = match operands.first() {
            Some(Operand::Register(r)) => signature(r.register.class(), r.arrangement()),
            _ => 1,
        };
        Self {
            mnemonic,
            base,
            operands,
            remaining,
            first,
            error: Error::OperandCount,
        }
    }

    const fn reject(&mut self, error: Error) {
        match (self.error, error) {
            (Error::UnsupportedTarget, _) | (_, Error::OperandCount) => {}
            (Error::OperandCount, _) => self.error = error,
            (_, Error::Operand) => {}
            _ => self.error = error,
        }
    }

    const fn next(&mut self) -> Result<Instruction, Error> {
        while let Some((candidate, rest)) = self.remaining.split_first() {
            self.remaining = rest;
            if (candidate.shape & !LAST_REGISTER) as usize != self.operands.len() {
                continue;
            }
            if candidate.first & self.first == 0
                || candidate.shape & LAST_REGISTER != 0
                    && !matches!(self.operands.last(), Some(Operand::Register(_)))
            {
                self.reject(Error::Operand);
                continue;
            }
            let result = if candidate.transform == 0 {
                Instruction::new(candidate.code, self.operands)
            } else {
                generated::construct(
                    self.base,
                    candidate.code,
                    candidate.transform,
                    self.operands,
                )
            };
            match result {
                Ok(i) if i.spell(self.base).0 == self.mnemonic.0 => return Ok(i),
                Ok(_) => self.reject(Error::Operand),
                Err(e) => self.reject(e),
            }
        }
        Err(self.error)
    }
}

fn select<T>(
    target: impl AssemblyRequest,
    operands: &[Operand],
    finish: impl Fn(Instruction) -> Result<T, Error>,
) -> Result<T, Error> {
    let mut selection = Selection::new(target.mnemonic(), operands);
    let cpu = target.cpu();
    let mut inputs = cpu::Inputs::default();
    loop {
        let i = selection.next()?;
        match finish(i) {
            Ok(_)
                if cpu.is_some_and(|cpu| {
                    i.requirements().evaluate(cpu, &mut inputs) != Some(true)
                }) =>
            {
                selection.reject(Error::UnsupportedTarget);
            }
            Ok(value) => return Ok(value),
            Err(e) => selection.reject(e),
        }
    }
}

pub(super) const fn number(op: Operand) -> Result<u64, Error> {
    match op {
        Operand::Immediate(v) => Ok(v),
        _ => Err(Error::Operand),
    }
}

pub(super) const fn register_view(
    op: Operand,
    from: super::register::RegisterView,
    to: super::register::RegisterView,
) -> Result<Operand, Error> {
    if let Operand::Register(mut r) = op
        && r.view.same(from)
    {
        r.view = to;
        Ok(Operand::Register(r))
    } else {
        Err(Error::Operand)
    }
}

pub(super) const fn vector_element(op: Operand) -> Result<Operand, Error> {
    let r = pass!(op.bare());
    let element = match r.class {
        RegisterClass::B => super::Arrangement::B,
        RegisterClass::H => super::Arrangement::H,
        RegisterClass::S => super::Arrangement::S,
        RegisterClass::D => super::Arrangement::D,
        RegisterClass::Q => super::Arrangement::Q,
        _ => return Err(Error::Operand),
    };
    Ok(Operand::Register(super::RegOperand::vector(
        Register {
            class: RegisterClass::Z,
            ..r
        },
        Some(element),
        Some(0),
    )))
}

pub(super) const fn invert(op: Operand) -> Result<Operand, Error> {
    use super::Condition;
    match op {
        Operand::Condition(c) if !matches!(c, Condition::Al | Condition::Nv) => {
            Ok(Operand::Condition(Condition::ALL[c as usize ^ 1]))
        }
        _ => Err(Error::Operand),
    }
}

pub(super) const fn range(lsb: Operand, width: Operand, size: u64) -> Result<(u64, u64), Error> {
    let (lsb, width) = (pass!(number(lsb)), pass!(number(width)));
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

pub(super) const fn widen(op: Operand) -> Result<Operand, Error> {
    if let Ok(r) = op.bare()
        && matches!(r.class(), RegisterClass::W)
        && r.number < 32
    {
        Ok(Operand::reg(Register {
            class: RegisterClass::X,
            ..r
        }))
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

pub(super) const fn vector_complement(value: Operand, register: Operand) -> Result<Operand, Error> {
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
        !pass!(number(value)) & (u64::MAX >> (64 - width)),
    ))
}
