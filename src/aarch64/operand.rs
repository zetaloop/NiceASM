use super::{AddressForm, Error, Instruction, Memory};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegisterClass {
    W,
    X,
    B,
    H,
    S,
    D,
    Q,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Register {
    pub(super) class: RegisterClass,
    pub(super) number: u8,
}

impl Register {
    pub const SP: Self = Self {
        class: RegisterClass::X,
        number: 32,
    };

    pub const fn new(class: RegisterClass, number: u8) -> Option<Self> {
        if number < 32 {
            Some(Self { class, number })
        } else {
            None
        }
    }

    pub const fn class(self) -> RegisterClass {
        self.class
    }

    /// Five-bit register number. SP and XZR both encode as 31.
    pub const fn number(self) -> u8 {
        if self.number == 32 { 31 } else { self.number }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Condition {
    Eq,
    Ne,
    Cs,
    Cc,
    Mi,
    Pl,
    Vs,
    Vc,
    Hi,
    Ls,
    Ge,
    Lt,
    Gt,
    Le,
    Al,
    Nv,
}

impl Condition {
    const ALL: [Self; 16] = [
        Self::Eq,
        Self::Ne,
        Self::Cs,
        Self::Cc,
        Self::Mi,
        Self::Pl,
        Self::Vs,
        Self::Vc,
        Self::Hi,
        Self::Ls,
        Self::Ge,
        Self::Lt,
        Self::Gt,
        Self::Le,
        Self::Al,
        Self::Nv,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operand {
    Register(Register),
    Immediate(u64),
    Condition(Condition),
    Prefetch(u8),
    Memory(Memory),
    /// Resolved address, or target page for ADRP.
    Address(u64),
}

impl From<Register> for Operand {
    fn from(value: Register) -> Self {
        Self::Register(value)
    }
}

impl From<Memory> for Operand {
    fn from(value: Memory) -> Self {
        Self::Memory(value)
    }
}

pub(super) type Wire = &'static [(u8, u8)];

pub(super) fn extract(wire: Wire, word: u32) -> (u32, u32) {
    let (mut value, mut mask) = (0, 0);
    for &(start, width) in wire {
        let part = u32::MAX >> (32 - width);
        value = (value << width) | ((word >> start) & part);
        mask |= part << start;
    }
    (value, mask)
}

pub(super) fn deposit(wire: Wire, mut value: u64) -> Option<(u32, u32)> {
    let (mut bits, mut mask) = (0, 0);
    for &(start, width) in wire.iter().rev() {
        let part = u32::MAX >> (32 - width);
        bits |= (value as u32 & part) << start;
        mask |= part << start;
        value >>= width;
    }
    (value == 0).then_some((bits, mask))
}

#[derive(Clone, Copy)]
pub(super) enum Slot {
    Register(RegisterClass, u8),
    StackRegister(RegisterClass, u8),
    BitRegister(u8, u8),
    Immediate(Wire),
    Scaled(Wire, u8),
    Condition(Wire),
    Prefetch(Wire),
    Address,
    Memory(AddressForm),
}

impl Slot {
    pub(super) fn read(self, inst: &Instruction) -> Operand {
        let bits = inst.fields;
        let register = |class, start: u8| {
            Operand::Register(Register {
                class,
                number: (bits >> start) as u8 & 31,
            })
        };
        match self {
            Self::Register(class, start) => register(class, start),
            Self::StackRegister(class, start) if (bits >> start) & 31 == 31 => {
                Register { class, number: 32 }.into()
            }
            Self::StackRegister(class, start) => register(class, start),
            Self::BitRegister(start, wide) => register(
                if bits & (1 << wide) == 0 {
                    RegisterClass::W
                } else {
                    RegisterClass::X
                },
                start,
            ),
            Self::Immediate(wire) => Operand::Immediate(u64::from(extract(wire, bits).0)),
            Self::Scaled(wire, shift) => {
                Operand::Immediate(u64::from(extract(wire, bits).0) << shift)
            }
            Self::Condition(wire) => {
                Operand::Condition(Condition::ALL[extract(wire, bits).0 as usize])
            }
            Self::Prefetch(wire) => Operand::Prefetch(extract(wire, bits).0 as u8),
            Self::Address => Operand::Address(inst.target),
            Self::Memory(form) => Operand::Memory(form.read(bits)),
        }
    }

    pub(super) fn encode(self, op: Operand) -> Result<(u32, u32), Error> {
        match (self, op) {
            (Self::Register(class, start), Operand::Register(r))
                if r.class == class && r.number < 32 =>
            {
                Ok((u32::from(r.number) << start, 31 << start))
            }
            (Self::StackRegister(class, start), Operand::Register(r))
                if class == r.class && r.number != 31 =>
            {
                Ok((u32::from(r.number()) << start, 31 << start))
            }
            (Self::BitRegister(start, wide), Operand::Register(r)) if r.number < 32 => {
                // X accepts any bit; W constrains the shared high bit of the bit number to zero.
                let width_mask = match r.class {
                    RegisterClass::W => 1 << wide,
                    RegisterClass::X => 0,
                    _ => return Err(Error::Operand),
                };
                Ok((u32::from(r.number) << start, (31 << start) | width_mask))
            }
            (Self::Immediate(w), Operand::Immediate(v)) => deposit(w, v).ok_or(Error::Operand),
            (Self::Scaled(w, shift), Operand::Immediate(v)) if v & ((1 << shift) - 1) == 0 => {
                deposit(w, v >> shift).ok_or(Error::Operand)
            }
            (Self::Condition(w), Operand::Condition(c)) => {
                deposit(w, c as u64).ok_or(Error::Operand)
            }
            (Self::Prefetch(w), Operand::Prefetch(v)) => {
                deposit(w, u64::from(v)).ok_or(Error::Operand)
            }
            (Self::Memory(form), Operand::Memory(mem)) => form.encode(mem),
            _ => Err(Error::Operand),
        }
    }
}
