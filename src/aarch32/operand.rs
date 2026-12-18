use super::{AddressForm, Error, Instruction, ItState, Memory};
use core::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Register {
    R0,
    R1,
    R2,
    R3,
    R4,
    R5,
    R6,
    R7,
    R8,
    R9,
    R10,
    R11,
    R12,
    SP,
    LR,
    PC,
}

impl Register {
    pub const ALL: [Self; 16] = [
        Self::R0,
        Self::R1,
        Self::R2,
        Self::R3,
        Self::R4,
        Self::R5,
        Self::R6,
        Self::R7,
        Self::R8,
        Self::R9,
        Self::R10,
        Self::R11,
        Self::R12,
        Self::SP,
        Self::LR,
        Self::PC,
    ];
}

impl fmt::Display for Register {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SP => f.write_str("sp"),
            Self::LR => f.write_str("lr"),
            Self::PC => f.write_str("pc"),
            _ => write!(f, "r{}", *self as u8),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

impl ShiftKind {
    pub(super) const ALL: [Self; 4] = [Self::Lsl, Self::Lsr, Self::Asr, Self::Ror];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Shift {
    Immediate(ShiftKind, u8),
    Register(ShiftKind, Register),
    Rrx,
}

impl fmt::Display for Shift {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::Immediate(kind, _) | Self::Register(kind, _)) = self else {
            return f.write_str("rrx");
        };
        f.write_str(["lsl ", "lsr ", "asr ", "ror "][*kind as usize])?;
        match self {
            Self::Register(_, r) => write!(f, "{r}"),
            Self::Immediate(_, n) => write!(f, "#{n}"),
            Self::Rrx => unreachable!(),
        }
    }
}

impl From<Shift> for Operand {
    fn from(s: Shift) -> Self {
        Self::Shift(s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operand {
    Register(Register),
    Shift(Shift),
    Memory(Memory),
    BigEndian(bool),
    Interrupts(u8),
    List(u16),
    Immediate(u32),
    /// Expanded value with nonzero rotation, clearing C instead of preserving it.
    RotatedImmediate(u8),
    Address(u32),
    It(ItState),
}

impl From<Memory> for Operand {
    fn from(m: Memory) -> Self {
        Self::Memory(m)
    }
}

impl From<Register> for Operand {
    fn from(r: Register) -> Self {
        Self::Register(r)
    }
}

impl From<u32> for Operand {
    fn from(value: u32) -> Self {
        Self::Immediate(value)
    }
}

pub(super) type Wire = &'static [(u8, u8)];

pub(super) fn read(wire: Wire, word: u32) -> u32 {
    wire.iter()
        .fold(0, |v, &(pos, n)| (v << n) | (word >> pos & ((1 << n) - 1)))
}

pub(super) fn write(wire: Wire, mut value: u32) -> Result<u32, Error> {
    let mut bits = 0;
    for &(pos, n) in wire.iter().rev() {
        bits |= (value & ((1 << n) - 1)) << pos;
        value >>= n;
    }
    if value != 0 {
        Err(Error::Operand)
    } else {
        Ok(bits)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Slot {
    Reg(Wire),
    RegShift(ShiftKind),
    Shift(u8, Wire),
    Variable(u8, u8),
    Sp,
    Modified,
    List(Option<u8>),
    Memory(AddressForm),
    Endian,
    Interrupts,
    Imm(Wire, u8),
    Address,
    It,
}

impl Slot {
    pub(super) fn read(self, inst: &Instruction) -> Operand {
        let w = inst.fields;
        match self {
            Self::Reg(wire) => Register::ALL[read(wire, w) as usize].into(),
            Self::RegShift(kind) => {
                Shift::Register(kind, Register::ALL[(w >> 3 & 7) as usize]).into()
            }
            Self::Variable(kind, rs) => Shift::Register(
                ShiftKind::ALL[(w >> kind & 3) as usize],
                Register::ALL[(w >> rs & 15) as usize],
            )
            .into(),
            Self::Shift(pos, wire) => {
                let kind = ShiftKind::ALL[(w >> pos & 3) as usize];
                let n = read(wire, w) as u8;
                if kind == ShiftKind::Ror && n == 0 {
                    return Shift::Rrx.into();
                }
                Shift::Immediate(
                    kind,
                    if n == 0 && kind != ShiftKind::Lsl {
                        32
                    } else {
                        n
                    },
                )
                .into()
            }
            Self::Sp => Register::SP.into(),
            Self::Modified => inst.code.expansion().unwrap().read(inst, w),
            Self::List(extra) => {
                Operand::List((w as u16 & 255) | extra.map_or(0, |n| ((w as u16 >> 8) & 1) << n))
            }
            Self::Memory(form) => form.read(w).into(),
            Self::Endian => Operand::BigEndian(w & 8 != 0),
            Self::Interrupts => Operand::Interrupts((w & 7) as u8),
            Self::Imm(wire, shift) => Operand::Immediate(read(wire, w) << shift),
            Self::Address => Operand::Address(inst.target),
            Self::It => Operand::It(ItState(w as u8)),
        }
    }

    pub(super) fn put(self, inst: &mut Instruction, op: Operand) -> Result<(), Error> {
        let op = match op {
            Operand::RotatedImmediate(v) if !inst.code.uses_carry(inst) => {
                Operand::Immediate(v.into())
            }
            _ => op,
        };
        inst.fields |= match (self, op) {
            (Self::Reg(wire), Operand::Register(r)) => write(wire, r as u32)?,
            (Self::RegShift(k), Operand::Shift(Shift::Register(kind, r)))
                if k == kind && (r as u32) < 8 =>
            {
                (r as u32) << 3
            }
            (Self::Variable(pos, rs), Operand::Shift(Shift::Register(kind, r))) => {
                (kind as u32) << pos | (r as u32) << rs
            }
            (Self::Shift(pos, wire), Operand::Shift(shift)) => {
                let (kind, n) = match shift {
                    Shift::Rrx => (ShiftKind::Ror, 0),
                    Shift::Immediate(k, n)
                        if match k {
                            ShiftKind::Lsl => n < 32,
                            ShiftKind::Lsr | ShiftKind::Asr => (1..=32).contains(&n),
                            ShiftKind::Ror => (1..32).contains(&n),
                        } =>
                    {
                        (k, n)
                    }
                    _ => return Err(Error::Operand),
                };
                let bits = (kind as u32) << pos | write(wire, u32::from(n & 31))?;
                if inst.fields & (3 << pos) & !bits != 0 {
                    return Err(Error::Operand);
                }
                bits
            }
            (Self::Sp, Operand::Register(Register::SP)) => 0,
            (Self::Modified, op) => inst.code.expansion().unwrap().encode(inst, op)?,
            (Self::List(extra), Operand::List(bits))
                if bits & !(255 | extra.map_or(0, |n| 1 << n)) == 0 =>
            {
                u32::from(bits & 255) | extra.map_or(0, |n| u32::from(bits >> n) << 8)
            }
            (Self::Memory(form), Operand::Memory(m)) => form.encode(m)?,
            (Self::Endian, Operand::BigEndian(big)) => u32::from(big) << 3,
            (Self::Interrupts, Operand::Interrupts(mask)) if mask < 8 => u32::from(mask),
            (Self::Imm(wire, shift), Operand::Immediate(v)) if v & ((1 << shift) - 1) == 0 => {
                write(wire, v >> shift)?
            }
            (Self::Address, Operand::Address(v)) => {
                inst.target = v;
                0
            }
            (Self::It, Operand::It(state)) => u32::from(state.bits()),
            _ => return Err(Error::Operand),
        };
        Ok(())
    }
}
