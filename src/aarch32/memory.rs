use super::{
    Code, Error, Instruction, Operand, Register, Shift, ShiftKind, Slot,
    operand::{self, Field, Wire},
};
use core::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Writeback {
    None,
    Pre,
    Post,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Offset {
    Immediate(i32),
    /// Advance by the number of bytes transferred by the structure instruction.
    Transfer,
    Register {
        index: Register,
        shift: Shift,
        subtract: bool,
    },
}

impl From<Register> for Offset {
    fn from(value: Register) -> Self {
        Self::Register {
            index: value,
            shift: Shift::Immediate(ShiftKind::Lsl, 0),
            subtract: false,
        }
    }
}

impl From<i32> for Offset {
    fn from(value: i32) -> Self {
        Self::Immediate(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Memory {
    pub base: Register,
    pub offset: Offset,
    pub writeback: Writeback,
    /// Explicit alignment in bytes, or zero for the ordinary alignment rules.
    pub alignment: u8,
}

impl From<Register> for Memory {
    fn from(base: Register) -> Self {
        Self::new(base, 0)
    }
}

impl Memory {
    pub fn new(base: Register, offset: impl Into<Offset>) -> Self {
        Self {
            base,
            offset: offset.into(),
            writeback: Writeback::None,
            alignment: 0,
        }
    }

    pub fn pre(base: Register, offset: impl Into<Offset>) -> Self {
        Self {
            writeback: Writeback::Pre,
            ..Self::new(base, offset)
        }
    }

    pub fn post(base: Register, offset: impl Into<Offset>) -> Self {
        Self {
            writeback: Writeback::Post,
            ..Self::new(base, offset)
        }
    }

    pub(super) fn write(&self, f: &mut impl fmt::Write) -> fmt::Result {
        f.write_str("[")?;
        f.write_str(self.base.name())?;
        if self.alignment != 0 {
            write!(f, ":{}", u16::from(self.alignment) * 8)?;
        }
        if self.writeback == Writeback::Post {
            f.write_str("]")?;
        }
        match self.offset {
            Offset::Transfer => return f.write_str("!"),
            Offset::Immediate(0) if self.writeback == Writeback::None => {}
            Offset::Immediate(n) => write!(f, ", #{n}")?,
            Offset::Register {
                index,
                shift,
                subtract,
            } => {
                f.write_str(if subtract { ", -" } else { ", " })?;
                f.write_str(index.name())?;
                if shift != Shift::Immediate(ShiftKind::Lsl, 0) {
                    f.write_str(", ")?;
                    shift.write(f)?;
                }
            }
        }
        f.write_str(match self.writeback {
            Writeback::None => "]",
            Writeback::Pre => "]!",
            Writeback::Post => "",
        })
    }
}

impl fmt::Display for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(f)
    }
}

impl Instruction {
    /// Base register updated by the transfer, including implicit stack updates.
    pub fn writeback(&self) -> Option<Register> {
        match self.code {
            Code::PUSH_T1 | Code::POP_T1 => Some(Register::SP),
            _ => {
                let fields = self.code.fields();
                match (
                    fields.first().map(Field::slot),
                    fields.last().map(Field::slot),
                ) {
                    (Some(Slot::Base(base)), _) => match base.read(self.fields) {
                        Operand::Writeback(r) => Some(r),
                        _ => None,
                    },
                    (_, Some(Slot::Memory(_, Writeback::Pre | Writeback::Post))) => {
                        Some(Register::ALL[(self.fields >> 16 & 15) as usize])
                    }
                    _ => None,
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Direction {
    Add,
    Sub,
    Bit(u8),
}

impl Direction {
    fn add(self, word: u32) -> bool {
        match self {
            Self::Add => true,
            Self::Sub => false,
            Self::Bit(bit) => word >> bit & 1 != 0,
        }
    }

    fn encode(self, delta: i32) -> Result<u32, Error> {
        match self {
            Self::Bit(bit) => Ok(u32::from(delta >= 0) << bit),
            Self::Add if delta >= 0 => Ok(0),
            Self::Sub if delta <= 0 => Ok(0),
            _ => Err(Error::Operand),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum IndexShift {
    Fixed(u8),
    Rrx,
    Arm,
    Thumb,
}

impl IndexShift {
    pub(super) fn read(self, word: u32) -> Shift {
        match self {
            Self::Fixed(n) => Shift::Immediate(ShiftKind::Lsl, n),
            Self::Rrx => Shift::Rrx,
            Self::Thumb => Shift::Immediate(ShiftKind::Lsl, (word >> 4 & 3) as u8),
            Self::Arm => Shift::decode(
                ShiftKind::ALL[(word >> 5 & 3) as usize],
                (word >> 7 & 31) as u8,
            ),
        }
    }

    fn encode(self, shift: Shift) -> Result<u32, Error> {
        let (kind, amount) = shift.immediate()?;
        match self {
            Self::Fixed(n) if kind == ShiftKind::Lsl && amount == n => Ok(0),
            Self::Rrx if shift == Shift::Rrx => Ok(0),
            Self::Thumb if kind == ShiftKind::Lsl && amount < 4 => Ok(u32::from(amount) << 4),
            Self::Arm => Ok((kind as u32) << 5 | u32::from(amount) << 7),
            _ => Err(Error::Operand),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum AddressForm {
    Structure {
        mask: u8,
        alignments: &'static [(u8, u8)],
        transfer: bool,
    },
    Stack,
    Indexed,
    Scaled(u8),
    Immediate(Wire, u8, Direction),
    Register(IndexShift, Direction),
}

impl AddressForm {
    #[inline(always)]
    pub fn read(self, word: u32) -> Memory {
        let base = Register::ALL[(word >> 3 & 7) as usize];
        let rn = Register::ALL[(word >> 16 & 15) as usize];
        match self {
            Self::Structure {
                mask, alignments, ..
            } => {
                let rm = Register::ALL[(word & 15) as usize];
                let mut mem = match rm {
                    Register::PC => Memory::new(rn, 0),
                    Register::SP => Memory::post(rn, Offset::Transfer),
                    r => Memory::post(rn, r),
                };
                mem.alignment = alignments
                    .iter()
                    .find(|&&(bits, _)| word as u8 & mask == bits)
                    .unwrap()
                    .1;
                mem
            }
            Self::Stack => Memory::new(Register::SP, (word as i32 & 255) * 4),
            Self::Indexed => Memory::new(base, Register::ALL[(word >> 6 & 7) as usize]),
            Self::Scaled(shift) => Memory::new(base, (word as i32 >> 6 & 31) << shift),
            Self::Immediate(wire, shift, direction) => {
                let delta = (operand::read(wire, word) << shift) as i32;
                Memory::new(rn, if direction.add(word) { delta } else { -delta })
            }
            Self::Register(kind, direction) => Memory::new(
                rn,
                Offset::Register {
                    index: Register::ALL[(word & 15) as usize],
                    shift: kind.read(word),
                    subtract: !direction.add(word),
                },
            ),
        }
    }

    pub fn encode(self, mem: Memory) -> Result<u32, Error> {
        let base = mem.base as u32;
        match (self, mem.offset) {
            (
                Self::Structure {
                    alignments,
                    transfer,
                    ..
                },
                offset,
            ) => {
                let rm = match (mem.writeback, offset) {
                    (Writeback::None, Offset::Immediate(0)) => Register::PC,
                    (Writeback::Post, Offset::Transfer) if transfer => Register::SP,
                    (
                        Writeback::Post,
                        Offset::Register {
                            index,
                            shift: Shift::Immediate(ShiftKind::Lsl, 0),
                            subtract: false,
                        },
                    ) if !transfer && !matches!(index, Register::SP | Register::PC) => index,
                    _ => return Err(Error::Operand),
                };
                let &(bits, _) = alignments
                    .iter()
                    .find(|&&(_, alignment)| alignment == mem.alignment)
                    .ok_or(Error::Operand)?;
                Ok(base << 16 | u32::from(bits) | rm as u32)
            }
            _ if mem.alignment != 0 => Err(Error::Operand),
            (Self::Immediate(wire, shift, direction), Offset::Immediate(n))
                if n & ((1 << shift) - 1) == 0 =>
            {
                Ok(base << 16
                    | direction.encode(n)?
                    | operand::write(wire, n.unsigned_abs() >> shift)?)
            }
            (
                Self::Register(kind, direction),
                Offset::Register {
                    index,
                    shift,
                    subtract,
                },
            ) => Ok(base << 16
                | direction.encode(if subtract { -1 } else { 1 })?
                | kind.encode(shift)?
                | index as u32),
            (Self::Stack, Offset::Immediate(n))
                if mem.base == Register::SP && n as u32 & !0x3fc == 0 =>
            {
                Ok(n as u32 >> 2)
            }
            (
                Self::Indexed,
                Offset::Register {
                    index: r,
                    shift: Shift::Immediate(ShiftKind::Lsl, 0),
                    subtract: false,
                },
            ) if base < 8 && (r as u32) < 8 => Ok((r as u32) << 6 | base << 3),
            (Self::Scaled(shift), Offset::Immediate(n))
                if base < 8 && n as u32 & !(31 << shift) == 0 =>
            {
                Ok((n as u32 >> shift) << 6 | base << 3)
            }
            _ => Err(Error::Operand),
        }
    }
}
