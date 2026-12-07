use super::{Error, ModifierKind, RegOperand, Register, RegisterClass};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Writeback {
    None,
    Pre,
    Post,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Offset {
    Immediate(i64),
    Register(RegOperand),
}

impl From<i64> for Offset {
    fn from(bytes: i64) -> Self {
        Self::Immediate(bytes)
    }
}

impl From<Register> for Offset {
    fn from(index: Register) -> Self {
        Self::Register(index.into())
    }
}

impl From<RegOperand> for Offset {
    fn from(index: RegOperand) -> Self {
        Self::Register(index)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Memory {
    pub base: Register,
    pub offset: Offset,
    pub writeback: Writeback,
}

impl Memory {
    /// A base register plus a byte offset or register index, without writeback.
    pub fn new(base: Register, offset: impl Into<Offset>) -> Self {
        Self {
            base,
            offset: offset.into(),
            writeback: Writeback::None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum AddressForm {
    Fixed {
        base: u8,
        offset: i8,
        writeback: Writeback,
    },
    Immediate {
        base: u8,
        start: u8,
        width: u8,
        shift: u8,
        sign: Option<u8>,
        writeback: Writeback,
    },
    Indexed {
        base: u8,
        index: u8,
        option: u8,
        scaled: u8,
        shift: u8,
    },
}

impl AddressForm {
    fn base(self) -> u8 {
        match self {
            Self::Fixed { base, .. }
            | Self::Immediate { base, .. }
            | Self::Indexed { base, .. } => base,
        }
    }

    #[inline(always)]
    pub fn read(self, bits: u32) -> Memory {
        let n = (bits >> self.base()) as u8 & 31;
        let base = if n == 31 {
            Register::SP
        } else {
            Register {
                class: RegisterClass::X,
                number: n,
            }
        };
        let (offset, writeback) = match self {
            Self::Fixed {
                offset, writeback, ..
            } => (Offset::Immediate(i64::from(offset)), writeback),
            Self::Immediate {
                start,
                width,
                shift,
                sign,
                writeback,
                ..
            } => {
                let raw = (bits >> start) & ((1 << width) - 1);
                let negative = sign.map_or(0, |s| i64::from((bits >> s) & 1) << width);
                let value = i64::from(raw) - negative;
                (Offset::Immediate(value << shift), writeback)
            }
            Self::Indexed {
                index,
                option,
                scaled,
                shift,
                ..
            } => {
                let amount = if bits & (1 << scaled) == 0 { 0 } else { shift };
                let mut reg = RegOperand::extended(
                    RegisterClass::X,
                    (bits >> index) as u8 & 31,
                    (bits >> option) as u8 & 7,
                    amount,
                );
                if reg.modifier().is_some_and(|m| m.kind == ModifierKind::Uxtx) {
                    reg = RegOperand::modified(reg.register, ModifierKind::Lsl, amount);
                }
                (Offset::Register(reg), Writeback::None)
            }
        };
        Memory {
            base,
            offset,
            writeback,
        }
    }

    pub fn encode(self, mem: Memory) -> Result<(u32, u32), Error> {
        if mem.base.class != RegisterClass::X || mem.base == Register::XZR {
            return Err(Error::Operand);
        }
        let base = self.base();
        let (bits, mask) = match (self, mem.offset) {
            (
                Self::Fixed {
                    offset, writeback, ..
                },
                Offset::Immediate(n),
            ) if mem.writeback == writeback && n == i64::from(offset) => (0, 0),
            (
                Self::Immediate {
                    start,
                    width,
                    shift,
                    sign,
                    writeback,
                    ..
                },
                Offset::Immediate(bytes),
            ) if writeback == mem.writeback => {
                let value = bytes >> shift;
                let limit = 1i64 << width;
                if value << shift != bytes
                    || value >= limit
                    || value < if sign.is_some() { -limit } else { 0 }
                {
                    return Err(Error::Operand);
                }
                let mask = (1u32 << width) - 1;
                let sign_mask = sign.map_or(0, |s| 1 << s);
                (
                    ((value as u32 & mask) << start) | if value < 0 { sign_mask } else { 0 },
                    (mask << start) | sign_mask,
                )
            }
            (
                Self::Indexed {
                    index,
                    option,
                    scaled,
                    shift,
                    ..
                },
                Offset::Register(reg),
            ) if mem.writeback == Writeback::None => {
                let (selector, amount) = reg.extension(RegisterClass::X)?;
                if amount != 0 && amount != shift {
                    return Err(Error::Operand);
                }
                (
                    u32::from(reg.register.number) << index
                        | u32::from(selector) << option
                        | u32::from(amount != 0) << scaled,
                    31 << index | 7 << option | 1 << scaled,
                )
            }
            _ => return Err(Error::Operand),
        };
        Ok((
            bits | u32::from(mem.base.number()) << base,
            mask | 31 << base,
        ))
    }
}
