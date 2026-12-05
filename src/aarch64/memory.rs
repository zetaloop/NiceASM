use super::{Error, Register, RegisterClass};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Writeback {
    None,
    Pre,
    Post,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Extend {
    Lsl,
    Uxtw,
    Sxtw,
    Sxtx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Offset {
    Immediate(i64),
    Register {
        register: Register,
        extend: Extend,
        shift: u8,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Memory {
    pub base: Register,
    pub offset: Offset,
    pub writeback: Writeback,
}

#[derive(Clone, Copy)]
pub(super) enum AddressForm {
    Base(u8),
    Immediate {
        base: u8,
        start: u8,
        width: u8,
        shift: u8,
        signed: bool,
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
            Self::Base(base) | Self::Immediate { base, .. } | Self::Indexed { base, .. } => base,
        }
    }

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
            Self::Base(_) => (Offset::Immediate(0), Writeback::None),
            Self::Immediate {
                start,
                width,
                shift,
                signed,
                writeback,
                ..
            } => {
                let raw = (bits >> start) & ((1 << width) - 1);
                let value = if signed {
                    i64::from(((raw << (32 - width)) as i32) >> (32 - width))
                } else {
                    i64::from(raw)
                };
                (Offset::Immediate(value << shift), writeback)
            }
            Self::Indexed {
                index,
                option,
                scaled,
                shift,
                ..
            } => {
                let (class, extend) = match (bits >> option) & 5 {
                    0 => (RegisterClass::W, Extend::Uxtw),
                    1 => (RegisterClass::X, Extend::Lsl),
                    4 => (RegisterClass::W, Extend::Sxtw),
                    _ => (RegisterClass::X, Extend::Sxtx),
                };
                let register = Register {
                    class,
                    number: (bits >> index) as u8 & 31,
                };
                (
                    Offset::Register {
                        register,
                        extend,
                        shift: if bits & (1 << scaled) == 0 { 0 } else { shift },
                    },
                    Writeback::None,
                )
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
            (Self::Base(_), Offset::Immediate(0)) if mem.writeback == Writeback::None => (0, 0),
            (
                Self::Immediate {
                    start,
                    width,
                    shift,
                    signed,
                    writeback,
                    ..
                },
                Offset::Immediate(bytes),
            ) if writeback == mem.writeback => {
                let value = bytes >> shift;
                let limit = 1i64 << (width - u8::from(signed));
                if value << shift != bytes
                    || value >= limit
                    || value < if signed { -limit } else { 0 }
                {
                    return Err(Error::Operand);
                }
                let mask = (1u32 << width) - 1;
                (((value as u32 & mask) << start), mask << start)
            }
            (
                Self::Indexed {
                    index,
                    option,
                    scaled,
                    shift,
                    ..
                },
                Offset::Register {
                    register,
                    extend,
                    shift: amount,
                },
            ) if mem.writeback == Writeback::None && register != Register::SP => {
                let selector = match (register.class, extend) {
                    (RegisterClass::W, Extend::Uxtw) => 2,
                    (RegisterClass::X, Extend::Lsl) => 3,
                    (RegisterClass::W, Extend::Sxtw) => 6,
                    (RegisterClass::X, Extend::Sxtx) => 7,
                    _ => return Err(Error::Operand),
                };
                if amount != 0 && amount != shift {
                    return Err(Error::Operand);
                }
                (
                    u32::from(register.number) << index
                        | selector << option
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
