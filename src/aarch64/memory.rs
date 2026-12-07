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
    /// The signed coefficient written before `MUL VL`.
    VectorLength(i64),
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
pub(super) struct AddressForm {
    pub base: u8,
    pub writeback: Writeback,
    pub offset: OffsetForm,
}

#[derive(Clone, Copy)]
pub(super) enum OffsetForm {
    VectorLength {
        wire: super::operand::Wire,
        width: u8,
        scale: u8,
    },
    Register(u8),
    Multiple {
        start: u8,
        mask: u8,
        unit: u8,
    },
    Fixed(i8),
    Immediate {
        start: u8,
        width: u8,
        shift: u8,
        sign: Option<u8>,
    },
    Indexed {
        index: u8,
        option: u8,
        scaled: u8,
        shift: u8,
    },
}

impl AddressForm {
    #[inline(always)]
    pub fn read(self, bits: u32) -> Memory {
        let n = (bits >> self.base) as u8 & 31;
        let base = if n == 31 {
            Register::SP
        } else {
            Register {
                class: RegisterClass::X,
                number: n,
            }
        };
        let offset = match self.offset {
            OffsetForm::VectorLength { wire, width, scale } => {
                let raw = super::operand::extract(wire, bits).0;
                let signed = ((raw << (32 - width)) as i32) >> (32 - width);
                Offset::VectorLength(i64::from(signed) * i64::from(scale))
            }
            OffsetForm::Register(index) => Offset::Register(
                Register {
                    class: RegisterClass::X,
                    number: (bits >> index) as u8 & 31,
                }
                .into(),
            ),
            OffsetForm::Multiple { start, mask, unit } => {
                Offset::Immediate(i64::from(unit) << ((bits >> start) as u8 & mask))
            }
            OffsetForm::Fixed(offset) => Offset::Immediate(i64::from(offset)),
            OffsetForm::Immediate {
                start,
                width,
                shift,
                sign,
            } => {
                let raw = (bits >> start) & ((1 << width) - 1);
                let negative = sign.map_or(0, |s| i64::from((bits >> s) & 1) << width);
                let value = i64::from(raw) - negative;
                Offset::Immediate(value << shift)
            }
            OffsetForm::Indexed {
                index,
                option,
                scaled,
                shift,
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
                Offset::Register(reg)
            }
        };
        Memory {
            base,
            offset,
            writeback: self.writeback,
        }
    }

    pub fn encode(self, mem: Memory) -> Result<(u32, u32), Error> {
        if mem.base.class != RegisterClass::X
            || mem.base == Register::XZR
            || mem.writeback != self.writeback
        {
            return Err(Error::Operand);
        }
        let (bits, mask) = match (self.offset, mem.offset) {
            (
                OffsetForm::VectorLength { wire, width, scale },
                Offset::VectorLength(v) | Offset::Immediate(v @ 0),
            ) => {
                let scale = i64::from(scale);
                let raw = v / scale;
                let limit = 1i64 << (width - 1);
                if v % scale != 0 || !(-limit..limit).contains(&raw) {
                    return Err(Error::Operand);
                }
                super::operand::deposit(wire, raw as u64 & ((1 << width) - 1))
                    .ok_or(Error::Operand)?
            }
            (OffsetForm::Register(index), Offset::Register(r))
                if r.register.class == RegisterClass::X
                    && r.register.number < 32
                    && r == r.register.into() =>
            {
                (u32::from(r.register.number) << index, 31 << index)
            }
            (OffsetForm::Multiple { start, mask, unit }, Offset::Immediate(n)) => {
                let field = (0..=mask)
                    .find(|s| i64::from(unit) << s == n)
                    .ok_or(Error::Operand)?;
                (u32::from(field) << start, u32::from(mask) << start)
            }
            (OffsetForm::Fixed(offset), Offset::Immediate(n)) if n == i64::from(offset) => (0, 0),
            (
                OffsetForm::Immediate {
                    start,
                    width,
                    shift,
                    sign,
                },
                Offset::Immediate(bytes),
            ) => {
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
                OffsetForm::Indexed {
                    index,
                    option,
                    scaled,
                    shift,
                },
                Offset::Register(reg),
            ) => {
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
            bits | u32::from(mem.base.number()) << self.base,
            mask | 31 << self.base,
        ))
    }
}
