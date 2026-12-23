use super::{
    Error, Imm, Modifier, ModifierKind, RegOperand, Register, RegisterClass, vector::VectorForm,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Writeback {
    None,
    Pre,
    Post,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Offset {
    Immediate(Imm),
    /// The signed coefficient written before `MUL VL`.
    VectorLength(Imm),
    Register(RegOperand),
}

macro_rules! offsets {
    ($($kind:ty),*) => {
        $(impl From<$kind> for Offset {
            fn from(value: $kind) -> Self { Self::Immediate(Imm::new(value as u64)) }
        })*
    };
}

offsets!(u8, u16, u32, i8, i16, i32, i64, isize);

impl TryFrom<u64> for Offset {
    type Error = core::num::TryFromIntError;

    fn try_from(value: u64) -> Result<Self, Self::Error> {
        i64::try_from(value).map(Self::from)
    }
}

impl TryFrom<usize> for Offset {
    type Error = core::num::TryFromIntError;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        i64::try_from(value).map(Self::from)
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
    pub base: RegOperand,
    pub offset: Offset,
    pub writeback: Writeback,
}

impl Memory {
    /// A scalar or arranged vector base with an offset, without writeback.
    pub fn new(base: impl Into<RegOperand>, offset: impl Into<Offset>) -> Self {
        Self {
            base: base.into(),
            offset: offset.into(),
            writeback: Writeback::None,
        }
    }

    pub fn pre(base: impl Into<RegOperand>, offset: impl Into<Offset>) -> Self {
        Self {
            writeback: Writeback::Pre,
            ..Self::new(base, offset)
        }
    }

    pub fn post(base: impl Into<RegOperand>, offset: impl Into<Offset>) -> Self {
        Self {
            writeback: Writeback::Post,
            ..Self::new(base, offset)
        }
    }
}

impl From<Register> for Memory {
    fn from(base: Register) -> Self {
        Self::new(base, 0)
    }
}

impl From<RegOperand> for Memory {
    fn from(base: RegOperand) -> Self {
        Self::new(base, 0)
    }
}

#[derive(Clone, Copy)]
pub(super) struct AddressForm {
    pub base: BaseForm,
    pub writeback: Writeback,
    pub offset: OffsetForm,
}

#[derive(Clone, Copy)]
pub(super) enum BaseForm {
    Stack(u8),
    Vector(&'static VectorForm),
}

#[derive(Clone, Copy)]
pub(super) struct VectorIndex {
    pub register: &'static VectorForm,
    pub kind: ModifierKind,
    pub signed: u32,
    pub amount: u8,
    pub shift: u8,
    pub mask: u8,
}

impl VectorIndex {
    fn read(self, word: u32) -> RegOperand {
        let r = self.register.read(word);
        let kind = if word & self.signed != 0 {
            ModifierKind::Sxtw
        } else {
            self.kind
        };
        RegOperand::modified_vector(
            r.register,
            r.arrangement().unwrap(),
            kind,
            self.amount + ((word >> self.shift) as u8 & self.mask),
        )
    }

    const fn encode(self, r: RegOperand) -> Result<(u32, u32), Error> {
        if r.index().is_some() || r.predication().is_some() {
            return Err(Error::Operand);
        }
        let m = match r.modifier() {
            Some(m) => m,
            None => Modifier {
                kind: ModifierKind::Lsl,
                amount: 0,
            },
        };
        let signed = if m.kind as u8 == self.kind as u8 {
            0
        } else if matches!(m.kind, ModifierKind::Sxtw) && self.signed != 0 {
            self.signed
        } else {
            return Err(Error::Operand);
        };
        let shift = field!(m.amount.checked_sub(self.amount));
        if shift > self.mask {
            return Err(Error::Operand);
        }
        let (bits, mask) = pass!(self.register.encode(RegOperand::vector(
            r.register,
            r.arrangement(),
            None
        )));
        Ok((
            bits | signed | (shift as u32) << self.shift,
            mask | self.signed | (self.mask as u32) << self.shift,
        ))
    }
}

#[derive(Clone, Copy)]
pub(super) enum OffsetForm {
    Unsigned {
        wire: super::operand::Wire,
        shift: u8,
    },
    Vector(&'static VectorIndex),
    VectorLength {
        wire: super::operand::Wire,
        width: u8,
        scale: u8,
        signed: bool,
    },
    Register {
        field: u8,
        shift: u8,
        optional: bool,
    },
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
    pub fn preferred(self, bits: u32) -> Memory {
        let mut memory = self.read(bits);
        if matches!(self.offset,OffsetForm::Register{field,optional:true,..} if bits>>field &31==31)
        {
            memory.offset = Offset::Immediate(Imm::ZERO);
        }
        memory
    }

    #[inline(always)]
    pub fn read(self, bits: u32) -> Memory {
        let base = match self.base {
            BaseForm::Stack(start) => {
                let n = (bits >> start) as u8 & 31;
                if n == 31 {
                    Register::SP
                } else {
                    Register {
                        class: RegisterClass::X,
                        number: n,
                    }
                }
                .into()
            }
            BaseForm::Vector(form) => form.read(bits),
        };
        let offset = match self.offset {
            OffsetForm::Unsigned { wire, shift } => {
                Offset::from(i64::from(super::operand::extract(wire, bits).0) << shift)
            }
            OffsetForm::Vector(index) => Offset::Register(index.read(bits)),
            OffsetForm::VectorLength {
                wire,
                width,
                scale,
                signed,
            } => {
                let raw = super::operand::extract(wire, bits).0;
                let value = if signed {
                    ((raw << (32 - width)) as i32) >> (32 - width)
                } else {
                    raw as i32
                };
                Offset::VectorLength((i64::from(value) * i64::from(scale)).into())
            }
            OffsetForm::Register { field, shift, .. } => Offset::Register(RegOperand::modified(
                Register {
                    class: RegisterClass::X,
                    number: (bits >> field) as u8 & 31,
                },
                ModifierKind::Lsl,
                shift,
            )),
            OffsetForm::Multiple { start, mask, unit } => {
                Offset::from(i64::from(unit) << ((bits >> start) as u8 & mask))
            }
            OffsetForm::Fixed(offset) => Offset::from(offset),
            OffsetForm::Immediate {
                start,
                width,
                shift,
                sign,
            } => {
                let raw = (bits >> start) & ((1 << width) - 1);
                let negative = sign.map_or(0, |s| i64::from((bits >> s) & 1) << width);
                let value = i64::from(raw) - negative;
                Offset::from(value << shift)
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

    pub const fn encode(self, mem: Memory) -> Result<(u32, u32), Error> {
        if mem.writeback as u8 != self.writeback as u8 {
            return Err(Error::Operand);
        }
        let (base, base_mask) = match self.base {
            BaseForm::Stack(start) => {
                let r = mem.base.register;
                if !matches!(r.class, RegisterClass::X)
                    || matches!(r, Register::XZR)
                    || !matches!(mem.base.view, super::register::RegisterView::Plain)
                {
                    return Err(Error::Operand);
                }
                ((r.number() as u32) << start, 31 << start)
            }
            BaseForm::Vector(form) => pass!(form.encode(mem.base)),
        };
        let (bits, mask) = match (self.offset, mem.offset) {
            (OffsetForm::Unsigned { wire, shift }, Offset::Immediate(bytes))
                if bytes.signed() >= 0 && bytes.value() & ((1 << shift) - 1) == 0 =>
            {
                pass!(super::operand::deposit(wire, bytes.value() >> shift))
            }
            (OffsetForm::Vector(index), Offset::Register(r)) => pass!(index.encode(r)),
            (
                OffsetForm::VectorLength {
                    wire,
                    width,
                    scale,
                    signed,
                },
                Offset::VectorLength(v) | Offset::Immediate(v @ Imm::ZERO),
            ) => {
                let v = v.signed();
                let scale = scale as i64;
                let raw = v / scale;
                let limit = 1i64 << (width - signed as u8);
                let min = if signed { -limit } else { 0 };
                if v % scale != 0 || raw < min || raw >= limit {
                    return Err(Error::Operand);
                }
                pass!(super::operand::deposit(
                    wire,
                    raw as u64 & ((1 << width) - 1)
                ))
            }
            (OffsetForm::Register { field, shift, .. }, Offset::Register(r))
                if matches!(r.register.class, RegisterClass::X)
                    && r.register.number < 32
                    && r.same(RegOperand::modified(r.register, ModifierKind::Lsl, shift)) =>
            {
                ((r.register.number as u32) << field, 31 << field)
            }
            (
                OffsetForm::Register {
                    field,
                    optional: true,
                    ..
                },
                Offset::Immediate(Imm::ZERO),
            ) => (31 << field, 31 << field),
            (OffsetForm::Multiple { start, mask, unit }, Offset::Immediate(n)) => {
                let mut field = 0;
                while (unit as i64) << field != n.signed() {
                    if field == mask {
                        return Err(Error::Operand);
                    }
                    field += 1;
                }
                ((field as u32) << start, (mask as u32) << start)
            }
            (OffsetForm::Fixed(offset), Offset::Immediate(n)) if n.signed() == offset as i64 => {
                (0, 0)
            }
            (
                OffsetForm::Immediate {
                    start,
                    width,
                    shift,
                    sign,
                },
                Offset::Immediate(bytes),
            ) => {
                let bytes = bytes.signed();
                let value = bytes >> shift;
                let limit = 1i64 << width;
                if value << shift != bytes
                    || value >= limit
                    || value < if sign.is_some() { -limit } else { 0 }
                {
                    return Err(Error::Operand);
                }
                let mask = (1u32 << width) - 1;
                let sign_mask = match sign {
                    Some(s) => 1 << s,
                    None => 0,
                };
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
                let (selector, amount) = pass!(reg.extension(RegisterClass::X));
                if amount != 0 && amount != shift {
                    return Err(Error::Operand);
                }
                (
                    (reg.register.number as u32) << index
                        | (selector as u32) << option
                        | ((amount != 0) as u32) << scaled,
                    31 << index | 7 << option | 1 << scaled,
                )
            }
            _ => return Err(Error::Operand),
        };
        if (base ^ bits) & base_mask & mask != 0 {
            return Err(Error::Operand);
        }
        Ok((bits | base, mask | base_mask))
    }
}
