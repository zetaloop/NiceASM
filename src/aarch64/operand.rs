use core::num::NonZeroU8;

use super::register::RegisterView;
use super::vector::VectorForm;
use super::{
    AddressForm, Barrier, Condition, Error, FloatImm, Hint, Imm, Instruction, Memory, Prefetch,
    RegOperand, Register, RegisterClass, RegisterForm, Selector, SysReg,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImmShift {
    Lsl,
    Msl,
}

impl ImmShift {
    pub const fn operand(self, value: u64, amount: u8) -> Operand {
        match NonZeroU8::new(amount) {
            Some(shift) => Operand::ShiftedImmediate(ShiftedImm {
                value: Imm::new(value),
                shift,
                kind: self,
            }),
            None => Operand::Immediate(value),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShiftedImm {
    value: Imm,
    pub shift: NonZeroU8,
    pub kind: ImmShift,
}

impl ShiftedImm {
    /// The immediate before the shift is applied.
    pub const fn value(self) -> u64 {
        self.value.value()
    }
}

impl From<ShiftedImm> for Operand {
    fn from(imm: ShiftedImm) -> Self {
        Self::ShiftedImmediate(imm)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operand {
    Register(RegOperand),
    PredicateSlice(super::PredicateSlice),
    System(SysReg),
    SysOp(super::SysOp),
    Pstate(super::PstateField),
    List(super::RegList),
    Tile(super::Tile),
    TileSlice(super::TileSlice),
    ArraySlice(super::ArraySlice),
    Zt0(super::Zt0),
    TileMask(super::TileMask),
    Immediate(u64),
    Float(FloatImm),
    ShiftedImmediate(ShiftedImm),
    Condition(Condition),
    Hint(Hint),
    Prefetch(Prefetch),
    Pattern(super::PredicatePattern),
    VectorCount(super::VectorCount),
    Barrier(Barrier),
    Memory(Memory),
    /// Resolved address, or target page for ADRP.
    Address(u64),
}

crate::macros::immediates!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

impl From<Condition> for Operand {
    fn from(value: Condition) -> Self {
        Self::Condition(value)
    }
}

impl From<Register> for Operand {
    fn from(value: Register) -> Self {
        Self::reg(value)
    }
}

impl From<RegOperand> for Operand {
    fn from(value: RegOperand) -> Self {
        Self::Register(value)
    }
}

impl From<super::PstateField> for Operand {
    fn from(field: super::PstateField) -> Self {
        Self::Pstate(field)
    }
}

impl Operand {
    pub(super) const fn reg(register: Register) -> Self {
        Self::Register(RegOperand::vector(register, None, None))
    }

    pub(super) const fn same_registers(self, other: Self) -> bool {
        match (self, other) {
            (Self::Register(a), Self::Register(b)) => a.same(b),
            (Self::List(a), Self::List(b)) => {
                a.first.same(b.first) && a.count == b.count && a.stride == b.stride
            }
            _ => false,
        }
    }

    const fn same_constant(self, op: Operand) -> bool {
        match (self, op) {
            (Self::Float(a), Self::Float(b)) => a.value().to_bits() == b.value().to_bits(),
            (Self::Hint(a), Self::Hint(b)) => a as u8 == b as u8,
            (Self::Immediate(a), Self::Immediate(b)) => a == b,
            (Self::Register(a), Self::Register(b)) => a.same(b),
            _ => false,
        }
    }

    /// Applies an assembly shift or extension to an immediate or register.
    #[inline]
    pub const fn modified(self, name: &str, amount: u8) -> Option<Self> {
        match self {
            Self::Immediate(n) if name.eq_ignore_ascii_case("lsl") => {
                Some(Self::shifted(n, amount))
            }
            Self::Immediate(n) if name.eq_ignore_ascii_case("msl") && amount != 0 => {
                Some(ImmShift::Msl.operand(n, amount))
            }
            Self::Register(r)
                if r.modifier().is_none() && r.index().is_none() && r.predication().is_none() =>
            {
                let Some(kind) = super::ModifierKind::from_name(name) else {
                    return None;
                };
                Some(Self::Register(match r.arrangement() {
                    Some(a) => RegOperand::modified_vector(r.register, a, kind, amount),
                    None => RegOperand::modified(r.register, kind, amount),
                }))
            }
            _ => None,
        }
    }

    pub const fn shifted(value: u64, shift: u8) -> Self {
        ImmShift::Lsl.operand(value, shift)
    }

    pub(super) fn group(self) -> super::RegList {
        match self {
            Self::Register(r) => super::RegList::new(r, 1),
            Self::List(g) => g,
            _ => unreachable!(),
        }
    }

    pub(super) const fn bare(self) -> Result<Register, Error> {
        match self {
            Self::Register(RegOperand {
                register,
                view: RegisterView::Plain,
            }) => Ok(register),
            _ => Err(Error::Operand),
        }
    }
}

impl From<Memory> for Operand {
    fn from(value: Memory) -> Self {
        Self::Memory(value)
    }
}

pub(super) type Wire = &'static [(u8, u8)];

pub(super) const fn extract(mut wire: Wire, word: u32) -> (u32, u32) {
    let (mut value, mut mask) = (0, 0);
    while let Some((&(start, width), rest)) = wire.split_first() {
        wire = rest;
        let part = u32::MAX >> (32 - width);
        value = (value << width) | ((word >> start) & part);
        mask |= part << start;
    }
    (value, mask)
}

pub(super) const fn deposit(mut wire: Wire, mut value: u64) -> Result<(u32, u32), Error> {
    let (mut bits, mut mask) = (0, 0);
    while let Some((&(start, width), rest)) = wire.split_last() {
        wire = rest;
        let part = u32::MAX >> (32 - width);
        bits |= (value as u32 & part) << start;
        mask |= part << start;
        value >>= width;
    }
    if value == 0 {
        Ok((bits, mask))
    } else {
        Err(Error::Operand)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Slot {
    TileMask(u8),
    Tile(super::matrix::TileForm),
    TileSlice(&'static super::matrix::SliceForm),
    ArraySlice(&'static super::matrix::ArrayForm),
    Zt0(super::matrix::TableForm),
    Fixed(Operand),
    Values(u8, &'static [Operand]),
    Vector(&'static VectorForm),
    PredicateSlice(&'static VectorForm, u8),
    Predicate {
        class: RegisterClass,
        register: u8,
        mask: u8,
        fixed: u8,
        merge: bool,
        select: u32,
    },
    List(&'static VectorForm, u8, u8),
    Register(RegisterClass, u8),
    Scalar(u8, u8, &'static [(Option<RegisterClass>, u8)]),
    Next(RegisterClass, u8),
    Pstate,
    SysOp,
    PstateImmediate,
    System {
        start: u8,
        write: bool,
    },
    Modified(RegisterForm),
    StackRegister(RegisterClass, u8),
    BitRegister(u8, u8),
    Immediate(Wire),
    Biased(Wire, u8),
    Numbers(u8, u8, &'static [u16]),
    Float(Wire),
    ByteMask(Wire),
    Fraction(Wire, u8),
    ElementShift {
        wire: Wire,
        right: bool,
    },
    Signed(Wire, u8),
    Shifted {
        wire: Wire,
        width: u8,
        select: u8,
        count: u8,
        step: u8,
        kind: ImmShift,
        infer: bool,
        signed: bool,
    },
    Logical(u8, u8),
    VectorLogical(u8),
    Scaled(Wire, u8),
    Condition(Wire),
    Hint(u8, &'static [Hint]),
    Selector(Selector, Wire),
    Address,
    Memory(&'static AddressForm),
}

const fn next_register(class: RegisterClass, bits: u32, start: u8) -> Register {
    Register {
        class,
        number: match (bits >> start) as u8 & 31 {
            31 => 31,
            n => n + 1,
        },
    }
}

impl Slot {
    #[inline(always)]
    pub(super) fn preferred(self, inst: &Instruction) -> Operand {
        match self {
            Self::Memory(form) => Operand::Memory(form.preferred(inst.fields)),
            Self::Zt0(form) => match form.read(inst.fields) {
                super::Zt0::VectorLength(0) => super::Zt0::Whole.into(),
                table => table.into(),
            },
            _ => self.read(inst),
        }
    }

    #[inline(always)]
    pub(super) fn read(self, inst: &Instruction) -> Operand {
        let bits = inst.fields;
        let register = |class, start: u8| {
            Operand::from(Register {
                class,
                number: (bits >> start) as u8 & 31,
            })
        };
        match self {
            Self::TileMask(start) => super::TileMask::from_bits((bits >> start) as u8).into(),
            Self::Tile(form) => form.read(bits).into(),
            Self::TileSlice(form) => form.read(bits).into(),
            Self::ArraySlice(form) => form.read(bits).into(),
            Self::Zt0(form) => form.read(bits).into(),
            Self::Pstate => super::PstateField::read(bits)
                .expect("allocated PSTATE field")
                .into(),
            Self::PstateImmediate => {
                let (_, mask) = super::PstateField::read(bits)
                    .expect("allocated PSTATE field")
                    .encoding();
                Operand::Immediate(u64::from((bits & !mask) >> 8 & 15))
            }
            Self::Fixed(value) => value,
            Self::Values(start, values) => values[(bits >> start) as usize & (values.len() - 1)],
            Self::Vector(form) => form.read(bits).into(),
            Self::PredicateSlice(form, index) => {
                let r = form.read(bits);
                super::PredicateSlice {
                    register: r.register,
                    element: r.arrangement().unwrap(),
                    index: Register {
                        class: RegisterClass::W,
                        number: 12 + ((bits >> index) as u8 & 3),
                    },
                    offset: r.index().unwrap(),
                }
                .into()
            }
            Self::Predicate {
                class,
                register,
                mask,
                fixed,
                merge,
                select,
            } => {
                let p = Register {
                    class,
                    number: (bits >> register) as u8 & mask | fixed,
                };
                RegOperand::predicate(
                    p,
                    if merge || bits & select != 0 {
                        super::Predication::Merge
                    } else {
                        super::Predication::Zero
                    },
                )
                .into()
            }
            Self::List(form, count, stride) => super::RegList {
                first: form.read(bits),
                count,
                stride,
            }
            .into(),
            Self::Register(class, start) => register(class, start),
            Self::Scalar(start, select, classes) => {
                let field = (bits >> select) as usize & (classes.len() - 1);
                register(classes[field].0.expect("allocated scalar width"), start)
            }
            Self::Next(class, start) => next_register(class, bits, start).into(),
            Self::SysOp => super::SysOp::read(bits).into(),
            Self::System { start, write } => {
                SysReg::decode((bits >> start) as u16 | 0x8000, write).into()
            }
            Self::Modified(form) => form.read(bits).into(),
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
            Self::Biased(wire, bias) => {
                Operand::Immediate(u64::from(extract(wire, bits).0) + u64::from(bias))
            }
            Self::Numbers(start, mask, values) => {
                Operand::Immediate(u64::from(values[usize::from((bits >> start) as u8 & mask)]))
            }
            Self::Float(w) => Operand::Float(FloatImm::expand(extract(w, bits).0 as u8)),
            Self::ByteMask(w) => {
                Operand::Immediate(crate::arm::expand_bytes(extract(w, bits).0 as u8))
            }
            Self::Fraction(wire, bias) => {
                Operand::Immediate(u64::from(bias) - u64::from(extract(wire, bits).0))
            }
            Self::ElementShift { wire, right } => {
                let raw = extract(wire, bits).0;
                let size = raw.isolate_highest_one();
                Operand::Immediate(u64::from(if right { 2 * size - raw } else { raw - size }))
            }
            Self::Signed(w, width) => {
                let v = extract(w, bits).0;
                Operand::Immediate((((v << (32 - width)) as i32 >> (32 - width)) as i64) as u64)
            }
            Self::Shifted {
                wire,
                width,
                signed,
                select,
                count,
                step,
                kind,
                ..
            } => kind.operand(
                if signed {
                    let value = extract(wire, bits).0;
                    (((value << (32 - width)) as i32 >> (32 - width)) as i64) as u64
                } else {
                    u64::from(extract(wire, bits).0)
                },
                (((bits >> select) as u8 & ((1 << count) - 1)) + u8::from(kind == ImmShift::Msl))
                    * step,
            ),
            Self::Logical(start, width) => {
                Operand::Immediate(super::immediate::mask(bits >> start, u32::from(width)))
            }
            Self::VectorLogical(start) => Operand::Immediate(super::immediate::mask(
                bits >> start,
                super::immediate::vector_width(bits >> start),
            )),
            Self::Scaled(wire, shift) => {
                Operand::Immediate(u64::from(extract(wire, bits).0) << shift)
            }
            Self::Condition(wire) => {
                Operand::Condition(Condition::ALL[extract(wire, bits).0 as usize])
            }
            Self::Hint(start, values) => {
                values[(bits >> start) as usize & (values.len() - 1)].into()
            }
            Self::Selector(kind, wire) => kind.read(extract(wire, bits).0 as u8),
            Self::Address => Operand::Address(inst.target),
            Self::Memory(form) => Operand::Memory(form.read(bits)),
        }
    }

    pub(super) const fn encode(self, op: Operand, word: u32) -> Result<(u32, u32), Error> {
        match (self, op) {
            (Self::PredicateSlice(form, start), Operand::PredicateSlice(s)) => {
                if !matches!(s.index.class, RegisterClass::W) || s.index.number & !3 != 12 {
                    return Err(Error::Operand);
                }
                let (bits, mask) = pass!(form.encode(RegOperand::vector(
                    s.register,
                    Some(s.element),
                    Some(s.offset),
                )));
                Ok((
                    bits | ((s.index.number & 3) as u32) << start,
                    mask | 3 << start,
                ))
            }
            (Self::Values(start, values), op) => {
                let index = locate!(values, |v| v.same_constant(op));
                Ok((
                    (index as u32) << start,
                    ((values.len() - 1) as u32) << start,
                ))
            }
            (Self::TileSlice(form), Operand::TileSlice(s)) => form.encode(s),
            (Self::ArraySlice(form), Operand::ArraySlice(s)) => form.encode(s),
            (Self::Zt0(form), Operand::Zt0(t)) => form.encode(t),
            (Self::Tile(form), Operand::Tile(tile)) => form.encode(tile),
            (Self::TileMask(start), Operand::TileMask(m)) => {
                Ok(((m.bits() as u32) << start, 255 << start))
            }
            (Self::Pstate, Operand::Pstate(field)) => Ok(field.encoding()),
            (Self::PstateImmediate, Operand::Immediate(v)) => {
                let (_, selector) = field!(super::PstateField::read(word)).encoding();
                let mask = !selector & 0xf00;
                if v > ((mask >> 8) as u64) {
                    return Err(Error::Operand);
                }
                Ok(((v as u32) << 8, mask))
            }
            (Self::Fixed(expected), value) if expected.same_constant(value) => Ok((0, 0)),
            (Self::Vector(form), Operand::Register(r)) => form.encode(r),
            (
                Self::Predicate {
                    class,
                    register,
                    mask,
                    fixed,
                    merge,
                    select,
                },
                Operand::Register(r),
            ) if r.register.class as u8 == class as u8 && r.register.number & !mask == fixed => {
                let mode = field!(r.predication());
                let active = matches!(mode, super::Predication::Merge);
                if select == 0 && active != merge {
                    return Err(Error::Operand);
                }
                Ok((
                    ((r.register.number & mask) as u32) << register
                        | if active { select } else { 0 },
                    (mask as u32) << register | select,
                ))
            }
            (Self::List(form, count, stride), Operand::List(list))
                if count == list.count && stride == list.stride =>
            {
                form.encode(list.first)
            }
            (Self::Modified(form), Operand::Register(r)) => form.encode(r),
            (Self::Scalar(start, select, classes), value) => {
                let reg = pass!(value.bare());
                if reg.number >= 32 {
                    return Err(Error::Operand);
                }
                let key = (word >> select) as usize & (classes.len() - 1);
                let key = if matches!(classes[key].0, Some(c) if c as u8 == reg.class as u8) {
                    key
                } else {
                    locate!(
                        classes,
                        |r| matches!(r.0, Some(c) if c as u8 == reg.class as u8)
                    )
                };
                let mask = classes[key].1 as u32;
                Ok((
                    (reg.number as u32) << start | ((key as u32) & mask) << select,
                    31 << start | mask << select,
                ))
            }
            (
                Self::Register(class, start),
                Operand::Register(RegOperand {
                    register: r,
                    view: RegisterView::Plain,
                }),
            ) if r.class as u8 == class as u8 && r.number < 32 => {
                Ok(((r.number as u32) << start, 31 << start))
            }
            (
                Self::StackRegister(class, start),
                Operand::Register(RegOperand {
                    register: r,
                    view: RegisterView::Plain,
                }),
            ) if class as u8 == r.class as u8 && r.number != 31 => {
                Ok(((r.number() as u32) << start, 31 << start))
            }
            (
                Self::BitRegister(start, wide),
                Operand::Register(RegOperand {
                    register: r,
                    view: RegisterView::Plain,
                }),
            ) if r.number < 32 => {
                // X accepts any bit; W constrains the shared high bit of the bit number to zero.
                let width_mask = match r.class {
                    RegisterClass::W => 1 << wide,
                    RegisterClass::X => 0,
                    _ => return Err(Error::Operand),
                };
                Ok(((r.number as u32) << start, (31 << start) | width_mask))
            }
            (Self::Immediate(w), Operand::Immediate(v)) => deposit(w, v),
            (Self::Biased(w, bias), Operand::Immediate(v)) => {
                deposit(w, field!(v.checked_sub(bias as u64)))
            }
            (Self::Numbers(start, mask, values), Operand::Immediate(value)) => {
                let code = locate!(values, |v| *v as u64 == value);
                Ok(((code as u32) << start, (mask as u32) << start))
            }
            (Self::Next(class, start), value)
                if pass!(value.bare()).same(next_register(class, word, start)) =>
            {
                Ok((0, 0))
            }
            (Self::SysOp, Operand::SysOp(op)) => {
                Ok(((pass!(op.encode(word)) as u32) << 5, 0x3fff << 5))
            }
            (Self::System { start, write }, Operand::System(r)) => Ok((
                ((pass!(r.encode(write)) & 0x7fff) as u32) << start,
                0x7fff << start,
            )),
            (Self::Float(w), Operand::Float(v)) => deposit(w, field!(v.encode()) as u64),
            (Self::ByteMask(w), Operand::Immediate(v)) => {
                let raw = field!(crate::arm::byte_mask(v));
                deposit(w, raw as u64)
            }
            (Self::Fraction(w, bias), Operand::Immediate(v)) => {
                deposit(w, field!((bias as u64).checked_sub(v)))
            }
            (Self::ElementShift { wire, right }, Operand::Immediate(v)) => {
                let size = extract(wire, word).0.isolate_highest_one() as u64;
                let raw = if right && v != 0 && v <= size {
                    2 * size - v
                } else if !right && v < size {
                    size + v
                } else {
                    return Err(Error::Operand);
                };
                deposit(wire, raw)
            }
            (Self::Signed(w, width), Operand::Immediate(v)) => {
                let extend = 64 - width;
                if (((v << extend) as i64) >> extend) as u64 != v {
                    return Err(Error::Operand);
                }
                deposit(w, v & (u64::MAX >> extend))
            }
            (
                Self::Shifted {
                    wire,
                    width,
                    select,
                    count,
                    step,
                    kind,
                    infer,
                    signed,
                },
                op,
            ) => {
                const fn fits(v: u64, signed: bool, width: u8) -> bool {
                    if signed {
                        (((v << (64 - width)) as i64) >> (64 - width)) as u64 == v
                    } else {
                        v < 1 << width
                    }
                }
                let (value, shift) = match op {
                    Operand::Immediate(v)
                        if infer && !fits(v, signed, width) && v & ((1 << step) - 1) == 0 =>
                    {
                        (
                            if signed {
                                ((v as i64) >> step) as u64
                            } else {
                                v >> step
                            },
                            step,
                        )
                    }
                    Operand::Immediate(v) if matches!(kind, ImmShift::Lsl) => (v, 0),
                    Operand::ShiftedImmediate(imm) if imm.kind as u8 == kind as u8 => {
                        (imm.value(), imm.shift.get())
                    }
                    _ => return Err(Error::Operand),
                };
                if !fits(value, signed, width) {
                    return Err(Error::Operand);
                }
                let field = field!((shift / step).checked_sub(matches!(kind, ImmShift::Msl) as u8));
                if !shift.is_multiple_of(step) || field >= 1 << count {
                    return Err(Error::Operand);
                }
                let (value, mask) = pass!(deposit(wire, value & ((1 << width) - 1)));
                Ok((
                    value | (field as u32) << select,
                    mask | ((1 << count) - 1) << select,
                ))
            }
            (Self::Logical(start, width), Operand::Immediate(value)) => {
                let code = field!(super::immediate::encode_mask(value, width as u32));
                Ok((code << start, 0x1fff << start))
            }
            (Self::VectorLogical(start), Operand::Immediate(value)) => {
                let width = super::immediate::vector_width(word >> start);
                let code = field!(super::immediate::encode_mask(value, width));
                Ok((code << start, 0x1fff << start))
            }
            (Self::Scaled(w, shift), Operand::Immediate(v)) if v & ((1 << shift) - 1) == 0 => {
                deposit(w, v >> shift)
            }
            (Self::Condition(w), Operand::Condition(c)) => deposit(w, c as u64),
            (Self::Hint(start, values), Operand::Hint(hint)) => {
                let value = locate!(values, |h| *h as u8 == hint as u8);
                Ok((
                    (value as u32) << start,
                    ((values.len() - 1) as u32) << start,
                ))
            }
            (Self::Selector(kind, w), op) => deposit(w, pass!(kind.value(op))),
            (Self::Memory(form), Operand::Memory(mem)) => form.encode(mem),
            _ => Err(Error::Operand),
        }
    }
}
