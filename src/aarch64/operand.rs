use core::num::NonZeroU8;

use super::register::RegisterView;
use super::vector::VectorForm;
use super::{
    AddressForm, Barrier, Error, FloatImm, Hint, Instruction, Memory, Prefetch, RegOperand,
    Register, RegisterClass, RegisterForm, Selector, SysReg,
};

/// A condition flag, numbered by its position in NZCV.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Flag {
    N = 31,
    Z = 30,
    C = 29,
    V = 28,
}

impl Flag {
    pub const fn mask(self) -> u32 {
        1 << self as u8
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
    pub(super) const NAMES: [&str; 16] = [
        "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al",
        "nv",
    ];

    pub const fn from_name(name: &str) -> Option<Self> {
        let mut i = 0;
        while i < Self::NAMES.len() {
            if Self::NAMES[i].eq_ignore_ascii_case(name) {
                return Some(Self::ALL[i]);
            }
            i += 1;
        }
        None
    }

    /// Mask of the architectural NZCV register bits used by this condition.
    pub const fn flags_read(self) -> u32 {
        use Flag::*;
        match self {
            Self::Eq | Self::Ne => Z.mask(),
            Self::Cs | Self::Cc => C.mask(),
            Self::Mi | Self::Pl => N.mask(),
            Self::Vs | Self::Vc => V.mask(),
            Self::Hi | Self::Ls => C.mask() | Z.mask(),
            Self::Ge | Self::Lt => N.mask() | V.mask(),
            Self::Gt | Self::Le => N.mask() | V.mask() | Z.mask(),
            Self::Al | Self::Nv => 0,
        }
    }

    /// Evaluates this condition with N, Z, C and V in bits 31 through 28.
    pub const fn holds(self, nzcv: u32) -> bool {
        let neg = nzcv & Flag::N.mask() != 0;
        let zero = nzcv & Flag::Z.mask() != 0;
        let carry = nzcv & Flag::C.mask() != 0;
        let overflow = nzcv & Flag::V.mask() != 0;
        let base = match self {
            Self::Eq | Self::Ne => zero,
            Self::Cs | Self::Cc => carry,
            Self::Mi | Self::Pl => neg,
            Self::Vs | Self::Vc => overflow,
            Self::Hi | Self::Ls => carry && !zero,
            Self::Ge | Self::Lt => neg == overflow,
            Self::Gt | Self::Le => neg == overflow && !zero,
            Self::Al | Self::Nv => return true,
        };
        base ^ (self as u8 & 1 != 0)
    }

    /// Evaluates the condition as far as the supplied flag values determine it.
    pub fn evaluate(self, mut read: impl FnMut(Flag) -> Option<bool>) -> Option<bool> {
        let inputs = self.flags_read();
        // In every compound test using Z, a set Z decides the result on its own.
        let zero = if inputs & Flag::Z.mask() != 0 {
            match read(Flag::Z) {
                Some(true) => return Some(self.holds(Flag::Z.mask())),
                z => z,
            }
        } else {
            Some(false)
        };
        let mut flags = 0;
        for flag in [Flag::C, Flag::N, Flag::V] {
            if inputs & flag.mask() != 0 && read(flag)? {
                flags |= flag.mask();
            }
        }
        let result = self.holds(flags);
        (zero.is_some() || result == self.holds(flags | Flag::Z.mask())).then_some(result)
    }

    pub(super) const ALL: [Self; 16] = [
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
pub enum ImmShift {
    Lsl,
    Msl,
}

impl ImmShift {
    pub const fn operand(self, value: u64, amount: u8) -> Operand {
        match NonZeroU8::new(amount) {
            Some(shift) => Operand::ShiftedImmediate(ShiftedImm {
                value,
                shift,
                kind: self,
            }),
            None => Operand::Immediate(value),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShiftedImm {
    pub value: u64,
    pub shift: NonZeroU8,
    pub kind: ImmShift,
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
        Self::Register(value.into())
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
    /// Applies an assembly shift or extension to an immediate or register.
    #[inline]
    pub fn modified(self, name: &str, amount: u8) -> Option<Self> {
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
                let kind = super::ModifierKind::from_name(name)?;
                Some(
                    match r.arrangement() {
                        Some(a) => RegOperand::modified_vector(r.register, a, kind, amount),
                        None => RegOperand::modified(r.register, kind, amount),
                    }
                    .into(),
                )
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

    pub(super) fn bare(self) -> Result<Register, Error> {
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

fn next_register(class: RegisterClass, bits: u32, start: u8) -> Register {
    Register {
        class,
        number: (((bits >> start) as u8 & 31) + 1).min(31),
    }
}

impl Slot {
    #[inline]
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
                let raw = extract(w, bits).0;
                Operand::Immediate(u64::from_le_bytes(core::array::from_fn(|i| {
                    0u8.wrapping_sub((raw >> i) as u8 & 1)
                })))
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

    pub(super) fn encode(self, op: Operand, word: u32) -> Result<(u32, u32), Error> {
        match (self, op) {
            (Self::PredicateSlice(form, start), Operand::PredicateSlice(s)) => {
                if s.index.class != RegisterClass::W || s.index.number & !3 != 12 {
                    return Err(Error::Operand);
                }
                let (bits, mask) = form.encode(RegOperand::vector(
                    s.register,
                    Some(s.element),
                    Some(s.offset),
                ))?;
                Ok((
                    bits | u32::from(s.index.number & 3) << start,
                    mask | 3 << start,
                ))
            }
            (Self::Values(start, values), op) => {
                let index = values.iter().position(|&v| v == op).ok_or(Error::Operand)?;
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
                Ok((u32::from(m.bits()) << start, 255 << start))
            }
            (Self::Pstate, Operand::Pstate(field)) => Ok(field.encoding()),
            (Self::PstateImmediate, Operand::Immediate(v)) => {
                let (_, selector) = super::PstateField::read(word)
                    .ok_or(Error::Operand)?
                    .encoding();
                let mask = !selector & 0xf00;
                if v > u64::from(mask >> 8) {
                    return Err(Error::Operand);
                }
                Ok(((v as u32) << 8, mask))
            }
            (Self::Fixed(expected), value) if expected == value => Ok((0, 0)),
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
            ) if r.register.class == class && r.register.number & !mask == fixed => {
                let mode = r.predication().ok_or(Error::Operand)?;
                let active = mode == super::Predication::Merge;
                if select == 0 && active != merge {
                    return Err(Error::Operand);
                }
                Ok((
                    u32::from(r.register.number & mask) << register
                        | if active { select } else { 0 },
                    u32::from(mask) << register | select,
                ))
            }
            (Self::List(form, count, stride), Operand::List(list))
                if count == list.count && stride == list.stride =>
            {
                form.encode(list.first)
            }
            (Self::Modified(form), Operand::Register(r)) => form.encode(r),
            (Self::Scalar(start, select, classes), value) => {
                let reg = value.bare()?;
                if reg.number >= 32 {
                    return Err(Error::Operand);
                }
                let key = (word >> select) as usize & (classes.len() - 1);
                let (key, class) = if classes[key].0 == Some(reg.class) {
                    (key, &classes[key])
                } else {
                    classes
                        .iter()
                        .enumerate()
                        .find(|(_, r)| r.0 == Some(reg.class))
                        .ok_or(Error::Operand)?
                };
                let mask = u32::from(class.1);
                Ok((
                    u32::from(reg.number) << start | ((key as u32) & mask) << select,
                    31 << start | mask << select,
                ))
            }
            (
                Self::Register(class, start),
                Operand::Register(RegOperand {
                    register: r,
                    view: RegisterView::Plain,
                }),
            ) if r.class == class && r.number < 32 => {
                Ok((u32::from(r.number) << start, 31 << start))
            }
            (
                Self::StackRegister(class, start),
                Operand::Register(RegOperand {
                    register: r,
                    view: RegisterView::Plain,
                }),
            ) if class == r.class && r.number != 31 => {
                Ok((u32::from(r.number()) << start, 31 << start))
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
                Ok((u32::from(r.number) << start, (31 << start) | width_mask))
            }
            (Self::Immediate(w), Operand::Immediate(v)) => deposit(w, v).ok_or(Error::Operand),
            (Self::Biased(w, bias), Operand::Immediate(v)) => v
                .checked_sub(u64::from(bias))
                .and_then(|n| deposit(w, n))
                .ok_or(Error::Operand),
            (Self::Numbers(start, mask, values), Operand::Immediate(v)) => {
                let code = values
                    .iter()
                    .position(|&n| u64::from(n) == v)
                    .ok_or(Error::Operand)?;
                Ok(((code as u32) << start, u32::from(mask) << start))
            }
            (Self::Next(class, start), value) => (value.bare()?
                == next_register(class, word, start))
            .then_some((0, 0))
            .ok_or(Error::Operand),
            (Self::SysOp, Operand::SysOp(op)) => {
                Ok((u32::from(op.encode(word)?) << 5, 0x3fff << 5))
            }
            (Self::System { start, write }, Operand::System(r)) => Ok((
                u32::from(r.encode(write)? & 0x7fff) << start,
                0x7fff << start,
            )),
            (Self::Float(w), Operand::Float(v)) => {
                deposit(w, u64::from(v.encode().ok_or(Error::Operand)?)).ok_or(Error::Operand)
            }
            (Self::ByteMask(w), Operand::Immediate(v)) => {
                let mut raw = 0;
                for (i, b) in v.to_le_bytes().into_iter().enumerate() {
                    match b {
                        255 => raw |= 1 << i,
                        0 => {}
                        _ => return Err(Error::Operand),
                    }
                }
                deposit(w, raw).ok_or(Error::Operand)
            }
            (Self::Fraction(w, bias), Operand::Immediate(v)) => u64::from(bias)
                .checked_sub(v)
                .and_then(|n| deposit(w, n))
                .ok_or(Error::Operand),
            (Self::ElementShift { wire, right }, Operand::Immediate(v)) => {
                let size = u64::from(extract(wire, word).0.isolate_highest_one());
                let raw = if right && (1..=size).contains(&v) {
                    2 * size - v
                } else if !right && v < size {
                    size + v
                } else {
                    return Err(Error::Operand);
                };
                deposit(wire, raw).ok_or(Error::Operand)
            }
            (Self::Signed(w, width), Operand::Immediate(v)) => {
                let extend = 64 - width;
                if (((v << extend) as i64) >> extend) as u64 != v {
                    return Err(Error::Operand);
                }
                deposit(w, v & (u64::MAX >> extend)).ok_or(Error::Operand)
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
                let fits = |v: u64| {
                    if signed {
                        (((v << (64 - width)) as i64) >> (64 - width)) as u64 == v
                    } else {
                        v < 1 << width
                    }
                };
                let (value, shift) = match op {
                    Operand::Immediate(v) if infer && !fits(v) && v & ((1 << step) - 1) == 0 => (
                        if signed {
                            ((v as i64) >> step) as u64
                        } else {
                            v >> step
                        },
                        step,
                    ),
                    Operand::Immediate(v) if kind == ImmShift::Lsl => (v, 0),
                    Operand::ShiftedImmediate(imm) if imm.kind == kind => {
                        (imm.value, imm.shift.get())
                    }
                    _ => return Err(Error::Operand),
                };
                if !fits(value) {
                    return Err(Error::Operand);
                }
                let field = (shift / step)
                    .checked_sub(u8::from(kind == ImmShift::Msl))
                    .ok_or(Error::Operand)?;
                if !shift.is_multiple_of(step) || field >= 1 << count {
                    return Err(Error::Operand);
                }
                let (value, mask) =
                    deposit(wire, value & ((1 << width) - 1)).ok_or(Error::Operand)?;
                Ok((
                    value | u32::from(field) << select,
                    mask | ((1 << count) - 1) << select,
                ))
            }
            (Self::Logical(start, width), Operand::Immediate(value)) => {
                let code =
                    super::immediate::encode_mask(value, u32::from(width)).ok_or(Error::Operand)?;
                Ok((code << start, 0x1fff << start))
            }
            (Self::VectorLogical(start), Operand::Immediate(value)) => {
                let width = super::immediate::vector_width(word >> start);
                let code = super::immediate::encode_mask(value, width).ok_or(Error::Operand)?;
                Ok((code << start, 0x1fff << start))
            }
            (Self::Scaled(w, shift), Operand::Immediate(v)) if v & ((1 << shift) - 1) == 0 => {
                deposit(w, v >> shift).ok_or(Error::Operand)
            }
            (Self::Condition(w), Operand::Condition(c)) => {
                deposit(w, c as u64).ok_or(Error::Operand)
            }
            (Self::Hint(start, values), Operand::Hint(hint)) => {
                let value = values
                    .iter()
                    .position(|&v| v == hint)
                    .ok_or(Error::Operand)?;
                Ok((
                    (value as u32) << start,
                    ((values.len() - 1) as u32) << start,
                ))
            }
            (Self::Selector(kind, w), op) => deposit(w, kind.value(op)?).ok_or(Error::Operand),
            (Self::Memory(form), Operand::Memory(mem)) => form.encode(mem),
            _ => Err(Error::Operand),
        }
    }
}
