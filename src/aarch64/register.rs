use super::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegisterClass {
    W,
    X,
    B,
    H,
    S,
    D,
    Q,
    V,
    Z,
    P,
    PN,
}

impl RegisterClass {
    pub(super) const fn count(self) -> u8 {
        if matches!(self, Self::P | Self::PN) {
            16
        } else {
            32
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Register {
    pub(super) class: RegisterClass,
    pub(super) number: u8,
}

impl Register {
    pub const WSP: Self = Self {
        class: RegisterClass::W,
        number: 32,
    };
    pub const SP: Self = Self {
        class: RegisterClass::X,
        number: 32,
    };

    pub const fn new(class: RegisterClass, number: u8) -> Option<Self> {
        if number < class.count() {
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

    /// The shared architectural register, or `None` for WZR and XZR.
    /// WSP and SP refer to the currently selected stack pointer.
    pub const fn root(self) -> Option<Self> {
        use RegisterClass::*;
        let class = match self.class {
            W | X if self.number == 31 => return None,
            W | X => X,
            B | H | S | D | Q | V | Z => Z,
            P | PN => P,
        };
        Some(Self { class, ..self })
    }

    pub(super) const fn same(self, other: Self) -> bool {
        self.class as u8 == other.class as u8 && self.number == other.number
    }
}

macro_rules! spellings {
    ($name:ident { $($variant:ident: $text:literal),+ $(,)? }) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum $name { $($variant),+ }

        impl $name {
            pub const fn from_name(name: &str) -> Option<Self> {
                $(if name.eq_ignore_ascii_case($text) { return Some(Self::$variant); })+
                None
            }

            pub(super) const fn spelling(self) -> &'static str {
                match self { $(Self::$variant => $text),+ }
            }
        }
    };
}

spellings!(ModifierKind {
    Lsl: "lsl",
    Lsr: "lsr",
    Asr: "asr",
    Ror: "ror",
    Uxtb: "uxtb",
    Uxth: "uxth",
    Uxtw: "uxtw",
    Uxtx: "uxtx",
    Sxtb: "sxtb",
    Sxth: "sxth",
    Sxtw: "sxtw",
    Sxtx: "sxtx",
});

impl ModifierKind {
    const SHIFTS: [Self; 4] = [Self::Lsl, Self::Lsr, Self::Asr, Self::Ror];
    const EXTENSIONS: [Self; 8] = [
        Self::Uxtb,
        Self::Uxth,
        Self::Uxtw,
        Self::Uxtx,
        Self::Sxtb,
        Self::Sxth,
        Self::Sxtw,
        Self::Sxtx,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Modifier {
    pub kind: ModifierKind,
    pub amount: u8,
}

spellings!(Arrangement {
    B: "b",
    H: "h",
    S: "s",
    D: "d",
    Q: "q",
    B2: "2b",
    B4: "4b",
    B8: "8b",
    B16: "16b",
    H2: "2h",
    H4: "4h",
    H8: "8h",
    S2: "2s",
    S4: "4s",
    D1: "1d",
    D2: "2d",
    Q1: "1q",
});

impl Arrangement {
    pub const fn element_bytes(self) -> u8 {
        match self {
            Self::B | Self::B2 | Self::B4 | Self::B8 | Self::B16 => 1,
            Self::H | Self::H2 | Self::H4 | Self::H8 => 2,
            Self::S | Self::S2 | Self::S4 => 4,
            Self::D | Self::D1 | Self::D2 => 8,
            Self::Q | Self::Q1 => 16,
        }
    }

    pub(super) const fn same(a: Option<Self>, b: Option<Self>) -> bool {
        match (a, b) {
            (Some(a), Some(b)) => a as u8 == b as u8,
            (None, None) => true,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Predication {
    Merge,
    Zero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum RegisterView {
    Plain,
    Modified(Option<Arrangement>, Modifier),
    Arranged(Arrangement),
    Lane(Option<Arrangement>, u8),
    Predicate(Predication),
}

impl RegisterView {
    pub(super) const fn same(self, other: Self) -> bool {
        match (self, other) {
            (Self::Plain, Self::Plain) => true,
            (Self::Predicate(a), Self::Predicate(b)) => a as u8 == b as u8,
            (Self::Arranged(a), Self::Arranged(b)) => a as u8 == b as u8,
            (Self::Lane(a, i), Self::Lane(b, j)) => i == j && Arrangement::same(a, b),
            (Self::Modified(a, x), Self::Modified(b, y)) => {
                x.kind as u8 == y.kind as u8 && x.amount == y.amount && Arrangement::same(a, b)
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegOperand {
    pub register: Register,
    pub(super) view: RegisterView,
}

/// An element selected from a predicate by a register value plus an offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PredicateSlice {
    pub register: Register,
    pub element: Arrangement,
    pub index: Register,
    pub offset: u8,
}

impl PredicateSlice {
    /// Bit selected in the predicate at the current vector length in bytes.
    pub fn bit(self, vl_bytes: u32, index: u32) -> Option<u32> {
        let stride = u32::from(self.element.element_bytes());
        if vl_bytes == 0 || !vl_bytes.is_multiple_of(stride) {
            return None;
        }
        let lane = (u64::from(index) + u64::from(self.offset)) % u64::from(vl_bytes / stride);
        Some(lane as u32 * stride)
    }
}

impl From<PredicateSlice> for super::Operand {
    fn from(slice: PredicateSlice) -> Self {
        Self::PredicateSlice(slice)
    }
}

impl From<Register> for RegOperand {
    fn from(register: Register) -> Self {
        Self {
            register,
            view: RegisterView::Plain,
        }
    }
}

impl RegOperand {
    pub(super) fn extend(self, v: u64) -> u64 {
        use ModifierKind::*;
        let Some(m) = self.modifier() else { return v };
        let value = match m.kind {
            Uxtb => v & 0xff,
            Uxth => v & 0xffff,
            Uxtw => v & 0xffff_ffff,
            Sxtb => v as i8 as u64,
            Sxth => v as i16 as u64,
            Sxtw => v as i32 as u64,
            Uxtx | Sxtx | Lsl => v,
            _ => unreachable!(),
        };
        value << m.amount
    }

    pub const fn predicate(register: Register, predication: Predication) -> Self {
        Self {
            register,
            view: RegisterView::Predicate(predication),
        }
    }

    pub const fn predication(self) -> Option<Predication> {
        match self.view {
            RegisterView::Predicate(p) => Some(p),
            _ => None,
        }
    }

    pub const fn modified(register: Register, kind: ModifierKind, amount: u8) -> Self {
        Self::shifted(register, None, kind, amount)
    }

    pub const fn modified_vector(
        register: Register,
        arrangement: Arrangement,
        kind: ModifierKind,
        amount: u8,
    ) -> Self {
        Self::shifted(register, Some(arrangement), kind, amount)
    }

    const fn shifted(
        register: Register,
        arrangement: Option<Arrangement>,
        kind: ModifierKind,
        amount: u8,
    ) -> Self {
        if matches!(kind, ModifierKind::Lsl) && amount == 0 {
            return Self::vector(register, arrangement, None);
        }
        Self {
            register,
            view: RegisterView::Modified(arrangement, Modifier { kind, amount }),
        }
    }

    pub const fn vector(
        register: Register,
        arrangement: Option<Arrangement>,
        index: Option<u8>,
    ) -> Self {
        let view = match (arrangement, index) {
            (None, None) => RegisterView::Plain,
            (Some(a), None) => RegisterView::Arranged(a),
            (a, Some(i)) => RegisterView::Lane(a, i),
        };
        Self { register, view }
    }

    pub const fn arrangement(self) -> Option<Arrangement> {
        match self.view {
            RegisterView::Arranged(a) => Some(a),
            RegisterView::Lane(a, _) => a,
            RegisterView::Modified(a, _) => a,
            _ => None,
        }
    }

    pub const fn index(self) -> Option<u8> {
        match self.view {
            RegisterView::Lane(_, i) => Some(i),
            _ => None,
        }
    }

    pub const fn modifier(self) -> Option<Modifier> {
        match self.view {
            RegisterView::Modified(_, m) => Some(m),
            _ => None,
        }
    }

    const fn parts(self) -> Result<(ModifierKind, u8), Error> {
        match self.view {
            RegisterView::Plain => Ok((ModifierKind::Lsl, 0)),
            RegisterView::Modified(None, m) => Ok((m.kind, m.amount)),
            _ => Err(Error::Operand),
        }
    }

    const fn extension_class(wide: RegisterClass, option: u8) -> RegisterClass {
        if option & 3 == 3 {
            wide
        } else {
            RegisterClass::W
        }
    }

    pub(super) fn extended(wide: RegisterClass, number: u8, option: u8, amount: u8) -> Self {
        let register = Register {
            class: Self::extension_class(wide, option),
            number,
        };
        Self::modified(
            register,
            ModifierKind::EXTENSIONS[usize::from(option)],
            amount,
        )
    }

    pub(super) const fn extension(self, wide: RegisterClass) -> Result<(u8, u8), Error> {
        let (kind, amount) = pass!(self.parts());
        let option = match kind {
            ModifierKind::Lsl if self.register.class as u8 == wide as u8 => {
                if matches!(wide, RegisterClass::X) {
                    3
                } else {
                    2
                }
            }
            _ => field!((kind as u8).checked_sub(ModifierKind::Uxtb as u8)),
        };
        if self.register.number >= 32
            || self.register.class as u8 != Self::extension_class(wide, option) as u8
        {
            return Err(Error::Operand);
        }
        Ok((option, amount))
    }

    pub(super) const fn same(self, other: Self) -> bool {
        self.register.same(other.register) && self.view.same(other.view)
    }
}

#[derive(Clone, Copy)]
pub(super) struct RegisterForm {
    pub class: RegisterClass,
    pub register: u8,
    pub modifier: (u8, u8),
    pub amount: (u8, u8),
    pub extended: bool,
}

impl RegisterForm {
    #[inline(always)]
    pub fn read(self, word: u32) -> RegOperand {
        let number = (word >> self.register) as u8 & 31;
        let modifier = (word >> self.modifier.0) as u8 & self.modifier.1;
        let amount = (word >> self.amount.0) as u8 & self.amount.1;
        if self.extended {
            return RegOperand::extended(self.class, number, modifier, amount);
        }
        let kind = ModifierKind::SHIFTS[usize::from(modifier)];
        RegOperand::modified(
            Register {
                class: self.class,
                number,
            },
            kind,
            amount,
        )
    }

    pub fn preferred(self, word: u32, sp: bool) -> RegOperand {
        let reg = self.read(word);
        let kind = match self.class {
            RegisterClass::X => ModifierKind::Uxtx,
            _ => ModifierKind::Uxtw,
        };
        if sp
            && let Some(m) = reg.modifier()
            && m.kind == kind
        {
            RegOperand::modified(reg.register, ModifierKind::Lsl, m.amount)
        } else {
            reg
        }
    }

    pub const fn encode(self, reg: RegOperand) -> Result<(u32, u32), Error> {
        let (op, amount) = if self.extended {
            pass!(reg.extension(self.class))
        } else {
            let (kind, amount) = pass!(reg.parts());
            if reg.register.class as u8 != self.class as u8 || reg.register.number >= 32 {
                return Err(Error::Operand);
            }
            (kind as u8, amount)
        };
        if op > self.modifier.1 || amount > self.amount.1 {
            return Err(Error::Operand);
        }
        Ok((
            (reg.register.number as u32) << self.register
                | (op as u32) << self.modifier.0
                | (amount as u32) << self.amount.0,
            31 << self.register
                | (self.modifier.1 as u32) << self.modifier.0
                | (self.amount.1 as u32) << self.amount.0,
        ))
    }
}
