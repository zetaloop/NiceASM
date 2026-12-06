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
pub enum ModifierKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
    Uxtb,
    Uxth,
    Uxtw,
    Uxtx,
    Sxtb,
    Sxth,
    Sxtw,
    Sxtx,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegOperand {
    pub register: Register,
    pub(super) modifier: Option<Modifier>,
}

impl From<Register> for RegOperand {
    fn from(register: Register) -> Self {
        Self {
            register,
            modifier: None,
        }
    }
}

impl RegOperand {
    pub const fn modified(register: Register, kind: ModifierKind, amount: u8) -> Self {
        Self {
            register,
            modifier: match (kind, amount) {
                (ModifierKind::Lsl, 0) => None,
                _ => Some(Modifier { kind, amount }),
            },
        }
    }

    pub const fn modifier(self) -> Option<Modifier> {
        self.modifier
    }

    pub(super) fn parts(self) -> (ModifierKind, u8) {
        self.modifier
            .map_or((ModifierKind::Lsl, 0), |m| (m.kind, m.amount))
    }

    fn extension_class(wide: RegisterClass, option: u8) -> RegisterClass {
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

    pub(super) fn extension(self, wide: RegisterClass) -> Result<(u8, u8), Error> {
        let (kind, amount) = self.parts();
        let option = match kind {
            ModifierKind::Lsl if self.register.class == wide => {
                if wide == RegisterClass::X {
                    3
                } else {
                    2
                }
            }
            _ => (kind as u8)
                .checked_sub(ModifierKind::Uxtb as u8)
                .ok_or(Error::Operand)?,
        };
        if self.register.number >= 32 || self.register.class != Self::extension_class(wide, option)
        {
            return Err(Error::Operand);
        }
        Ok((option, amount))
    }
}

#[derive(Clone, Copy)]
pub(super) struct RegisterForm {
    pub class: RegisterClass,
    pub register: u8,
    pub modifier: u8,
    pub amount: u8,
    pub extended: bool,
}

impl RegisterForm {
    pub fn read(self, word: u32) -> RegOperand {
        let number = (word >> self.register) as u8 & 31;
        if self.extended {
            return RegOperand::extended(
                self.class,
                number,
                (word >> self.modifier) as u8 & 7,
                (word >> self.amount) as u8 & 7,
            );
        }
        let kind = ModifierKind::SHIFTS[(word >> self.modifier) as usize & 3];
        RegOperand::modified(
            Register {
                class: self.class,
                number,
            },
            kind,
            (word >> self.amount) as u8 & 63,
        )
    }

    pub fn preferred(self, word: u32, sp: bool) -> RegOperand {
        let reg = self.read(word);
        let kind = match self.class {
            RegisterClass::X => ModifierKind::Uxtx,
            _ => ModifierKind::Uxtw,
        };
        if sp
            && let Some(m) = reg.modifier
            && m.kind == kind
        {
            RegOperand::modified(reg.register, ModifierKind::Lsl, m.amount)
        } else {
            reg
        }
    }

    pub fn encode(self, reg: RegOperand) -> Result<(u32, u32), Error> {
        let (op, amount, op_mask, amount_mask) = if self.extended {
            let (op, amount) = reg.extension(self.class)?;
            (op, amount, 7, 7)
        } else {
            let (kind, amount) = reg.parts();
            if reg.register.class != self.class || reg.register.number >= 32 || kind as u8 >= 4 {
                return Err(Error::Operand);
            }
            (kind as u8, amount, 3, 63)
        };
        if u32::from(amount) > amount_mask {
            return Err(Error::Operand);
        }
        Ok((
            u32::from(reg.register.number) << self.register
                | u32::from(op) << self.modifier
                | u32::from(amount) << self.amount,
            31 << self.register | op_mask << self.modifier | amount_mask << self.amount,
        ))
    }
}
