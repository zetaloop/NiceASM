use super::{Code, Error, Mnemonic, Operand, generated::system};

/// A named system register or an explicit `S<op0>_<op1>_C<n>_C<m>_<op2>` selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SysReg(pub(super) u16);

impl SysReg {
    // Both trace architectures use S2_1_C0..7_Cm_op2.
    pub(super) const fn trace_selector(raw: u16) -> bool {
        raw & 0xfc00 == 0x8800
    }

    pub const fn new(op0: u8, op1: u8, crn: u8, crm: u8, op2: u8) -> Option<Self> {
        if op0 < 2 || op0 > 3 || op1 > 7 || crn > 15 || crm > 15 || op2 > 7 {
            return None;
        }
        Some(Self(
            ((op0 as u16) << 14)
                | ((op1 as u16) << 11)
                | ((crn as u16) << 7)
                | ((crm as u16) << 3)
                | op2 as u16,
        ))
    }

    pub fn name(self) -> Option<&'static str> {
        (self.0 & 0x8000 == 0).then(|| system::name(self.0))
    }

    pub(super) const fn selector(self) -> u16 {
        if self.0 & 0x8000 == 0 {
            system::REGISTERS[self.0 as usize]
        } else {
            self.0
        }
    }

    pub const fn fields(self) -> (u8, u8, u8, u8, u8) {
        let raw = self.selector();
        (
            (raw >> 14) as u8,
            (raw >> 11) as u8 & 7,
            (raw >> 7) as u8 & 15,
            (raw >> 3) as u8 & 15,
            raw as u8 & 7,
        )
    }

    pub(super) const fn lookup(raw: u16, access: u8) -> Self {
        let page = system::PAGES[((raw & 0x7fff) >> 6) as usize] as usize;
        let read = system::READABLE[page];
        let write = system::WRITABLE[page];
        let allowed = match access {
            1 => read,
            2 => write,
            _ => read & write,
        };
        let bit = 1u64 << (raw & 63);
        if allowed & bit == 0 {
            return system::alternate(raw, access);
        }
        Self(system::STARTS[page] + ((read | write) & (bit - 1)).count_ones() as u16)
    }

    pub(super) fn decode(raw: u16, write: bool) -> Self {
        Self::lookup(raw, 1 << u8::from(write))
    }

    pub(super) const fn encode(self, write: bool) -> Result<u16, Error> {
        if self.0 & 0x8000 != 0 {
            return Ok(self.0);
        }
        let index = self.0 as usize;
        if system::ACCESS[index] & (1 << write as u8) != 0 {
            Ok(system::REGISTERS[index])
        } else {
            Err(Error::Operand)
        }
    }
}

impl From<SysReg> for Operand {
    fn from(value: SysReg) -> Self {
        Self::System(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegisterUse {
    Absent,
    Optional,
    Required,
}

/// A named system operation or an explicit `(op1, CRn, CRm, op2)` selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SysOp(pub(super) u16);

impl SysOp {
    pub const fn new(op1: u8, crn: u8, crm: u8, op2: u8) -> Option<Self> {
        if op1 > 7 || crn > 15 || crm > 15 || op2 > 7 {
            return None;
        }
        Some(Self(
            0x8000 | ((op1 as u16) << 11) | ((crn as u16) << 7) | ((crm as u16) << 3) | op2 as u16,
        ))
    }

    const fn selector(self) -> u16 {
        if self.0 & 0x8000 != 0 {
            self.0 & 0x3fff
        } else {
            system::OPERATIONS[self.0 as usize] & 0x3fff
        }
    }

    pub const fn fields(self) -> (u8, u8, u8, u8) {
        let s = self.selector();
        (
            (s >> 11) as u8,
            (s >> 7) as u8 & 15,
            (s >> 3) as u8 & 15,
            s as u8 & 7,
        )
    }

    pub fn name(self) -> Option<&'static str> {
        (self.0 & 0x8000 == 0).then(|| system::operation_name(self.0))
    }

    pub fn mnemonic(self) -> Option<Mnemonic> {
        self.definition().map(|(name, _)| name)
    }

    const fn definition(self) -> Option<(Mnemonic, RegisterUse)> {
        if self.0 & 0x8000 == 0 {
            Some(system::SPELLINGS[self.0 as usize])
        } else {
            None
        }
    }

    pub(super) const fn read(word: u32) -> Self {
        let selector = (word >> 5) as u16 & 0x3fff;
        let space = ((word >> 21) as u16 & 3) << 14;
        let key = space | selector;
        let (mut lo, mut hi) = (0, system::OPERATIONS.len());
        while lo < hi {
            let i = (lo + hi) / 2;
            let op = system::OPERATIONS[i];
            if op == key {
                return Self(i as u16);
            }
            if op < key {
                lo = i + 1;
            } else {
                hi = i;
            }
        }
        Self(0x8000 | selector)
    }

    pub(super) const fn encode(self, word: u32) -> Result<u16, Error> {
        if self.0 & 0x8000 == 0
            && system::OPERATIONS[self.0 as usize] >> 14 != ((word >> 21) as u16 & 3)
        {
            return Err(Error::Operand);
        }
        Ok(self.selector())
    }

    pub(super) const fn for_alias(
        self,
        code: Code,
        name: Mnemonic,
        registers: bool,
    ) -> Result<Self, Error> {
        let word = code.form().value;
        let key = pass!(self.encode(word));
        let op = if self.0 & 0x8000 != 0 {
            Self::read(word | (key as u32) << 5)
        } else {
            self
        };
        let (family, usage) = field!(op.definition());
        if family.0 != name.0 {
            return Err(Error::Operand);
        }
        if matches!(
            (usage, registers),
            (RegisterUse::Absent, true) | (RegisterUse::Required, false)
        ) {
            return Err(Error::OperandCount);
        }
        Ok(op)
    }

    pub(super) fn spelling(word: u32, base: Mnemonic) -> (Mnemonic, bool) {
        let zr = word & 31 == 31;
        match Self::read(word).definition() {
            Some((name, RegisterUse::Absent)) if zr => (name, false),
            Some((name, RegisterUse::Optional)) => (name, !zr),
            Some((name, RegisterUse::Required)) => (name, true),
            _ => (base, !zr || base == Mnemonic::SYSL),
        }
    }

    pub(super) fn unpredictable(word: u32) -> bool {
        word & 31 != 31
            && matches!(
                Self::read(word).definition(),
                Some((_, RegisterUse::Absent))
            )
    }
}

impl From<SysOp> for Operand {
    fn from(value: SysOp) -> Self {
        Self::SysOp(value)
    }
}
