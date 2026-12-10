use super::{Code, Error, Mnemonic, Operand, generated::system};

/// A named system register or an explicit `S<op0>_<op1>_C<n>_C<m>_<op2>` selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SysReg(pub(super) u16);

impl SysReg {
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
            system::REGISTERS[self.0 as usize].0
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

    pub(super) fn decode(raw: u16, write: bool) -> Self {
        let rows = &system::REGISTERS;
        let start = rows.partition_point(|&(bits, _)| bits < raw);
        for (i, &(bits, access)) in rows[start..].iter().enumerate() {
            if bits != raw {
                break;
            }
            if access & (1 << u8::from(write)) != 0 {
                return Self((start + i) as u16);
            }
        }
        Self(raw)
    }

    pub(super) fn encode(self, write: bool) -> Result<u16, Error> {
        if self.0 & 0x8000 != 0 {
            return Ok(self.0);
        }
        let (raw, access) = system::REGISTERS[usize::from(self.0)];
        (access & (1 << u8::from(write)) != 0)
            .then_some(raw)
            .ok_or(Error::Operand)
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

    fn definition(self) -> Option<(Mnemonic, RegisterUse)> {
        system::SPELLINGS.get(usize::from(self.0)).copied()
    }

    pub(super) fn read(word: u32) -> Self {
        let selector = (word >> 5) as u16 & 0x3fff;
        let space = ((word >> 21) as u16 & 3) << 14;
        match system::OPERATIONS.binary_search(&(space | selector)) {
            Ok(i) => Self(i as u16),
            Err(_) => Self(0x8000 | selector),
        }
    }

    pub(super) fn encode(self, word: u32) -> Result<u16, Error> {
        if self.0 & 0x8000 == 0
            && system::OPERATIONS[usize::from(self.0)] >> 14 != ((word >> 21) as u16 & 3)
        {
            return Err(Error::Operand);
        }
        Ok(self.selector())
    }

    pub(super) fn for_alias(
        self,
        code: Code,
        name: Mnemonic,
        registers: bool,
    ) -> Result<Self, Error> {
        let word = code.form().value;
        let key = self.encode(word)?;
        let op = if self.0 & 0x8000 != 0 {
            Self::read(word | u32::from(key) << 5)
        } else {
            self
        };
        let (family, usage) = op.definition().ok_or(Error::Operand)?;
        if family != name {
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
