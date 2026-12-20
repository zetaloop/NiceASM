use super::{Error, Instruction, Mnemonic, Operand, Register, generated};

/// A named system access or explicit coprocessor selection fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SysReg(pub(super) u16);

pub(super) enum Selection {
    Named(SysReg),
    Identification,
    Implementation,
    Unallocated,
}

impl SysReg {
    pub(super) fn selection(self, write: bool) -> Selection {
        use Selection::*;
        if self.0 < Self::FP {
            return Named(self);
        }
        // Arm ARM G7.3.1: unused CPUID reads return RES0 or UNKNOWN.
        match self.fields() {
            Some((15, 0, 0, 0, 4 | 7)) if !write => Named(Self::MIDR),
            Some((15, 0, 0, _, _)) if !write => Identification,
            Some(
                (15, _, 9, 0..=2 | 5..=8 | 15, _)
                | (15, _, 10, 0 | 1 | 4 | 8, _)
                | (15, _, 11, 0..=8 | 15, _)
                | (15, _, 15, _, _)
                | (14, 1, 0..=7, _, _),
            ) => Implementation,
            None if matches!(self.pair_fields(), Some((15, _, 15))) => Implementation,
            _ => Unallocated,
        }
    }

    pub(super) const SINGLE: u16 = 0x8000;
    pub(super) const PAIR: u16 = 0x4000;
    pub(super) const FP: u16 = 0x2000;

    /// Numeric selector for MRC or MCR.
    pub const fn new(cp: u8, opc1: u8, crn: u8, crm: u8, opc2: u8) -> Option<Self> {
        if cp < 14 || cp > 15 || opc1 > 7 || crn > 15 || crm > 15 || opc2 > 7 {
            return None;
        }
        Some(Self(
            Self::SINGLE
                | ((cp as u16 & 1) << 14)
                | ((opc1 as u16) << 11)
                | ((crn as u16) << 7)
                | ((crm as u16) << 3)
                | opc2 as u16,
        ))
    }

    /// Numeric selector for MRRC or MCRR.
    pub const fn pair(cp: u8, opc1: u8, crm: u8) -> Option<Self> {
        if cp < 14 || cp > 15 || opc1 > 15 || crm > 15 {
            return None;
        }
        Some(Self(
            Self::PAIR | ((cp as u16 & 1) << 8) | ((opc1 as u16) << 4) | crm as u16,
        ))
    }

    /// Numeric selector for VMRS or VMSR.
    pub const fn fp(reg: u8) -> Option<Self> {
        if reg < 16 {
            Some(Self(Self::FP | reg as u16))
        } else {
            None
        }
    }

    pub fn fp_field(self) -> Option<u8> {
        self.selector(Self::FP).map(|v| v as u8)
    }

    fn selector(self, tag: u16) -> Option<u16> {
        let raw = if self.0 < Self::FP {
            generated::SYSTEM_FIELDS[self.0 as usize][usize::from(tag == Self::PAIR)]
        } else {
            self.0
        };
        raw.checked_sub(tag).filter(|bits| *bits < tag)
    }

    pub fn fields(self) -> Option<(u8, u8, u8, u8, u8)> {
        let raw = self.selector(Self::SINGLE)?;
        Some((
            14 + (raw >> 14) as u8,
            (raw >> 11) as u8 & 7,
            (raw >> 7) as u8 & 15,
            (raw >> 3) as u8 & 15,
            raw as u8 & 7,
        ))
    }

    pub fn pair_fields(self) -> Option<(u8, u8, u8)> {
        let raw = self.selector(Self::PAIR)?;
        Some((14 + (raw >> 8) as u8, (raw >> 4) as u8 & 15, raw as u8 & 15))
    }

    pub(super) fn decode(bits: u16, tag: u16, write: bool) -> Self {
        let raw = bits | tag;
        let rows = &generated::SYSTEM_NAMES;
        match rows.binary_search_by_key(&raw, |r| r[0]) {
            Ok(i) => Self(rows[i][1 + usize::from(write)]),
            Err(_) => Self(raw),
        }
    }

    pub(super) fn encode(self, tag: u16, write: bool) -> Result<u16, Error> {
        if self.0 < Self::FP {
            let bit = 2 * u8::from(tag == Self::PAIR) + u8::from(write);
            if generated::SYSTEM_ACCESS[self.0 as usize] & (1 << bit) == 0 {
                return Err(Error::Operand);
            }
        }
        self.selector(tag).ok_or(Error::Operand)
    }
}

impl From<SysReg> for Operand {
    fn from(value: SysReg) -> Self {
        Self::System(value)
    }
}

impl Instruction {
    pub(super) fn cp_register(&self, pair: bool, write: bool) -> SysReg {
        let bits = super::operand::read(generated::CP_FIELDS[usize::from(pair)], self.fields);
        SysReg::decode(
            bits as u16,
            if pair { SysReg::PAIR } else { SysReg::SINGLE },
            write,
        )
    }

    pub(super) fn coprocessor_operand(&self, index: usize) -> Operand {
        use Operand::{Coprocessor, CpRegister};
        let w = self.fields;
        match index {
            0 => Coprocessor((w >> 8 & 15) as u8),
            2 if self.mnemonic() == Mnemonic::MRC && w >> 12 & 15 == 15 => Operand::ApsrNzcv,
            2 => Register::ALL[(w >> 12 & 15) as usize].into(),
            4 => CpRegister((w & 15) as u8),
            5 => (w >> 5 & 7).into(),
            _ if matches!(self.mnemonic(), Mnemonic::MRRC | Mnemonic::MCRR) => {
                if index == 1 {
                    (w >> 4 & 15).into()
                } else {
                    Register::ALL[(w >> 16 & 15) as usize].into()
                }
            }
            1 => (w >> 21 & 7).into(),
            _ => CpRegister((w >> 16 & 15) as u8),
        }
    }
}
