use super::{Error, Operand, generated::system};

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

    pub const fn fields(self) -> (u8, u8, u8, u8, u8) {
        let raw = if self.0 & 0x8000 == 0 {
            system::REGISTERS[self.0 as usize].0
        } else {
            self.0
        };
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
