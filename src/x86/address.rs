use super::{Bitness, Instruction, Memory, Register, generated};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionMode {
    Real,
    Virtual8086,
    Protected,
    /// 16- or 32-bit code with IA-32e active.
    Compatibility,
    /// 64-bit code with IA-32e active.
    Long,
}

/// Effective shadow-stack enables at CPL 3 and CPL 0–2, respectively.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShadowStacks {
    pub user: Option<bool>,
    pub supervisor: Option<bool>,
}

impl From<bool> for ShadowStacks {
    fn from(enabled: bool) -> Self {
        Self {
            user: Some(enabled),
            supervisor: Some(enabled),
        }
    }
}

/// Code-segment and stack-address widths, plus any known execution conditions.
/// In legacy modes the stack width comes from SS.B.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mode {
    pub code: Bitness,
    pub stack: Bitness,
    pub execution: Option<ExecutionMode>,
    pub cpl: Option<u8>,
    pub fred: Option<bool>,
    pub shadow_stacks: ShadowStacks,
}

impl From<Bitness> for Mode {
    fn from(code: Bitness) -> Self {
        Self {
            code,
            stack: code,
            execution: None,
            cpl: None,
            fred: None,
            shadow_stacks: ShadowStacks::default(),
        }
    }
}

/// A runtime value used to evaluate an address, taken from the state before the instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressInput {
    Register(Register),
    SegmentBase(Register),
    Msr(u32),
    VectorElement {
        register: Register,
        index: usize,
        bytes: u8,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Scalar,
    Unsegmented,
    Base,
    Vector(u8),
    Stride,
    Pop(u8),
}

/// The address expression of an operand. For MPX `mib` this is the pointer's location,
/// used by the processor to look up the bounds-table entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Address {
    base: Register,
    index: Register,
    segment: Register,
    scale: u8,
    displacement: i64,
    size: Bitness,
    mode: Mode,
    kind: Kind,
    element: usize,
}

pub(super) fn register_size(reg: Register) -> Option<Bitness> {
    [
        (Register::AX, 8, Bitness::Bits16),
        (Register::EAX, 32, Bitness::Bits32),
        (Register::RAX, 32, Bitness::Bits64),
    ]
    .into_iter()
    .find_map(|(bank, n, bits)| (bank.0..bank.0 + n).contains(&reg.0).then_some(bits))
    .or(match reg {
        Register::EIP => Some(Bitness::Bits32),
        Register::RIP => Some(Bitness::Bits64),
        _ => None,
    })
}

impl Memory {
    pub(super) fn register_size(self) -> Option<Bitness> {
        register_size(self.base).or_else(|| register_size(self.index))
    }
}

impl Instruction {
    /// Returns the address of an explicit memory or address-generation operand.
    pub fn address(&self, operand: usize, mode: impl Into<Mode>) -> Option<Address> {
        if operand >= self.header.layout.count.into() || !self.memory_operand(operand) {
            return None;
        }
        let mode = mode.into();
        let m = self.memory_fields();
        let (kind, size_operand, requires_addr32) = generated::address_rule(self.code());
        let size = m
            .address_size
            .or_else(|| size_operand.and_then(|i| register_size(self.registers[i])))
            .or_else(|| m.register_size())
            .unwrap_or(if requires_addr32 && mode.code == Bitness::Bits16 {
                Bitness::Bits32
            } else {
                mode.code
            });
        let segment = match m.segment {
            _ if kind == Kind::Unsegmented => Register::INVALID,
            r @ (Register::FS | Register::GS) => r,
            _ if mode.code == Bitness::Bits64 => Register::INVALID,
            Register::INVALID => {
                if matches!(m.base, Register::BP | Register::EBP | Register::ESP)
                    || (size == Bitness::Bits16 && m.index == Register::BP)
                {
                    Register::SS
                } else {
                    Register::DS
                }
            }
            r => r,
        };
        Some(Address {
            base: m.base,
            index: m.index,
            segment,
            scale: m.scale,
            displacement: m.displacement,
            size,
            mode,
            kind,
            element: 0,
        })
    }
}

impl Address {
    pub(super) const fn segment(self) -> Register {
        self.segment
    }

    /// Selects the VSIB element or tile row. The initial index is zero.
    pub const fn element(mut self, index: usize) -> Self {
        self.element = index;
        self
    }

    /// Computes the effective offset at the operand's address width.
    pub fn offset(&self, mut read: impl FnMut(AddressInput) -> Option<u64>) -> Option<u64> {
        let mut value = self.displacement as u64;
        if !matches!(self.base, Register::INVALID | Register::RIP | Register::EIP) {
            let mut base = read(AddressInput::Register(self.base))?;
            if let Kind::Pop(bytes) = self.kind
                && matches!(self.base, Register::ESP | Register::RSP)
            {
                let mask = u64::MAX >> (64 - self.mode.stack.bits());
                base = (base & !mask) | (base.wrapping_add(u64::from(bytes)) & mask);
            }
            value = value.wrapping_add(base);
        }
        if self.index != Register::INVALID {
            let index = match self.kind {
                Kind::Base => 0,
                Kind::Stride if self.element == 0 => 0,
                Kind::Stride => {
                    read(AddressInput::Register(self.index))?.wrapping_mul(self.element as u64)
                }
                Kind::Vector(bytes) => {
                    let v = read(AddressInput::VectorElement {
                        register: self.index,
                        index: self.element,
                        bytes,
                    })?;
                    if bytes == 4 {
                        v as i32 as i64 as u64
                    } else {
                        v
                    }
                }
                _ => read(AddressInput::Register(self.index))?,
            };
            value = value.wrapping_add(index.wrapping_mul(self.scale.into()));
        }
        Some(value & (u64::MAX >> (64 - self.size.bits())))
    }

    /// Adds the effective segment base to the offset, before paging.
    pub fn linear(&self, mut read: impl FnMut(AddressInput) -> Option<u64>) -> Option<u64> {
        let offset = self.offset(&mut read)?;
        if self.segment == Register::INVALID {
            return Some(offset);
        }
        let address = offset.wrapping_add(read(AddressInput::SegmentBase(self.segment))?);
        Some(if self.mode.code == Bitness::Bits64 {
            address
        } else {
            u64::from(address as u32)
        })
    }
}
