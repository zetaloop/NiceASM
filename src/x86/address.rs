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
    /// Format of the current task state segment, independent of the stack and call gate widths.
    pub tss: Option<Bitness>,
    pub execution: Option<ExecutionMode>,
    pub cpl: Option<u8>,
    pub fred: Option<bool>,
    /// Effective MPX enable at the current privilege level.
    pub mpx: Option<bool>,
    /// Effective VMGEXIT parameter delivery in the current guest.
    pub vmgexit_parameter: Option<bool>,
    pub shadow_stacks: ShadowStacks,
}

impl From<Bitness> for Mode {
    fn from(code: Bitness) -> Self {
        Self {
            code,
            stack: code,
            tss: None,
            execution: None,
            cpl: None,
            fred: None,
            mpx: None,
            vmgexit_parameter: None,
            shadow_stacks: ShadowStacks::default(),
        }
    }
}

/// A runtime value used to evaluate an address, taken from the state before the instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressInput {
    Register(Register),
    SegmentBase(Register),
    /// Linear base of a descriptor table, or cached base of the task register.
    TableBase(Register),
    Msr(u32),
    /// Active BNDCFGU or IA32_BNDCFGS, selected by the current privilege level.
    BoundsConfig,
    /// Active MPX address-width adjustment (MAWAU in user mode, zero in supervisor mode).
    BoundsWidthAdjust,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Expression {
    Direct,
    BoundsDirectory,
    BitString(Register, u8),
    Aligned(u32),
    Table,
    Msr(u32, u8),
    Descriptor,
    LastShadow(Register, u8),
    Step(i16),
    String(u16),
    FredStack(Option<u8>, bool),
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
    code: Bitness,
    stack: Bitness,
    kind: Kind,
    expression: Expression,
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
    pub(super) fn address_form(&self, code: Bitness) -> (Kind, Bitness) {
        let m = self.memory_fields();
        let (kind, size_operand, requires_addr32) = generated::address_rule(self.code());
        let size = m
            .address_size
            .or_else(|| size_operand.and_then(|i| register_size(self.registers[i])))
            .or_else(|| m.register_size())
            .unwrap_or(if requires_addr32 && code == Bitness::Bits16 {
                Bitness::Bits32
            } else {
                code
            });
        (kind, size)
    }

    /// Returns the address of an explicit memory or address-generation operand.
    pub fn address(&self, operand: usize, mode: impl Into<Mode>) -> Option<Address> {
        if operand >= self.header.layout.count.into() || !self.memory_operand(operand) {
            return None;
        }
        let mode = mode.into();
        let m = self.memory_fields();
        let (kind, size) = self.address_form(mode.code);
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
            code: mode.code,
            stack: mode.stack,
            kind,
            expression: Expression::Direct,
            element: 0,
        })
    }
}

impl Address {
    pub(super) fn implicit(
        mode: Mode,
        size: Bitness,
        base: Register,
        segment: Register,
        displacement: i64,
    ) -> Self {
        Self {
            base,
            index: Register::INVALID,
            segment: if mode.code == Bitness::Bits64
                && !matches!(segment, Register::FS | Register::GS)
            {
                Register::INVALID
            } else {
                segment
            },
            scale: 1,
            displacement,
            size,
            code: mode.code,
            stack: mode.stack,
            kind: Kind::Scalar,
            expression: Expression::Direct,
            element: 0,
        }
    }

    pub(super) fn with_kind(mut self, kind: Expression) -> Self {
        self.expression = kind;
        self
    }

    pub(super) fn indexed(mut self, index: Register, scale: u8) -> Self {
        self.index = index;
        self.scale = scale;
        self
    }

    pub(super) const fn segment(self) -> Register {
        self.segment
    }

    /// Selects an element of an indexed, strided or repeated access. The initial index is zero.
    pub const fn element(mut self, index: usize) -> Self {
        self.element = index;
        self
    }

    /// Computes the effective offset at the operand's address width.
    pub fn offset(&self, mut read: impl FnMut(AddressInput) -> Option<u64>) -> Option<u64> {
        self.evaluate(false, &mut read)
    }

    /// Adds the effective segment base to the offset, before paging.
    pub fn linear(&self, mut read: impl FnMut(AddressInput) -> Option<u64>) -> Option<u64> {
        self.evaluate(true, &mut read)
    }

    fn evaluate(
        &self,
        linear: bool,
        read: &mut impl FnMut(AddressInput) -> Option<u64>,
    ) -> Option<u64> {
        if self.expression == Expression::Direct {
            return self.finish(self.operand(self.kind, read)?, linear, read);
        }
        self.derived(linear, read)
    }

    fn operand(
        &self,
        kind: Kind,
        read: &mut impl FnMut(AddressInput) -> Option<u64>,
    ) -> Option<u64> {
        let mut value = self.displacement as u64;
        if !matches!(self.base, Register::INVALID | Register::RIP | Register::EIP) {
            let mut base = read(AddressInput::Register(self.base))?;
            if let Kind::Pop(bytes) = kind
                && matches!(self.base, Register::ESP | Register::RSP)
            {
                let mask = u64::MAX >> (64 - self.stack.bits());
                base = (base & !mask) | (base.wrapping_add(bytes.into()) & mask);
            }
            value = value.wrapping_add(base);
        }
        if self.index != Register::INVALID {
            let index = match kind {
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
        Some(value)
    }

    fn finish(
        &self,
        value: u64,
        linear: bool,
        read: &mut impl FnMut(AddressInput) -> Option<u64>,
    ) -> Option<u64> {
        let offset = value & (u64::MAX >> (64 - self.size.bits()));
        if !linear || self.segment == Register::INVALID {
            return Some(offset);
        }
        let address = offset.wrapping_add(read(AddressInput::SegmentBase(self.segment))?);
        Some(if self.code == Bitness::Bits64 {
            address
        } else {
            u64::from(address as u32)
        })
    }

    fn derived(
        &self,
        linear: bool,
        read: &mut impl FnMut(AddressInput) -> Option<u64>,
    ) -> Option<u64> {
        use Expression as E;
        let value = self.displacement as u64;
        let value = match self.expression {
            E::Direct => unreachable!(),
            E::Descriptor => {
                let selector = if self.base == Register::INVALID {
                    value
                } else {
                    read(AddressInput::Register(self.base))?
                } as u16;
                return Some(
                    read(AddressInput::TableBase(if selector & 4 == 0 {
                        Register::GDTR
                    } else {
                        Register::LDTR
                    }))?
                    .wrapping_add(u64::from(selector & !7))
                        & (u64::MAX >> (64 - self.size.bits())),
                );
            }
            E::FredStack(vector, shadow) => {
                // Intel SDM vol. 3A, FRED event delivery: the old CSL and optional vector select the stack.
                let config = read(AddressInput::Msr(0x1d4))?;
                let old_level = config & 3;
                let level = if let Some(v) = vector {
                    (read(AddressInput::Msr(0x1d0))? >> (2 * v)) & 3
                } else {
                    0
                };
                let top = if level > old_level {
                    read(AddressInput::Msr(if shadow {
                        0x1d0 + level as u32
                    } else {
                        0x1cc + level as u32
                    }))?
                } else if shadow {
                    read(AddressInput::Register(Register::SSP))?.wrapping_sub(config & 8)
                } else {
                    read(AddressInput::Register(Register::RSP))?.wrapping_sub(config & 0x1c0) & !63
                };
                let top = if shadow && self.displacement == -24 {
                    top & !7
                } else {
                    top
                };
                return Some(top.wrapping_add(value));
            }
            E::Table => value.wrapping_add(read(AddressInput::TableBase(self.base))?),
            E::Msr(n, align) => self
                .operand(Kind::Scalar, read)?
                .wrapping_add(read(AddressInput::Msr(n))? & !(u64::from(align) - 1)),
            E::Aligned(bytes) => value
                .wrapping_add(read(AddressInput::Register(self.base))? & !(u64::from(bytes) - 1)),
            E::BitString(reg, bytes) => {
                let shift = 64 - bytes * 8;
                let bit = ((read(AddressInput::Register(reg))? << shift) as i64) >> shift;
                self.operand(Kind::Scalar, read)?
                    .wrapping_add_signed((bit >> (bytes * 8).ilog2()) * i64::from(bytes))
            }
            E::LastShadow(reg, bytes) => {
                let last = (read(AddressInput::Register(reg))? as u8).checked_sub(1)?;
                self.operand(Kind::Scalar, read)?
                    .wrapping_add(u64::from(last) * u64::from(bytes))
            }
            E::Step(_) | E::String(_) => {
                let mut value = self.operand(Kind::Scalar, read)?;
                if self.element != 0 {
                    let step = match self.expression {
                        E::Step(n) => i64::from(n),
                        E::String(bytes) => {
                            let flags = if self.code == Bitness::Bits64 {
                                Register::RFLAGS
                            } else {
                                Register::EFLAGS
                            };
                            if read(AddressInput::Register(flags))?
                                & u64::from(super::FlagEffects::DF)
                                == 0
                            {
                                i64::from(bytes)
                            } else {
                                -i64::from(bytes)
                            }
                        }
                        _ => unreachable!(),
                    };
                    value = value.wrapping_add((step as u64).wrapping_mul(self.element as u64));
                }
                value
            }
            E::BoundsDirectory => {
                let pointer = self.finish(self.operand(Kind::Base, read)?, true, read)?;
                let base = read(AddressInput::BoundsConfig)? & !0xfff;
                return Some(if self.code == Bitness::Bits64 {
                    let adjust = read(AddressInput::BoundsWidthAdjust)?;
                    let pointer = pointer & (u64::MAX >> 16u64.saturating_sub(adjust));
                    base.wrapping_add((pointer >> 20) << 3)
                } else {
                    u64::from((base as u32).wrapping_add(((pointer as u32) >> 12) << 2))
                });
            }
        };
        self.finish(value, linear, read)
    }
}
