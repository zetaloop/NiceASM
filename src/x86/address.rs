use super::{Bitness, Environment, Instruction, Register, RegisterInput, generated};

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

pub(super) const fn register_size(reg: Register) -> Option<Bitness> {
    match reg {
        Register::EIP => Some(Bitness::Bits32),
        Register::RIP => Some(Bitness::Bits64),
        r if r.0.wrapping_sub(Register::AX.0) < 8 => Some(Bitness::Bits16),
        r if r.0.wrapping_sub(Register::EAX.0) < 32 => Some(Bitness::Bits32),
        r if r.0.wrapping_sub(Register::RAX.0) < 32 => Some(Bitness::Bits64),
        _ => None,
    }
}

impl Instruction {
    pub(super) const fn default_segment(&self) -> Register {
        if matches!(self.base, Register::BP | Register::EBP | Register::ESP)
            || matches!(self.index, Register::BP)
        {
            Register::SS
        } else {
            Register::DS
        }
    }

    pub(super) const fn register_size(&self) -> Option<Bitness> {
        match register_size(self.base) {
            Some(n) => Some(n),
            None => register_size(self.index),
        }
    }

    #[inline(always)]
    pub(super) fn address_form(&self, code: Bitness) -> (Kind, Bitness) {
        let (kind, size_operand, requires_addr32) =
            generated::ADDRESS_RULES[self.code().memory_form()];
        let size = self
            .address_size()
            .or_else(|| size_operand.and_then(|i| register_size(self.registers[usize::from(i)])))
            .or_else(|| self.register_size())
            .unwrap_or(if requires_addr32 && code == Bitness::Bits16 {
                Bitness::Bits32
            } else {
                code
            });
        (kind, size)
    }

    /// Returns the address of an explicit memory or address-generation operand.
    #[inline(always)]
    pub fn address(&self, operand: usize, env: impl Into<Environment>) -> Option<Address> {
        if operand >= self.header.layout.count.into() || !self.memory_operand(operand) {
            return None;
        }
        let env = env.into();
        let (kind, size) = self.address_form(env.code);
        let segment = match self.segment() {
            _ if kind == Kind::Unsegmented => Register::INVALID,
            r @ (Register::FS | Register::GS) => r,
            _ if env.code == Bitness::Bits64 => Register::INVALID,
            Register::INVALID => self.default_segment(),
            r => r,
        };
        Some(Address {
            base: self.base,
            index: self.index,
            segment,
            scale: 1 << self.scale_bits(),
            displacement: self.displacement(),
            size,
            code: env.code,
            stack: env.stack,
            kind,
            expression: Expression::Direct,
            element: 0,
        })
    }
}

impl Address {
    pub(super) fn implicit(
        env: Environment,
        size: Bitness,
        base: Register,
        segment: Register,
        displacement: i64,
    ) -> Self {
        Self {
            base,
            index: Register::INVALID,
            segment: if env.code == Bitness::Bits64
                && !matches!(segment, Register::FS | Register::GS)
            {
                Register::INVALID
            } else {
                segment
            },
            scale: 1,
            displacement,
            size,
            code: env.code,
            stack: env.stack,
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
    pub fn offset(&self, mut read: impl FnMut(RegisterInput) -> Option<u64>) -> Option<u64> {
        self.evaluate(false, &mut read)
    }

    /// Adds the effective segment base to the offset, before paging.
    pub fn linear(&self, mut read: impl FnMut(RegisterInput) -> Option<u64>) -> Option<u64> {
        self.evaluate(true, &mut read)
    }

    fn evaluate(
        &self,
        linear: bool,
        read: &mut impl FnMut(RegisterInput) -> Option<u64>,
    ) -> Option<u64> {
        if self.expression == Expression::Direct {
            return self.finish(self.operand(self.kind, read)?, linear, read);
        }
        self.derived(linear, read)
    }

    fn operand(
        &self,
        kind: Kind,
        read: &mut impl FnMut(RegisterInput) -> Option<u64>,
    ) -> Option<u64> {
        let mut value = self.displacement as u64;
        if !matches!(self.base, Register::INVALID | Register::RIP | Register::EIP) {
            let mut base = read(RegisterInput::Register(self.base))?;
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
                    read(RegisterInput::Register(self.index))?.wrapping_mul(self.element as u64)
                }
                Kind::Vector(bytes) => {
                    let v = read(RegisterInput::VectorElement {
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
                _ => read(RegisterInput::Register(self.index))?,
            };
            value = value.wrapping_add(index.wrapping_mul(self.scale.into()));
        }
        Some(value)
    }

    fn finish(
        &self,
        value: u64,
        linear: bool,
        read: &mut impl FnMut(RegisterInput) -> Option<u64>,
    ) -> Option<u64> {
        let offset = value & (u64::MAX >> (64 - self.size.bits()));
        if !linear || self.segment == Register::INVALID {
            return Some(offset);
        }
        let address = offset.wrapping_add(read(RegisterInput::SegmentBase(self.segment))?);
        Some(if self.code == Bitness::Bits64 {
            address
        } else {
            u64::from(address as u32)
        })
    }

    fn derived(
        &self,
        linear: bool,
        read: &mut impl FnMut(RegisterInput) -> Option<u64>,
    ) -> Option<u64> {
        use Expression as E;
        let value = self.displacement as u64;
        let value = match self.expression {
            E::Direct => unreachable!(),
            E::Descriptor => {
                let selector = if self.base == Register::INVALID {
                    value
                } else {
                    read(RegisterInput::Register(self.base))?
                } as u16;
                return Some(
                    read(RegisterInput::TableBase(if selector & 4 == 0 {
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
                let config = read(RegisterInput::Msr(0x1d4))?;
                let old_level = config & 3;
                let level = if let Some(v) = vector {
                    (read(RegisterInput::Msr(0x1d0))? >> (2 * v)) & 3
                } else {
                    0
                };
                let top = if level > old_level {
                    read(RegisterInput::Msr(if shadow {
                        0x1d0 + level as u32
                    } else {
                        0x1cc + level as u32
                    }))?
                } else if shadow {
                    read(RegisterInput::Register(Register::SSP))?.wrapping_sub(config & 8)
                } else {
                    read(RegisterInput::Register(Register::RSP))?.wrapping_sub(config & 0x1c0) & !63
                };
                let top = if shadow && self.displacement == -24 {
                    top & !7
                } else {
                    top
                };
                return Some(top.wrapping_add(value));
            }
            E::Table => value.wrapping_add(read(RegisterInput::TableBase(self.base))?),
            E::Msr(n, align) => self
                .operand(Kind::Scalar, read)?
                .wrapping_add(read(RegisterInput::Msr(n))? & !(u64::from(align) - 1)),
            E::Aligned(bytes) => value
                .wrapping_add(read(RegisterInput::Register(self.base))? & !(u64::from(bytes) - 1)),
            E::BitString(reg, bytes) => {
                let shift = 64 - bytes * 8;
                let bit = ((read(RegisterInput::Register(reg))? << shift) as i64) >> shift;
                self.operand(Kind::Scalar, read)?
                    .wrapping_add_signed((bit >> (bytes * 8).ilog2()) * i64::from(bytes))
            }
            E::LastShadow(reg, bytes) => {
                let last = (read(RegisterInput::Register(reg))? as u8).checked_sub(1)?;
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
                            if read(RegisterInput::Register(flags))?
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
                let base = read(RegisterInput::BoundsConfig)? & !0xfff;
                return Some(if self.code == Bitness::Bits64 {
                    let adjust = read(RegisterInput::BoundsWidthAdjust)?;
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
