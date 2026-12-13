use super::{Access, Bitness, Effects, Mnemonic, Operand, Register, generated};

pub(crate) enum StackRule {
    Adjust(i16),
    Enter(u8),
    Return(u8),
    SystemCall,
    Unchanged,
    Interrupt,
    Far(i8),
    Replace,
    Other,
}

impl<V: super::RegisterValues> Effects<'_, V> {
    /// Byte increment of the issuer's stack pointer, modulo its address width.
    /// For a call this describes entry to the callee. Returns `None` without a known fixed increment.
    pub fn stack_delta(&self) -> Option<i64> {
        self.context().stack_increment(&self.values)
    }
}

impl Effects<'_> {
    fn stack_increment(self, values: &impl super::RegisterValues) -> Option<i64> {
        let i = self.instruction;
        let imm = |n| match i.operand(n) {
            Some(Operand::Immediate(v)) => Some(v),
            _ => None,
        };
        let writes_sp = || {
            i.operands().enumerate().any(|(n, o)| {
                matches!(o, Operand::Register(r) if r.enclosing(Bitness::Bits64) == Register::RSP)
                    && i.operand_access(n).is_some_and(Access::may_write)
            })
        };
        match generated::stack_rule(self) {
            StackRule::Unchanged => Some(0),
            StackRule::Adjust(n) => (!writes_sp()).then_some(n.into()),
            StackRule::Enter(size) => {
                Some(-i64::from(size) * (1 + (imm(1)? & 31) as i64) - i64::from(imm(0)? as u16))
            }
            StackRule::Return(size) => {
                Some(i64::from(size) + i64::from(imm(0).unwrap_or(0) as u16))
            }
            StackRule::Replace => None,
            StackRule::SystemCall => (self.mode.fred_enabled() == Some(false)).then_some(0),
            StackRule::Interrupt => {
                (self.mode.execution == Some(super::ExecutionMode::Real)).then_some(-6)
            }
            StackRule::Far(bytes) => {
                if bytes < 0 {
                    let frame = self.far().frame;
                    return (frame.min != 0 && frame.min == frame.max)
                        .then_some(-i64::from(frame.min));
                }
                let real = match i.code().mnemonic() {
                    Mnemonic::RETF => self.mode.real_segments() == Some(true),
                    _ => self.mode.execution == Some(super::ExecutionMode::Real),
                };
                real.then(|| i64::from(bytes) + i64::from(imm(0).unwrap_or(0) as u16))
            }
            StackRule::Other if i.code().mnemonic() == Mnemonic::JMP_FAR => {
                (self.far().task.max == 0).then_some(0)
            }
            StackRule::Other if !writes_sp() => Some(0),
            StackRule::Other => {
                let Operand::Register(dest) = i.operand(0)? else {
                    return None;
                };
                let same = |n| i.operand(n) == Some(Operand::Register(dest));
                let width = dest.bit_size(self.mode.code)?;
                let stack_width = u16::from(self.mode.stack.bits());
                if i.code().mnemonic() == Mnemonic::MOV && same(1) {
                    return (!(width == 32 && stack_width == 64)).then_some(0);
                }
                if dest.enclosing(Bitness::Bits64) != Register::RSP || width < stack_width {
                    return None;
                }
                match i.code().mnemonic() {
                    Mnemonic::ADD | Mnemonic::SUB => {
                        let n = i.operands().len() - 1;
                        if n == 2 && !same(1) {
                            return None;
                        }
                        let shift = 64 - stack_width;
                        let v = ((self.scalar(i.operand(n)?, values)? << shift) as i64) >> shift;
                        Some(if i.code().mnemonic() == Mnemonic::SUB {
                            v.wrapping_neg()
                        } else {
                            v
                        })
                    }
                    Mnemonic::INC if i.operands().len() == 1 || same(1) => Some(1),
                    Mnemonic::DEC if i.operands().len() == 1 || same(1) => Some(-1),
                    Mnemonic::LEA => match i.operand(1)? {
                        Operand::Memory(m)
                            if m.index == Register::INVALID
                                && m.base.enclosing(Bitness::Bits64) == Register::RSP
                                && m.base.bit_size(self.mode.code)? >= stack_width =>
                        {
                            Some(m.displacement)
                        }
                        _ => None,
                    },
                    _ => None,
                }
            }
        }
    }
}
