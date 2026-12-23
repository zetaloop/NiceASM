use super::super::{
    Access, Flag, Mnemonic, Mode, Offset, Operand, Register::SP, Shift, ShiftKind, Storage,
};
use super::{Data, Effects, MemoryAddress, RegisterInput, RegisterValues, Rule, Transfer};

impl<V: RegisterValues, C: super::super::cpu::Target + ?Sized> Effects<'_, V, C> {
    /// Signed byte adjustment modulo 2^32 on normal completion. A possible
    /// change of active stack bank or a variable adjustment yields `None`.
    pub fn stack_delta(&self) -> Option<i64> {
        let mut inputs = super::cpu::Inputs::default();
        if self.unsupported(&mut inputs) {
            return Some(0);
        }
        let inst = self.instruction;
        let plan = inst.code.register_plan();
        let transfer = inst.code.transfer(inst);
        // A conditional ADC or RRX can use the same carry for execution and data.
        let mut carry = None;
        let mut read = |input| {
            if input == RegisterInput::Flag(Flag::C) {
                *carry.get_or_insert_with(|| self.values.read(input).map(|x| x & 1))
            } else {
                self.values.read(input)
            }
        };
        let execute = if transfer.is_some() {
            self.evaluate(true).1
        } else if let Some(condition) = inst.condition() {
            condition.evaluate(|f| read(RegisterInput::Flag(f)).map(|n| n & 1 != 0))
        } else {
            Some(true)
        };
        if execute == Some(false) {
            return Some(0);
        }
        match transfer {
            Some(Transfer::Memory) => return None,
            Some(Transfer::Saved { .. } | Transfer::Eret) => {
                let current = self.env.mode?;
                if let Some(target) = Mode::from_bits(self.saved_mode()?)
                    && SP.storage(current) != SP.storage(target)
                    && self.return_allowed(target) != Some(false)
                {
                    return None;
                }
            }
            _ => (),
        }
        let delta = match plan.rule {
            Rule::Integer(writes, _) => {
                if writes == 0 || !inst.operands().take(writes.into()).any(|o| o == SP.into()) {
                    return Some(0);
                }
                if writes != 1 {
                    return None;
                }
                self.arithmetic(read)?
            }
            Rule::Address(Data::Core {
                load: true,
                low: false,
                bytes,
                ..
            }) if self.data_registers(0, bytes) & (1 << 13) != 0 => return None,
            Rule::Address(Data::Core {
                load: false,
                exclusive: true,
                ..
            }) if self.reg(0) == SP => return None,
            Rule::Address(Data::Core {
                writeback: false, ..
            }) => return Some(0),
            Rule::Address(_) | Rule::VectorMemory { .. } => {
                if inst.writeback() != Some(SP) {
                    return Some(0);
                }
                let MemoryAddress::Base(m) = inst.data_address() else {
                    unreachable!()
                };
                if let Rule::VectorMemory {
                    width, elements, ..
                } = plan.rule
                {
                    let (count, excess) = self.structure(width / 8, elements);
                    if excess {
                        return None;
                    }
                    if m.offset == Offset::Transfer {
                        let step = i64::from(count * elements * (width / 8));
                        return (execute == Some(true) && !inst.unpredictable()).then_some(step);
                    }
                }
                m.offset.delta(read)? as i32
            }
            Rule::Vectors { index, .. } => {
                if inst.writeback() != Some(SP) {
                    return Some(0);
                }
                index.adjustment(4 * (inst.fields & 255) as i32)
            }
            Rule::List { load, pair, index } => {
                let Some(list) = self.list_transfer(load, pair) else {
                    return Some(0);
                };
                if load
                    && list.mask & (1 << 13) != 0
                    && (list.bank == self.env.mode
                        || matches!(self.env.mode, Some(Mode::User | Mode::System)))
                {
                    return None;
                }
                if list.base != SP || !list.writeback {
                    return Some(0);
                }
                if list.variable || list.conditional {
                    return None;
                }
                index.adjustment(4 * list.mask.count_ones() as i32)
            }
            Rule::Srs(index) => {
                if inst.writeback().is_none() {
                    return Some(0);
                }
                let Some((target, maybe)) = self.srs_target() else {
                    return Some(0);
                };
                let target = target?;
                if !self.env.modes().any(|m| {
                    !matches!(m, Mode::User | Mode::System | Mode::Hyp)
                        && SP.storage(m) == SP.storage(target)
                }) {
                    return Some(0);
                }
                if maybe {
                    return None;
                }
                index.adjustment(8)
            }
            Rule::Entry(entry) => return self.same_stack(entry).then_some(0),
            Rule::ChangeMode => {
                for op in inst.operands() {
                    if let Operand::Immediate(value) = op {
                        return self.switch(value.value() as u32);
                    }
                }
                return Some(0);
            }
            Rule::Status => {
                if let Some(Operand::Psr(psr)) = inst.operand(0)
                    && !psr.saved
                    && psr.mask.is_some_and(|m| m & 1 != 0)
                    && !matches!(self.env.mode, Some(Mode::User | Mode::Hyp))
                {
                    return self.switch(self.value(inst.operand(1)?)?);
                }
                return (inst.operand(0) != Some(SP.into())).then_some(0);
            }
            Rule::Banked | Rule::Coprocessor | Rule::FloatStatus => {
                let mut changes = false;
                let mut check = |a: super::RegisterAccess| {
                    if matches!(a.access, Access::Write | Access::ConditionalWrite) {
                        changes |= match a.storage {
                            Storage::Register(SP) => true,
                            Storage::Banked(_) => {
                                self.env.modes().any(|m| SP.storage(m) == a.storage)
                            }
                            _ => false,
                        }
                    }
                };
                match plan.rule {
                    Rule::Banked => self.banked(false).for_each(check),
                    Rule::Coprocessor => self.coprocessor(false, &inputs, &mut check),
                    _ => self.fp_status(false, &mut check),
                }
                return (!changes).then_some(0);
            }
            Rule::Pair if matches!(inst.operand(0), Some(Operand::Register(_))) => {
                return (inst.operand(0) != Some(SP.into()) && inst.operand(1) != Some(SP.into()))
                    .then_some(0);
            }
            Rule::Adr
            | Rule::SelectBytes
            | Rule::BitField(_)
            | Rule::Upper
            | Rule::Copy(..)
            | Rule::Scalar { .. } => {
                return (inst.operand(0) != Some(SP.into())).then_some(0);
            }
            _ => return Some(0),
        };
        (delta == 0 || execute == Some(true) && !inst.unpredictable()).then_some(i64::from(delta))
    }

    fn switch(&self, bits: u32) -> Option<i64> {
        let Some(target) = Mode::from_bits(bits) else {
            return Some(0);
        };
        self.env
            .modes()
            .all(|m| {
                SP.storage(m) == SP.storage(target) || self.mode_change(m, target) == Some(false)
            })
            .then_some(0)
    }

    fn value(&self, op: Operand) -> Option<u32> {
        match op {
            Operand::Register(r) => self.values.read(RegisterInput::Register(r)),
            Operand::Immediate(n) => Some(n.value() as u32),
            Operand::RotatedImmediate(n) => Some(n.into()),
            _ => None,
        }
    }

    fn arithmetic(&self, mut read: impl FnMut(RegisterInput) -> Option<u32>) -> Option<i32> {
        use Mnemonic as M;
        let i = self.instruction;
        let op = i.code.mnemonic();
        let mut args = i.operands().skip(1);
        let a = args.next()?;
        let b = args.next();
        let (base, arg, shift) = match b {
            None | Some(Operand::Shift(_)) => (Operand::Register(SP), a, b),
            Some(b) => (a, b, args.next()),
        };
        if matches!(op, M::MOV | M::MOVS)
            && arg == SP.into()
            && matches!(
                shift,
                None | Some(Operand::Shift(Shift::Immediate(ShiftKind::Lsl, 0)))
            )
        {
            return Some(0);
        }
        let relative = matches!(
            op,
            M::ADD | M::ADDS | M::SUB | M::SUBS | M::ADC | M::ADCS | M::SBC | M::SBCS
        ) && base == SP.into();
        let sp = if relative { 0 } else { self.value(SP.into())? };
        let left = if base == SP.into() {
            sp
        } else {
            self.value(base)?
        };
        let raw = if arg == base && !relative {
            left
        } else if arg == SP.into() && !relative {
            sp
        } else {
            self.value(arg)?
        };
        let right = if let Some(Operand::Shift(shift)) = shift {
            shift.apply(raw, |input| match input {
                RegisterInput::Register(r) if arg == r.into() => Some(raw),
                RegisterInput::Register(SP) if !relative => Some(sp),
                RegisterInput::Register(r) if base == r.into() && !relative => Some(left),
                _ => read(input),
            })?
        } else {
            raw
        };
        let mut c = || read(RegisterInput::Flag(Flag::C));
        let result = match op {
            M::ADD | M::ADDS => left.wrapping_add(right),
            M::SUB | M::SUBS => left.wrapping_sub(right),
            M::RSB | M::RSBS => right.wrapping_sub(left),
            M::ADC | M::ADCS => left.wrapping_add(right).wrapping_add(c()?),
            M::SBC | M::SBCS => left.wrapping_add(!right).wrapping_add(c()?),
            M::RSC | M::RSCS => right.wrapping_add(!left).wrapping_add(c()?),
            M::AND | M::ANDS => left & right,
            M::BIC | M::BICS => left & !right,
            M::ORR | M::ORRS => left | right,
            M::EOR | M::EORS => left ^ right,
            M::MOV | M::MOVS => right,
            M::MVN | M::MVNS => !right,
            _ => return None,
        };
        Some(result.wrapping_sub(sp) as i32)
    }
}
