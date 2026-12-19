use super::{
    BitRange, Code, Condition, Encoded, Error, Instruction, Isa, ItSlot, Mnemonic, Operand,
    Register, Shift, ShiftKind, Slot, encode,
};

pub(super) enum Binding {
    Direct,
    First,
    Commutative,
    Optional,
    Pair,
    OptionalPair,
}

impl ShiftKind {
    fn mnemonic(self, flags: bool) -> Mnemonic {
        use Mnemonic as M;
        [
            [M::LSL, M::LSLS],
            [M::LSR, M::LSRS],
            [M::ASR, M::ASRS],
            [M::ROR, M::RORS],
        ][self as usize][flags as usize]
    }
}

/// Assembly spelling of an instruction, including tied and implicit operands.
pub struct Preferred<'a> {
    inst: &'a Instruction,
    name: Mnemonic,
    count: usize,
    pub(super) bits: Option<BitRange>,
}

impl Instruction {
    pub fn preferred(&self) -> Preferred<'_> {
        let mut name = self.mnemonic();
        let mut count = self.code.slots().len();
        let last = self.operands().next_back();
        let mut bits = None;
        if let Some(Operand::Bits(range)) = last {
            bits = Some(range);
            count += usize::from(range.valid());
        } else if let Some(Operand::Shift(Shift::Immediate(ShiftKind::Lsl | ShiftKind::Ror, 0))) =
            last
        {
            count -= 1;
        } else if name == Mnemonic::MOV || name == Mnemonic::MOVS {
            let flags = name == Mnemonic::MOVS;
            match last {
                Some(Operand::Shift(Shift::Rrx)) => {
                    name = if flags { Mnemonic::RRXS } else { Mnemonic::RRX };
                    count -= 1;
                }
                Some(Operand::Shift(Shift::Immediate(k, _) | Shift::Register(k, _))) => {
                    name = k.mnemonic(flags)
                }
                _ => {}
            }
        } else if self.code == Code::MUL_T1 {
            count = 3;
        } else if matches!(self.code.binding(), Binding::Pair)
            && self.operand(count - 2) != Some(Register::PC.into())
        {
            count += 1;
        }
        Preferred {
            inst: self,
            name,
            count,
            bits,
        }
    }
}

impl Preferred<'_> {
    pub fn mnemonic(&self) -> Mnemonic {
        self.name
    }
    pub fn operand(&self, i: usize) -> Option<Operand> {
        if i >= self.count {
            return None;
        }
        if self.inst.code == Code::MUL_T1 && i == 2 {
            return self.inst.operand(0);
        }
        if matches!(self.inst.code.binding(), Binding::Pair)
            && self.count > self.inst.code.slots().len()
        {
            if i + 1 == self.count {
                return self.inst.operand(i - 1);
            }
            if i + 2 == self.count {
                let Operand::Register(r) = self.inst.operand(i - 1)? else {
                    unreachable!()
                };
                return Some(Register::ALL[r as usize + 1].into());
            }
        }
        if let Some(bits) = self.bits
            && bits.valid()
            && i + 2 >= self.count
        {
            return Some(Operand::Immediate(u32::from(if i + 1 == self.count {
                bits.msb - bits.lsb + 1
            } else {
                bits.lsb
            })));
        }
        let op = self.inst.operand(i)?;
        if self.name != self.inst.mnemonic() {
            match op {
                Operand::Shift(Shift::Immediate(_, v)) => {
                    return Some(Operand::Immediate(v.into()));
                }
                Operand::Shift(Shift::Register(_, r)) => return Some(r.into()),
                _ => {}
            }
        }
        Some(op)
    }
    pub fn operands(&self) -> impl ExactSizeIterator<Item = Operand> + DoubleEndedIterator + '_ {
        (0..self.count).map(|i| self.operand(i).unwrap())
    }
}

impl Code {
    fn construct(
        self,
        slot: ItSlot,
        cond: Option<Condition>,
        ops: &[Operand],
    ) -> Result<Instruction, Error> {
        let build = |args: &[Operand]| Instruction::new(self, slot, cond, args);
        let slots = self.slots();
        if let Some(Slot::Bits { .. }) = slots.last()
            && let [
                regs @ ..,
                Operand::Immediate(lsb),
                Operand::Immediate(width),
            ] = ops
            && regs.len() + 1 == slots.len()
        {
            if *lsb >= 32 || !(1..=32 - lsb).contains(width) {
                return Err(Error::Operand);
            }
            let bits = BitRange {
                lsb: *lsb as u8,
                msb: (lsb + width - 1) as u8,
            }
            .into();
            return Instruction::build(self, slot, cond, |i| regs.get(i).copied().unwrap_or(bits));
        }
        if ops.len() == slots.len() {
            return build(ops);
        }
        if !matches!(ops.last(), Some(Operand::Shift(_))) {
            let default = match slots.last() {
                Some(Slot::Shift(..) | Slot::FixedShift(ShiftKind::Lsl, _)) => Some(ShiftKind::Lsl),
                Some(Slot::Rotate(_)) => Some(ShiftKind::Ror),
                _ => None,
            };
            if let Some(kind) = default {
                let omitted =
                    matches!(self.binding(), Binding::Optional) && ops.len() + 2 == slots.len();
                if omitted || ops.len() + 1 == slots.len() {
                    return Instruction::build(self, slot, cond, |i| {
                        ops.get(i.saturating_sub(usize::from(omitted)))
                            .copied()
                            .unwrap_or(Shift::Immediate(kind, 0).into())
                    });
                }
            }
        }
        match (self.binding(), ops) {
            (Binding::OptionalPair, [prefix @ .., Operand::Register(t), mem])
                if slots.len() == prefix.len() + 3 =>
            {
                let next = Register::ALL.get(*t as usize + 1).ok_or(Error::Operand)?;
                Instruction::build(self, slot, cond, |i| match slots.len() - i {
                    1 => *mem,
                    2 => (*next).into(),
                    _ => ops[i],
                })
            }
            (
                Binding::Pair,
                [
                    prefix @ ..,
                    Operand::Register(t),
                    Operand::Register(t2),
                    mem,
                ],
            ) if slots.len() == prefix.len() + 2 && *t2 as u8 == *t as u8 + 1 => {
                Instruction::build(self, slot, cond, |i| {
                    if i == slots.len() - 1 { *mem } else { ops[i] }
                })
            }
            (Binding::First | Binding::Commutative, [d, n, m]) if d == n => build(&[*d, *m]),
            (Binding::Commutative, [d, n, m]) if d == m => build(&[*d, *n]),
            (Binding::Optional, [n, rest @ ..]) if slots.len() == ops.len() + 1 => {
                Instruction::build(self, slot, cond, |i| if i < 2 { *n } else { rest[i - 2] })
            }
            _ => Err(Error::OperandCount),
        }
    }
}

/// Selects the shortest applicable encoding at `ip` in the supplied execution slot.
pub fn assemble(
    isa: Isa,
    slot: ItSlot,
    condition: Option<Condition>,
    mnemonic: Mnemonic,
    operands: &[Operand],
    ip: u32,
) -> Result<Encoded, Error> {
    let mut error = Error::OperandCount;
    let spelling;
    let mut ops = operands;
    let mut base = mnemonic;
    if mnemonic == Mnemonic::PKHTB
        && let [.., Operand::Register(_)] = operands
    {
        let (d, n, m) = match operands {
            [d, n, m] => (*d, *n, *m),
            [d, m] => (*d, *d, *m),
            _ => return Err(Error::OperandCount),
        };
        spelling = [d, m, n];
        ops = &spelling;
        base = Mnemonic::PKHBT;
    } else if matches!(mnemonic, Mnemonic::RRX | Mnemonic::RRXS) {
        let [d, m] = operands else {
            return Err(Error::OperandCount);
        };
        spelling = [*d, *m, Shift::Rrx.into()];
        ops = &spelling;
        base = if mnemonic == Mnemonic::RRX {
            Mnemonic::MOV
        } else {
            Mnemonic::MOVS
        };
    } else if mnemonic.candidates().is_empty() {
        let flags = ShiftKind::ALL.iter().any(|k| k.mnemonic(true) == mnemonic);
        let k = ShiftKind::ALL
            .into_iter()
            .find(|k| k.mnemonic(flags) == mnemonic)
            .ok_or(Error::Operand)?;
        let (d, m, amount) = match operands {
            [d, m, n] => (*d, *m, *n),
            [d, n] => (*d, *d, *n),
            _ => return Err(Error::OperandCount),
        };
        let shift = match amount {
            Operand::Register(r) => Shift::Register(k, r),
            Operand::Immediate(n) => Shift::Immediate(k, n.try_into().map_err(|_| Error::Operand)?),
            _ => return Err(Error::Operand),
        };
        spelling = [d, m, shift.into()];
        ops = &spelling;
        base = if flags { Mnemonic::MOVS } else { Mnemonic::MOV };
    }
    for &code in base.candidates() {
        if code.isa() != isa {
            continue;
        }
        match code.construct(slot, condition, ops).and_then(|i| {
            if i.mnemonic() != base || i.unpredictable() {
                return Err(Error::Condition);
            }
            encode(&i, ip)
        }) {
            Ok(encoded) => return Ok(encoded),
            Err(Error::OperandCount) => {}
            Err(e) if !matches!(error, Error::Alignment | Error::Displacement) => error = e,
            _ => {}
        }
    }
    Err(error)
}
