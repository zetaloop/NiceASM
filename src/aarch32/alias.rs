use super::{
    Code, Condition, Encoded, Error, Instruction, Isa, ItSlot, Mnemonic, Operand, Shift, ShiftKind,
    Slot, encode,
};

pub(super) enum Binding {
    Direct,
    First,
    Commutative,
    Optional,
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
}

impl Instruction {
    pub fn preferred(&self) -> Preferred<'_> {
        let mut name = self.mnemonic();
        let mut count = self.code.slots().len();
        let last = self.operands().next_back();
        if let Some(Operand::Shift(Shift::Immediate(ShiftKind::Lsl, 0))) = last {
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
        }
        Preferred {
            inst: self,
            name,
            count,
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
        if matches!(slots.last(), Some(Slot::Shift(..)))
            && !matches!(ops.last(), Some(Operand::Shift(_)))
        {
            let shift = Operand::Shift(Shift::Immediate(ShiftKind::Lsl, 0));
            if ops.len() + 1 == slots.len() {
                return Instruction::build(self, slot, cond, |i| {
                    ops.get(i).copied().unwrap_or(shift)
                });
            }
            if let (Binding::Optional, [n, m]) = (self.binding(), ops)
                && slots.len() == 4
            {
                return build(&[*n, *n, *m, shift]);
            }
            return Err(Error::OperandCount);
        }
        if ops.len() == slots.len() {
            return build(ops);
        }
        match (self.binding(), ops) {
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
    if matches!(mnemonic, Mnemonic::RRX | Mnemonic::RRXS) {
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
