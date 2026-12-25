use super::{
    Barrier, BitRange, Code, Condition, Encoded, Error, Instruction, Isa, ItSlot, Memory, Mnemonic,
    Operand, Register, Shift, ShiftKind, Slot, cpu, encode, generated,
    operand::{Alias, Field},
};

/// Requested encoding width. An explicit width also applies after block layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ThumbWidth {
    Narrow = 2,
    Wide = 4,
}

/// A mnemonic with an optional execution condition and width. An unqualified mnemonic
/// uses the condition of its logical IT slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Assembly {
    pub mnemonic: Mnemonic,
    pub condition: Option<Condition>,
    pub width: Option<ThumbWidth>,
}

impl Assembly {
    pub const fn with_condition(mut self, condition: Condition) -> Self {
        self.condition = Some(condition);
        self
    }

    pub const fn with_width(mut self, width: ThumbWidth) -> Self {
        self.width = Some(width);
        self
    }

    /// Resolves a mnemonic and its execution condition, before any type suffix.
    pub const fn from_name(name: &str) -> Option<Self> {
        if !name.is_ascii() {
            return None;
        }
        let (name, width) = match name.as_bytes() {
            [stem @ .., b'.', b'w' | b'W'] => (name.split_at(stem.len()).0, Some(ThumbWidth::Wide)),
            [stem @ .., b'.', b'n' | b'N'] => {
                (name.split_at(stem.len()).0, Some(ThumbWidth::Narrow))
            }
            _ => (name, None),
        };
        if let Some(mnemonic) = Mnemonic::from_name(name) {
            return Some(Self {
                mnemonic,
                condition: None,
                width,
            });
        }
        let bytes = name.as_bytes();
        if bytes.len() > Mnemonic::MAX_NAME + 2 {
            return None;
        }
        let mut end = 0;
        while end < bytes.len() && bytes[end] != b'.' {
            end += 1;
        }
        if end < 3 {
            return None;
        }
        let (stem, suffix) = name.split_at(end);
        let (base, cond) = stem.split_at(end - 2);
        let Some(condition) = Condition::from_name(cond) else {
            return None;
        };
        let mut buf = [0; Mnemonic::MAX_NAME];
        let (head, tail) = buf.split_at_mut(base.len());
        head.copy_from_slice(base.as_bytes());
        tail.split_at_mut(suffix.len())
            .0
            .copy_from_slice(suffix.as_bytes());
        let Ok(op) = core::str::from_utf8(buf.split_at(bytes.len() - 2).0) else {
            return None;
        };
        match Mnemonic::from_name(op) {
            Some(mnemonic) => Some(Self {
                mnemonic,
                condition: Some(condition),
                width,
            }),
            None => None,
        }
    }
}

impl From<Mnemonic> for Assembly {
    fn from(mnemonic: Mnemonic) -> Self {
        mnemonic.assembly()
    }
}

pub(super) type Filter<'a> = dyn FnMut(&Instruction) -> bool + 'a;

crate::macros::assembly_target!(
    /// The instruction set and optional target for a single assembly request.
    AssemblyTarget,
    Isa,
    isa
);

pub(super) fn filtered<R>(
    target: Option<&(impl cpu::Target + ?Sized)>,
    select: impl FnOnce(Option<&mut Filter<'_>>) -> R,
) -> R {
    let Some(cpu) = target else {
        return select(None);
    };
    let mut inputs = cpu::Inputs::default();
    select(Some(&mut |i| {
        i.requirements().evaluate(cpu, &mut inputs) == Some(true)
    }))
}

impl Mnemonic {
    const fn assembly(self) -> Assembly {
        Assembly {
            mnemonic: self,
            condition: None,
            width: None,
        }
    }

    pub const fn with_condition(self, condition: Condition) -> Assembly {
        self.assembly().with_condition(condition)
    }

    pub const fn with_width(self, width: ThumbWidth) -> Assembly {
        self.assembly().with_width(width)
    }
}

pub(super) enum Binding {
    Direct,
    First,
    Repeated,
    Commutative,
    Optional,
    Pair,
    OptionalPair,
    Singles,
    IntegerConversion,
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

#[derive(Clone, Copy)]
enum Arguments {
    Direct,
    Stack(u16),
    CoprocessorMemory,
    Coprocessor,
    Shift(Shift),
    Multiply,
    Repeat,
    Singles(u8),
    Pair(Register),
    Bits(BitRange),
}

/// Assembly spelling of an instruction, including tied and implicit operands.
pub struct Preferred<'a> {
    inst: &'a Instruction,
    fields: &'static [Field],
    count: u8,
    alias: Option<(Mnemonic, Arguments)>,
}

impl Instruction {
    #[inline]
    pub fn preferred(&self) -> Preferred<'_> {
        let layout = &generated::LAYOUTS[self.code.0 as usize];
        let fields = layout.fields();
        if matches!(layout.alias, Alias::Direct) {
            Preferred {
                inst: self,
                fields,
                count: fields.len() as u8,
                alias: None,
            }
        } else {
            self.alias(&layout.alias, fields)
        }
    }

    fn alias(&self, alias: &Alias, mut fields: &'static [Field]) -> Preferred<'_> {
        use Mnemonic as M;
        let mut name = self.mnemonic();
        let mut count = fields.len();
        let mut args = Arguments::Direct;
        match alias {
            Alias::CoprocessorMemory => {
                count += 2;
                args = Arguments::CoprocessorMemory;
            }
            Alias::Coprocessor => {
                count = if matches!(name, M::MRC | M::MCR) {
                    6
                } else {
                    5
                };
                args = Arguments::Coprocessor;
            }
            Alias::VectorStack if fields[0].read(self) == Register::SP.writeback() => {
                name = if name == M::VLDM { M::VPOP } else { M::VPUSH };
                fields = &fields[1..];
                count = 1;
            }
            Alias::Stack => {
                if fields[0].read(self) == Register::SP.writeback()
                    && let Operand::List(list) = fields[1].read(self)
                    && list.count_ones() > 1
                {
                    name = if name == M::LDM { M::POP } else { M::PUSH };
                    count = 1;
                    args = Arguments::Stack(list);
                }
            }
            Alias::Single => {
                if let Operand::Memory(mem) = fields[1].read(self)
                    && ((name == M::LDR && mem == Memory::post(Register::SP, 4))
                        || (name == M::STR && mem == Memory::pre(Register::SP, -4)))
                    && let Operand::Register(rt) = fields[0].read(self)
                {
                    name = if name == M::LDR { M::POP } else { M::PUSH };
                    count = 1;
                    args = Arguments::Stack(1 << rt as u8);
                }
            }
            Alias::Move if fields[1].read(self) == fields[2].read(self) => {
                name = M::VMOV;
                count = 2;
            }
            Alias::Multiply => {
                count = 3;
                args = Arguments::Multiply;
            }
            Alias::Bits => {
                let Operand::Bits(range) = fields[count - 1].read(self) else {
                    unreachable!()
                };
                count += usize::from(range.valid());
                args = Arguments::Bits(range);
            }
            Alias::Shift => {
                let Operand::Shift(shift) = fields[count - 1].read(self) else {
                    unreachable!()
                };
                let flags = name == M::MOVS;
                match shift {
                    Shift::Immediate(ShiftKind::Lsl | ShiftKind::Ror, 0) => count -= 1,
                    Shift::Rrx if flags || name == M::MOV => {
                        name = if flags { M::RRXS } else { M::RRX };
                        count -= 1;
                    }
                    Shift::Immediate(k, _) | Shift::Register(k, _) if flags || name == M::MOV => {
                        name = k.mnemonic(flags);
                        args = Arguments::Shift(shift);
                    }
                    _ => {}
                }
            }
            Alias::Repeated => {
                count = 3;
                args = Arguments::Repeat;
            }
            Alias::Singles => {
                let first = if matches!(fields[0].slot(), Slot::Vector(..)) {
                    0
                } else {
                    2
                };
                if fields[first].read(self) != Operand::Vector(super::VReg::S31) {
                    count += 1;
                    args = Arguments::Singles(first as u8);
                }
            }
            Alias::Pair => {
                if let Operand::Register(r) = fields[count - 2].read(self)
                    && r != Register::PC
                {
                    count += 1;
                    args = Arguments::Pair(Register::ALL[r as usize + 1]);
                }
            }
            _ => {}
        }
        Preferred {
            inst: self,
            fields,
            count: count as u8,
            alias: Some((name, args)),
        }
    }
}

impl Preferred<'_> {
    pub fn mnemonic(&self) -> Mnemonic {
        self.alias
            .map_or_else(|| self.inst.mnemonic(), |(name, _)| name)
    }

    pub(super) fn wide_suffix(&self) -> bool {
        // Narrow PUSH and POP require aligned accesses, unlike single-register STR and LDR.
        self.inst.code.wide_suffix()
            || matches!(self.alias, Some((_, Arguments::Stack(list))) if list.is_power_of_two())
                && self.inst.code.form().encoding == super::Encoding::Wide
    }

    pub(super) fn invalid_bits(&self) -> bool {
        matches!(self.alias, Some((_, Arguments::Bits(bits))) if !bits.valid())
    }

    #[inline]
    pub fn operand(&self, index: usize) -> Option<Operand> {
        let count = usize::from(self.count);
        if index >= count {
            return None;
        }
        match self.alias {
            None | Some((_, Arguments::Direct)) => Some(self.fields[index].read(self.inst)),
            Some((_, args)) => self.transformed(index, args),
        }
    }

    fn transformed(&self, i: usize, args: Arguments) -> Option<Operand> {
        let count = usize::from(self.count);
        let read = |i: usize| self.fields[i].read(self.inst);
        Some(match args {
            Arguments::Stack(list) => Operand::List(list),
            Arguments::CoprocessorMemory => match i {
                0 => Operand::Coprocessor(14),
                1 => Operand::CpRegister(5),
                _ => read(i - 2),
            },
            Arguments::Coprocessor => self.inst.coprocessor_operand(i),
            Arguments::Multiply => read(if i == 2 { 0 } else { i }),
            Arguments::Repeat => read(i.saturating_sub(1)),
            Arguments::Singles(first) => {
                let first = usize::from(first);
                if i == first + 1 {
                    let Operand::Vector(reg) = read(first) else {
                        unreachable!()
                    };
                    reg.next_single()?.into()
                } else {
                    read(i - usize::from(i > first + 1))
                }
            }
            Arguments::Pair(second) if i + 2 == count => second.into(),
            Arguments::Pair(_) => read(i - usize::from(i + 1 == count)),
            Arguments::Bits(bits) if bits.valid() && i + 2 >= count => {
                Operand::from(if i + 1 == count {
                    bits.msb - bits.lsb + 1
                } else {
                    bits.lsb
                })
            }
            Arguments::Shift(Shift::Immediate(_, n)) if i + 1 == count => n.into(),
            Arguments::Shift(Shift::Register(_, r)) if i + 1 == count => r.into(),
            _ => read(i),
        })
    }

    pub fn operands(&self) -> impl ExactSizeIterator<Item = Operand> + DoubleEndedIterator + '_ {
        (0..usize::from(self.count)).map(|i| self.operand(i).unwrap())
    }
}

impl Code {
    fn construct(self, slot: ItSlot, ops: &[Operand], pc: u32) -> Result<Instruction, Error> {
        let build = |args: &[Operand]| Instruction::from_operands(self, slot, args);
        let slots = self.fields();
        let last = slots.last().map(Field::slot);
        if let [
            prefix @ ..,
            Operand::Immediate(byte),
            Operand::Immediate(rotation),
        ] = ops
            && prefix.len() + 1 == slots.len()
            && matches!(self.expansion(), Some(super::Expansion::Arm))
            && matches!(last, Some(Slot::Modified))
        {
            let n = rotation.value();
            if byte.value() > 255 || n > 30 || n & 1 != 0 {
                return Err(Error::Operand);
            }
            let value = (byte.value() as u32).rotate_right(n as u32);
            let op = if n != 0 && value <= 255 {
                Operand::RotatedImmediate(value as u8)
            } else {
                value.into()
            };
            return Instruction::build(self, slot, |i| prefix.get(i).copied().unwrap_or(op));
        }
        if let [
            Operand::Coprocessor(cp),
            Operand::Immediate(opc1),
            rt,
            rest @ ..,
        ] = ops
        {
            use Operand::{CpRegister, Immediate};
            let opcode = |v| u8::try_from(v).map_err(|_| Error::Operand);
            let opc1 = opcode(opc1.value())?;
            match (self.mnemonic(), rest) {
                (
                    m @ (Mnemonic::MRC | Mnemonic::MCR),
                    [CpRegister(n), CpRegister(r), tail @ ..],
                ) => {
                    let opc2 = match tail {
                        [] => 0,
                        [Immediate(v)] => opcode(v.value())?,
                        _ => return Err(Error::Operand),
                    };
                    let sys = super::SysReg::new(*cp, opc1, *n, *r, opc2)
                        .ok_or(Error::Operand)?
                        .into();
                    return if m == Mnemonic::MRC {
                        build(&[*rt, sys])
                    } else {
                        build(&[sys, *rt])
                    };
                }
                (m @ (Mnemonic::MRRC | Mnemonic::MCRR), [rt2, CpRegister(r)]) => {
                    let sys = super::SysReg::pair(*cp, opc1, *r)
                        .ok_or(Error::Operand)?
                        .into();
                    return if m == Mnemonic::MRRC {
                        build(&[*rt, *rt2, sys])
                    } else {
                        build(&[sys, *rt, *rt2])
                    };
                }
                _ => return Err(Error::Operand),
            }
        }
        if let Some(Slot::Bits { .. }) = last
            && let [
                regs @ ..,
                Operand::Immediate(lsb),
                Operand::Immediate(width),
            ] = ops
            && regs.len() + 1 == slots.len()
        {
            let (lsb, width) = (lsb.value(), width.value());
            if lsb >= 32 || !(1..=32 - lsb).contains(&width) {
                return Err(Error::Operand);
            }
            let bits = BitRange {
                lsb: lsb as u8,
                msb: (lsb + width - 1) as u8,
            }
            .into();
            return Instruction::build(self, slot, |i| regs.get(i).copied().unwrap_or(bits));
        }
        if ops.len() == slots.len() {
            let inst = Instruction::build(self, slot, |i| {
                if matches!(
                    (slots[i].slot(), ops[i]),
                    (Slot::Address, Operand::Register(Register::PC))
                ) && matches!(self.slot(1), Some(Slot::Vectors { .. }))
                {
                    return Operand::Address(pc);
                }
                if let (
                    Slot::Address,
                    Operand::Memory(Memory {
                        base: Register::PC,
                        offset: super::Offset::Immediate(delta),
                        writeback: super::Writeback::None,
                        alignment: 0,
                    }),
                ) = (slots[i].slot(), ops[i])
                    && let Some(rule) = self.relative()
                    && !rule.is_branch()
                    && self.mnemonic() != Mnemonic::ADR
                {
                    return Operand::Address(rule.base(pc).wrapping_add_signed(delta));
                }
                ops[i]
            })?;
            inst.check_base(ops.first().copied())?;
            return Ok(inst);
        }
        if !matches!(ops.last(), Some(Operand::Shift(_))) {
            let default = match last {
                Some(Slot::Shift(..) | Slot::FixedShift(ShiftKind::Lsl, _)) => Some(ShiftKind::Lsl),
                Some(Slot::Rotate(_)) => Some(ShiftKind::Ror),
                _ => None,
            };
            if let Some(kind) = default {
                let omitted =
                    matches!(self.binding(), Binding::Optional) && ops.len() + 2 == slots.len();
                if omitted || ops.len() + 1 == slots.len() {
                    return Instruction::build(self, slot, |i| {
                        ops.get(i.saturating_sub(usize::from(omitted)))
                            .copied()
                            .unwrap_or(Shift::Immediate(kind, 0).into())
                    });
                }
            }
        }
        match (self.binding(), ops) {
            (Binding::IntegerConversion, [d, m, Operand::Immediate(n)]) if n.value() == 0 => {
                build(&[*d, *m])
            }
            (Binding::Singles, [Operand::Vector(a), Operand::Vector(b), t, u])
                if a.next_single() == Some(*b) =>
            {
                build(&[(*a).into(), *t, *u])
            }
            (Binding::Singles, [t, u, Operand::Vector(a), Operand::Vector(b)])
                if a.next_single() == Some(*b) =>
            {
                build(&[*t, *u, (*a).into()])
            }
            (Binding::OptionalPair, [prefix @ .., Operand::Register(t), mem])
                if slots.len() == prefix.len() + 3 =>
            {
                let next = Register::ALL.get(*t as usize + 1).ok_or(Error::Operand)?;
                Instruction::build(self, slot, |i| match slots.len() - i {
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
                Instruction::build(
                    self,
                    slot,
                    |i| {
                        if i == slots.len() - 1 { *mem } else { ops[i] }
                    },
                )
            }
            (Binding::First | Binding::Commutative | Binding::Repeated, [d, n, m]) if d == n => {
                build(&[*d, *m])
            }
            (Binding::Commutative, [d, n, m]) if d == m => build(&[*d, *n]),
            (Binding::Optional, [n, rest @ ..]) if slots.len() == ops.len() + 1 => {
                Instruction::build(self, slot, |i| if i < 2 { *n } else { rest[i - 2] })
            }
            _ => Err(Error::OperandCount),
        }
    }
}

impl Instruction {
    /// Selects an instruction at `ip`. The address determines which branches are in range and how PC-relative offsets translate to absolute targets.
    pub fn assemble(
        target: impl AssemblyTarget,
        slot: ItSlot,
        mnemonic: impl Into<Assembly>,
        operands: &[Operand],
        ip: u32,
    ) -> Result<Self, Error> {
        Ok(assemble_at(target, slot, mnemonic, operands, ip)?.0)
    }
}

/// Selects the shortest applicable encoding at `ip`. Use [`Mnemonic::with_condition`] to specify an execution condition.
pub fn assemble(
    target: impl AssemblyTarget,
    slot: ItSlot,
    mnemonic: impl Into<Assembly>,
    operands: &[Operand],
    ip: u32,
) -> Result<Encoded, Error> {
    Ok(assemble_at(target, slot, mnemonic, operands, ip)?.1)
}

fn assemble_at(
    target: impl AssemblyTarget,
    slot: ItSlot,
    mnemonic: impl Into<Assembly>,
    operands: &[Operand],
    ip: u32,
) -> Result<(Instruction, Encoded), Error> {
    let isa = target.isa();
    let request = mnemonic.into();
    filtered(target.cpu(), |filter| {
        select(isa, slot, request, operands, isa.pc(ip), filter, |inst| {
            if inst.bx_pc() && inst.branch_at(ip).is_none() {
                return Err(Error::Condition);
            }
            Ok((inst, encode(&inst, ip)?))
        })
    })
}

impl Error {
    // Report the candidate that got furthest through construction and placement.
    fn progress(self) -> u8 {
        match self {
            Self::OperandCount => 0,
            Self::Operand => 1,
            Self::Condition => 2,
            Self::Alignment => 3,
            Self::Displacement => 4,
            Self::UnsupportedTarget => 5,
            _ => unreachable!(),
        }
    }
}

pub(super) fn select<T>(
    isa: Isa,
    slot: ItSlot,
    request: Assembly,
    operands: &[Operand],
    pc: u32,
    mut filter: Option<&mut Filter<'_>>,
    finish: impl Fn(Instruction) -> Result<T, Error>,
) -> Result<T, Error> {
    let Assembly {
        condition,
        mnemonic,
        width,
    } = request;
    let mut error = Error::OperandCount;
    let mut select = |base: Mnemonic, ops: &[Operand]| {
        for &code in base.candidates(isa) {
            if width.is_some_and(|w| w as usize != code.byte_len()) {
                if error == Error::OperandCount {
                    error = Error::Operand;
                }
                continue;
            }
            if base == Mnemonic::ADR
                && matches!(mnemonic, Mnemonic::ADD | Mnemonic::SUB)
                && matches!(
                    code.relative().unwrap().kind,
                    super::OffsetKind::Sub | super::OffsetKind::SubRotated
                ) != (mnemonic == Mnemonic::SUB)
            {
                continue;
            }
            match code.construct(slot, ops, pc).and_then(|inst| {
                if inst.invalid_operands() {
                    return Err(Error::Operand);
                }
                let inst = inst.with_condition(condition)?;
                if inst.mnemonic() != base || code.execution_constraint(&inst) {
                    return Err(Error::Condition);
                }
                let value = finish(inst)?;
                if filter.as_mut().is_some_and(|allow| !allow(&inst)) {
                    return Err(Error::UnsupportedTarget);
                }
                Ok(value)
            }) {
                Ok(result) => return Ok(result),
                Err(e) if e.progress() > error.progress() => error = e,
                Err(_) => (),
            }
        }
        Err(error)
    };
    let spelling;
    let mut ops = operands;
    let mut base = mnemonic;
    if matches!(mnemonic, Mnemonic::ADD | Mnemonic::SUB)
        && let [d, Operand::Register(Register::PC), Operand::Immediate(n)] = operands
    {
        let delta = n.sized(32)? as u32;
        let subtract = mnemonic == Mnemonic::SUB;
        let pc = pc & !3;
        let target = if subtract {
            pc.wrapping_sub(delta)
        } else {
            pc.wrapping_add(delta)
        };
        let args = [*d, Operand::Address(target)];
        return select(Mnemonic::ADR, &args);
    }
    if matches!(mnemonic, Mnemonic::VPUSH | Mnemonic::VPOP) {
        let [list] = operands else {
            return Err(Error::OperandCount);
        };
        let op = if mnemonic == Mnemonic::VPOP {
            Mnemonic::VLDM
        } else {
            Mnemonic::VSTMDB
        };
        return select(op, &[Register::SP.writeback(), *list]);
    }
    if let Some((op, width)) = mnemonic.complement() {
        let (d, imm) = match operands {
            [d, Operand::Immediate(v)] => (*d, *v),
            [d, n, Operand::Immediate(v)] if d == n => (*d, *v),
            _ => return Err(Error::Operand),
        };
        let inverted = imm.sized(width)? ^ (u64::MAX >> (64 - width));
        return select(op, &[d, inverted.into()]);
    }
    if matches!(
        mnemonic,
        Mnemonic::VEXT_16 | Mnemonic::VEXT_32 | Mnemonic::VEXT_64
    ) {
        let (d, n, m, imm) = match operands {
            [d, n, m, Operand::Immediate(v)] => (*d, *n, *m, *v),
            [d, m, Operand::Immediate(v)] => (*d, *d, *m, *v),
            _ => return Err(Error::Operand),
        };
        let bytes = match mnemonic {
            Mnemonic::VEXT_16 => 2,
            Mnemonic::VEXT_32 => 4,
            _ if matches!(d,Operand::Vector(r) if r.bits()==128) => 8,
            _ => return Err(Error::Operand),
        };
        let offset = imm.value().checked_mul(bytes).ok_or(Error::Operand)?;
        return select(Mnemonic::VEXT_8, &[d, n, m, offset.into()]);
    }
    if let [d, m, Operand::Immediate(n)] = operands
        && let Some(alias) = mnemonic.shift_alias(n.value())
    {
        base = alias;
        if alias == Mnemonic::VORR {
            spelling = [*d, *m, *m];
            ops = &spelling;
        } else if n.value() == 0 {
            ops = &operands[..2];
        }
    } else if let Some(reverse) = mnemonic.reversed_comparison()
        && matches!(operands.last(), Some(Operand::Vector(_)))
    {
        spelling = match operands {
            [d, n, m] => [*d, *m, *n],
            [d, m] => [*d, *m, *d],
            _ => return Err(Error::OperandCount),
        };
        ops = &spelling;
        base = reverse;
    } else if matches!(mnemonic, Mnemonic::VZIP_32 | Mnemonic::VUZP_32)
        && matches!(operands.first(),Some(Operand::Vector(d)) if d.bits()==64)
    {
        base = Mnemonic::VTRN_32;
    } else if mnemonic == Mnemonic::VMOV
        && matches!(
            operands,
            [Operand::Lane(..), Operand::Register(_)] | [Operand::Register(_), Operand::Lane(..)]
        )
    {
        base = Mnemonic::VMOV_32;
    } else if mnemonic == Mnemonic::VMOV
        && matches!(operands, [Operand::Vector(d), Operand::Vector(_)] if d.bits() == 32)
    {
        base = Mnemonic::VMOV_F32;
    } else if mnemonic == Mnemonic::VMOV
        && let [d @ Operand::Vector(_), m @ Operand::Vector(_)] = operands
    {
        spelling = [*d, *m, *m];
        ops = &spelling;
        base = Mnemonic::VORR;
    } else if matches!(mnemonic, Mnemonic::LDC | Mnemonic::STC)
        && let [Operand::Coprocessor(14), Operand::CpRegister(5), rest @ ..] = ops
    {
        ops = rest;
    } else if operands.is_empty()
        && matches!(mnemonic, Mnemonic::DSB | Mnemonic::DMB | Mnemonic::ISB)
    {
        ops = &[Operand::Barrier(Barrier::SY)];
    } else if mnemonic == Mnemonic::DSB
        && let [Operand::Immediate(n)] = operands
        && matches!(n.value(), 0 | 4)
    {
        base = if n.value() == 0 {
            Mnemonic::SSBB
        } else {
            Mnemonic::PSSBB
        };
        ops = &[];
    } else if isa == Isa::T32
        && mnemonic == Mnemonic::SUBS
        && matches!(
            operands,
            [
                Operand::Register(Register::PC),
                Operand::Register(Register::LR),
                Operand::Immediate(n)
            ] if n.value()==0
        )
    {
        base = Mnemonic::ERET;
        ops = &[];
    } else if mnemonic == Mnemonic::PKHTB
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
    } else if mnemonic.alias_only() {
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
            Operand::Immediate(n) => {
                Shift::Immediate(k, n.value().try_into().map_err(|_| Error::Operand)?)
            }
            _ => return Err(Error::Operand),
        };
        spelling = [d, m, shift.into()];
        ops = &spelling;
        base = if flags { Mnemonic::MOVS } else { Mnemonic::MOV };
    }
    if let Ok(result) = select(base, ops) {
        return Ok(result);
    }
    use Mnemonic as M;
    if let [d @ Operand::Vector(_), Operand::Immediate(imm)] = operands {
        let moves = [
            (M::VMOV_I8, 8),
            (M::VMOV_I16, 16),
            (M::VMOV_I32, 32),
            (M::VMOV_I64, 64),
        ];
        if let Some((_, width)) = moves.into_iter().find(|&(op, _)| op == mnemonic) {
            // A different element width is equivalent only if it fills the entire D register identically.
            let repeat = |v, bits| v * (u64::MAX / (u64::MAX >> (64 - bits)));
            let pattern = repeat(imm.sized(width)?, width);
            for (op, bits) in moves {
                let element = pattern & (u64::MAX >> (64 - bits));
                if op != mnemonic
                    && repeat(element, bits) == pattern
                    && let Ok(bytes) = select(op, &[*d, element.into()])
                {
                    return Ok(bytes);
                }
            }
        }
    }
    let (multiple, rn, mask) = match (mnemonic, operands) {
        (M::PUSH, [Operand::List(m)]) => (M::STMDB, Register::SP.writeback(), *m),
        (M::POP, [Operand::List(m)]) => (M::LDM, Register::SP.writeback(), *m),
        (M::LDM | M::LDMDB | M::STM | M::STMDB, [rn, Operand::List(m)])
            if isa == Isa::T32 && m.is_power_of_two() =>
        {
            (mnemonic, *rn, *m)
        }
        _ => return Err(error),
    };
    if !mask.is_power_of_two() {
        return select(multiple, &[rn, Operand::List(mask)]);
    }
    // A wide Thumb multiple transfer requires at least two registers.
    let db = matches!(multiple, M::LDMDB | M::STMDB);
    let base = match rn {
        Operand::Register(r) | Operand::Writeback(r) if r != Register::PC => r,
        _ => return Err(Error::Operand),
    };
    let mem = match (db, rn == base.writeback()) {
        (false, false) => Memory::new(base, 0),
        (false, true) => Memory::post(base, 4),
        (true, false) => Memory::new(base, -4),
        (true, true) => Memory::pre(base, -4),
    };
    let op = if matches!(multiple, M::LDM | M::LDMDB) {
        M::LDR
    } else {
        M::STR
    };
    let reg = Register::ALL[mask.trailing_zeros() as usize];
    select(op, &[reg.into(), mem.into()])
}
