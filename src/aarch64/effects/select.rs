use super::predicate::{CounterLanes, MIN_PL, Predicate};
use super::ranges::{Access, RegisterAccess, Selection, VectorLengths};
use super::{RegisterValues, Storage, generated::registers::LENGTHS, input};
use crate::aarch64::{
    Arrangement, Condition, Environment, Operand, Predication, RegList, Register, RegisterClass,
    Runs, SysReg,
};

#[derive(Clone, Copy)]
enum Control {
    Flags(Condition),
    Predicate(Register, Arrangement),
    Counter(Register),
}

#[derive(Clone, Copy)]
pub(in crate::aarch64) struct Choice {
    dest: RegList,
    left: Option<RegList>,
    right: Option<RegList>,
    control: Control,
    accumulate: bool,
}

impl Choice {
    pub(in crate::aarch64) fn new(
        dest: Operand,
        left: Operand,
        right: Operand,
        control: Operand,
    ) -> Self {
        let dest = dest.group();
        let control = match control {
            Operand::Condition(c) => Control::Flags(c),
            Operand::Register(r) if r.register.class() == RegisterClass::PN => {
                Control::Counter(r.register.root().unwrap())
            }
            Operand::Register(r) => {
                Control::Predicate(r.register, dest.first.arrangement().unwrap())
            }
            _ => unreachable!(),
        };
        Self {
            dest,
            left: Some(left.group()),
            right: Some(right.group()),
            control,
            accumulate: false,
        }
    }

    pub(in crate::aarch64) fn copy(
        dest: Operand,
        control: Operand,
        source: Option<Operand>,
        accumulate: bool,
    ) -> Self {
        let Operand::Register(p) = control else {
            unreachable!()
        };
        let dest = dest.group();
        Self {
            dest,
            control: Control::Predicate(p.register, dest.first.arrangement().unwrap()),
            left: source.map(Operand::group),
            right: (p.predication() == Some(Predication::Merge)).then_some(dest),
            accumulate,
        }
    }

    fn broadcast(self) -> Option<Register> {
        self.left
            .map(|g| g.first.register)
            .filter(|r| !matches!(r.class(), RegisterClass::P | RegisterClass::Z))
    }

    fn tied_low(self) -> bool {
        self.broadcast()
            .zip(self.right)
            .is_some_and(|(r, g)| r.root() == g.first.register.root())
    }

    pub(super) fn registers(
        self,
        env: Environment,
        values: &impl RegisterValues,
        mut emit: impl FnMut(RegisterAccess),
    ) {
        use Access::*;
        let same = self.left == self.right;
        let vl = env.vl_bytes;
        let lengths = VectorLengths::current(vl);
        let slice = |first, size| {
            Some(Selection::Fixed(Runs {
                first,
                size,
                count: 1,
                stride: 0,
            }))
        };
        let role = |storage, access, bits, lengths| RegisterAccess {
            storage,
            access,
            bits,
            lengths,
        };
        let step = self
            .dest
            .first
            .arrangement()
            .map_or(0, |e| u32::from(e.element_bytes()));
        let mut result = None;
        let mut pred = None;
        let tied = self.tied_low();
        match self.control {
            Control::Flags(c) => {
                if !same {
                    result = input::condition(values, c);
                }
                for bits in Runs::from_mask(c.flags_read().into()) {
                    emit(role(
                        Storage::System(SysReg::NZCV),
                        Read,
                        Some(Selection::Fixed(bits)),
                        lengths,
                    ));
                }
            }
            _ if vl.is_some_and(|n| !LENGTHS.contains(&n)) => return,
            Control::Predicate(p, _) => {
                if !same {
                    let mask = Predicate::mask(
                        values,
                        p,
                        vl.unwrap_or(MIN_PL),
                        step,
                        if tied { step } else { 0 },
                    );
                    pred = (vl.is_some() || mask.has_values()).then_some(mask);
                }
                emit(role(
                    Storage::Register(p),
                    Read,
                    Predicate::governing(vl, step),
                    lengths,
                ));
            }
            Control::Counter(p) => {
                pred = Some(Predicate::counter(values, p, vl, !same));
                for i in 0..3 {
                    if let Some(term) = Predicate::counter_read(p, pred.as_ref(), vl, i) {
                        emit(term);
                    }
                }
            }
        }
        for (left, group) in [(true, self.left), (false, self.right)] {
            let Some(group) = group else { continue };
            if same && !left || result.is_some_and(|v| v != left) {
                continue;
            }
            for (member, operand) in group.registers().enumerate() {
                let reg = operand.register;
                let Some(storage) = reg.storage(env) else {
                    continue;
                };
                if let Control::Flags(_) = self.control {
                    let size = match reg.class() {
                        RegisterClass::H => 16,
                        RegisterClass::W | RegisterClass::S => 32,
                        RegisterClass::X | RegisterClass::D => 64,
                        _ => unreachable!(),
                    };
                    let access = if same || result.is_some() {
                        Read
                    } else {
                        ConditionalRead
                    };
                    emit(role(storage, access, slice(0, size), lengths));
                    continue;
                }
                if matches!(self.control,Control::Predicate(p,Arrangement::B) if storage==Storage::Register(p))
                {
                    continue;
                }
                if left && self.broadcast().is_some() {
                    let active = pred
                        .as_ref()
                        .and_then(|p| p.any(vl.unwrap_or(MIN_PL), step));
                    let (access, ls) = match active {
                        _ if tied => (Read, lengths),
                        Some(true) => (Read, lengths),
                        None => (ConditionalRead, lengths),
                        Some(false) if vl.is_none() => {
                            (ConditionalRead, VectorLengths::above(MIN_PL))
                        }
                        Some(false) => continue,
                    };
                    emit(role(storage, access, slice(0, step * 8), ls));
                } else if same || self.accumulate && !left {
                    emit(role(storage, Read, None, lengths));
                } else if let Some(p) = &pred {
                    if vl.is_none() && matches!(self.control, Control::Counter(_)) {
                        let mut lanes = CounterLanes::default();
                        while let Some((ls, access, bits)) = lanes.next(p, member as u8, step, left)
                        {
                            emit(role(storage, access, Some(Selection::Fixed(bits)), ls));
                        }
                        continue;
                    }
                    let is_p = reg.class() == RegisterClass::P;
                    let unit = if is_p { 1 } else { step * 8 };
                    let mut first = u32::from(tied && !left);
                    while let Some((certain, bits)) =
                        p.selected(vl.unwrap_or(MIN_PL), member as u8, step, unit, left, first)
                    {
                        first = (bits.first + (bits.count - 1) * bits.stride + bits.size) / unit;
                        let access = if certain { Read } else { ConditionalRead };
                        emit(role(storage, access, Some(Selection::Fixed(bits)), lengths));
                    }
                    if vl.is_none() {
                        let tail = if is_p {
                            Selection::PredicateBits {
                                first: MIN_PL,
                                stride: 1,
                            }
                        } else {
                            Selection::VectorTail { first: MIN_PL * 8 }
                        };
                        emit(role(
                            storage,
                            ConditionalRead,
                            Some(tail),
                            VectorLengths::above(MIN_PL),
                        ));
                    }
                } else {
                    let bits = (tied && !left).then_some(Selection::VectorTail { first: step * 8 });
                    emit(role(storage, ConditionalRead, bits, lengths));
                }
            }
        }
        for op in self.dest.registers() {
            if let Some(storage) = op.register.storage(env) {
                emit(role(storage, Write, None, lengths))
            }
        }
    }
}
