use super::ranges::{Access, Coverage, RegisterAccess, VectorLengths};
use super::{Effects, Register, RegisterInput, RegisterValues, generated::registers, input};
use crate::aarch64::{Operand, RegisterClass, Runs};

#[derive(Clone, Copy)]
pub(in crate::aarch64) enum Field {
    Fixed(Register),
    X(u8),
    Stack(u8),
    Plus(u8, u8),
}

impl Field {
    pub(in crate::aarch64) fn register(self, word: u32) -> Register {
        let (shift, offset) = match self {
            Self::Fixed(r) => return r,
            Self::X(n) | Self::Stack(n) => (n, 0),
            Self::Plus(n, offset) => (n, offset),
        };
        let number = (((word >> shift) as u8 & 31) + offset) & 31;
        if number == 31 && matches!(self, Self::Stack(_)) {
            Register::SP
        } else {
            Register {
                class: RegisterClass::X,
                number,
            }
        }
    }
}

#[derive(Default)]
pub(in crate::aarch64) enum Path {
    #[default]
    Always,
    Conditional,
    Constrained,
    Checked,
}

#[derive(Default)]
pub(in crate::aarch64) struct General {
    pub reads: &'static [(Field, u8)],
    pub writes: &'static [(Field, bool)],
    pub path: Path,
}

pub(in crate::aarch64) enum VectorTransfer {
    Load,
    Store(u32),
    Exchange(u32),
}

impl Coverage {
    pub(in crate::aarch64) fn shift(
        width: u32,
        left: bool,
        values: &impl RegisterValues,
        index: Register,
    ) -> Self {
        let range = |amount| Self::range(if left { 0 } else { amount }, width - amount);
        let Some(r) = index.root() else {
            return range(0);
        };
        match values.read(RegisterInput::Register(r)) {
            Some(n) => range(n as u32 % width),
            None => range(0).either(range(width - 1)),
        }
    }

    pub(in crate::aarch64) fn tag_mask(values: &impl RegisterValues, source: Register) -> Self {
        match values.read(RegisterInput::Register(source)) {
            Some(v) => Self::outside(64, (v >> 56) as u32 & 15, 1),
            None => Self::range(0, 64).either(Self::range(16, 48)),
        }
    }
}

impl<V: RegisterValues, C: super::cpu::Target> Effects<'_, V, C> {
    pub(super) fn vector_memory(&self) -> Option<impl Iterator<Item = RegisterAccess<Runs>>> {
        use VectorTransfer::*;
        let inst = self.instruction;
        let plan = registers::vector_memory(inst)?;
        let group = inst.operand(0)?.group();
        let second = match inst.operand(1) {
            Some(Operand::Register(r)) if r != group.first || matches!(plan, Exchange(_)) => {
                Some(r)
            }
            _ => None,
        };
        let mode = self.mode;
        let lengths = VectorLengths::current(mode.vl_bytes);
        let conditional = matches!(plan, Load) && inst.unpredictable();
        Some(
            group
                .registers()
                .chain(second)
                .enumerate()
                .flat_map(move |(i, r)| {
                    let storage = r.register.storage(mode).unwrap();
                    let write = matches!(plan, Load) || matches!(plan, Exchange(_)) && i == 1;
                    let read = if let Some(index) = r.index() {
                        let size = 8 * u32::from(r.arrangement().unwrap().element_bytes());
                        let first = size * u32::from(index);
                        if write {
                            Coverage::outside(128, first, size)
                        } else {
                            Coverage::range(first, size)
                        }
                    } else {
                        match plan {
                            Store(size) | Exchange(size) if !write => Coverage::range(0, size),
                            _ => Coverage::default(),
                        }
                    };
                    read.accesses(storage, false, lengths)
                        .chain(write.then_some(RegisterAccess {
                            storage,
                            lengths,
                            access: if conditional {
                                Access::ConditionalWrite
                            } else {
                                Access::Write
                            },
                            bits: None,
                        }))
                }),
        )
    }

    pub(super) fn general(&self) -> impl Iterator<Item = RegisterAccess<Runs>> {
        let mode = self.mode;
        let lengths = VectorLengths::current(mode.vl_bytes);
        let inst = self.instruction;
        let word = inst.fields;
        let plan = registers::general(inst.code);
        let taken = match plan.path {
            Path::Always => Some(true),
            Path::Conditional => input::condition(&self.values, inst.condition().unwrap()),
            Path::Constrained => (!inst.unpredictable()).then_some(true),
            Path::Checked => Some(!inst.unpredictable()),
        };
        let terms = plan.reads;
        let reads = terms
            .iter()
            .enumerate()
            .filter_map(move |(i, &(field, role))| {
                let reg = field.register(word);
                let storage = reg.storage(mode)?;
                if taken == Some(false) || terms[..i].iter().any(|(f, _)| f.register(word) == reg) {
                    return None;
                }
                let coverage = |id| registers::coverage(id, word, &self.values, self.cpu);
                let bits = terms[i + 1..]
                    .iter()
                    .filter(|(f, _)| f.register(word) == reg)
                    .fold(coverage(role), |bits, &(_, id)| bits.together(coverage(id)));
                Some((storage, bits.when(taken)))
            })
            .flat_map(move |(storage, bits)| bits.accesses(storage, false, lengths));
        let writes = plan.writes;
        let writes = writes
            .iter()
            .enumerate()
            .filter_map(move |(i, &(field, optional))| {
                let reg = field.register(word);
                let storage = reg.storage(mode)?;
                if taken == Some(false) || writes[..i].iter().any(|(f, _)| f.register(word) == reg)
                {
                    return None;
                }
                let definite = taken.is_some()
                    && (!optional
                        || writes[i + 1..]
                            .iter()
                            .any(|&(f, maybe)| !maybe && f.register(word) == reg));
                Some(RegisterAccess {
                    storage,
                    lengths,
                    access: if definite {
                        Access::Write
                    } else {
                        Access::ConditionalWrite
                    },
                    bits: None,
                })
            });
        reads.chain(writes)
    }
}
