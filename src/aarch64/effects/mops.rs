use super::general::Field;
use super::ranges::Control;
use super::{
    Access, Effects, FlagEffects, Register, RegisterAccess, RegisterInput, RegisterValues, Storage,
    VectorLengths, cpu,
};
use crate::aarch64::Flag;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::aarch64) enum Kind {
    Cpy,
    Cpyf,
    Set,
    Setg,
    Setgo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    Prologue,
    Main,
    Epilogue,
}

#[derive(Clone, Copy)]
pub(in crate::aarch64) struct Mops {
    pub kind: Kind,
    pub stage: Stage,
}

fn flag(values: &impl RegisterValues, flag: Flag) -> Option<bool> {
    values.read(RegisterInput::Flag(flag)).map(|n| n & 1 != 0)
}

impl Mops {
    fn count(word: u32) -> Register {
        Field::X(5).register(word)
    }

    fn controls(
        self,
        word: u32,
        values: &impl RegisterValues,
        pointers: bool,
    ) -> (FlagEffects, Option<bool>) {
        if self.stage == Stage::Prologue {
            return (FlagEffects::masks(0, 15), Some(true));
        }
        let both = self.kind == Kind::Cpy;
        let option_b = if pointers || both {
            flag(values, Flag::C)
        } else {
            None
        };
        let mut flags = FlagEffects::possible_read(if both && option_b != Some(false) {
            10
        } else {
            2
        });
        // Normal completion of an epilogue consumes the entire remainder.
        if self.stage == Stage::Epilogue
            && values
                .read(RegisterInput::Register(Self::count(word)))
                .is_some_and(|n| n != 0)
        {
            flags.conditional_read = if both && option_b.is_none() {
                Flag::N.mask()
            } else {
                0
            };
        }
        // Arm R24482 permits CPYE to change both pointers even under option A.
        let write = if both && self.stage == Stage::Epilogue && option_b != Some(true) {
            None
        } else {
            option_b
        };
        (flags, write)
    }

    pub(super) fn flags(self, word: u32, values: &impl RegisterValues) -> FlagEffects {
        self.controls(word, values, false).0
    }

    pub(super) fn registers<V: RegisterValues, C: cpu::Target>(
        self,
        e: &Effects<'_, V, C>,
        emit: &mut dyn FnMut(RegisterAccess),
    ) {
        let word = e.instruction.fields;
        let lengths = VectorLengths::current(e.mode.vl_bytes);
        let (flags, pointers) = self.controls(word, &e.values, true);
        let control = Control {
            flags,
            ..Control::default()
        };
        control
            .accesses(lengths)
            .chain(e.general())
            .map(Into::into)
            .for_each(&mut *emit);
        let mut write = |reg, access| {
            emit(RegisterAccess {
                storage: Storage::Register(reg),
                bits: None,
                lengths,
                access,
            })
        };
        write(Self::count(word), Access::Write);
        if pointers != Some(false) {
            let access = if pointers.is_some() {
                Access::Write
            } else {
                Access::ConditionalWrite
            };
            write(Field::X(0).register(word), access);
            if matches!(self.kind, Kind::Cpy | Kind::Cpyf) {
                write(Field::X(16).register(word), access);
            }
        }
    }
}
