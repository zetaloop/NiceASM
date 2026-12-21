use super::{
    Access, Environment, ExceptionLevel, MemoryAccess, MemoryAddress, MemoryDirection,
    MemoryOperation, MemoryOrder, MemoryRange, RegisterAccess, Selection, Storage, SysReg,
    VectorLengths, general::Field, generated::registers::BANKS,
};
use crate::aarch64::{Runs, SysOp};

#[derive(Clone, Copy)]
pub(in crate::aarch64) enum Gcs {
    Call,
    Return,
    Push,
    Pop,
    PushException,
    PopException,
    CheckException,
    SwitchIn,
    SwitchOut,
}

pub(super) fn pointer(el: ExceptionLevel) -> SysReg {
    [
        SysReg::GCSPR_EL0,
        SysReg::GCSPR_EL1,
        SysReg::GCSPR_EL2,
        SysReg::GCSPR_EL3,
    ][el as usize]
}

impl Gcs {
    pub(in crate::aarch64) fn system(op: SysOp) -> Option<Self> {
        Some(match op {
            SysOp::GCSPUSHM => Self::Push,
            SysOp::GCSPOPM => Self::Pop,
            SysOp::GCSPUSHX => Self::PushException,
            SysOp::GCSPOPX => Self::PopException,
            SysOp::GCSPOPCX => Self::CheckException,
            SysOp::GCSSS1 => Self::SwitchIn,
            SysOp::GCSSS2 => Self::SwitchOut,
            _ => return None,
        })
    }

    fn exception(self) -> bool {
        matches!(
            self,
            Self::PushException | Self::PopException | Self::CheckException
        )
    }

    fn active(self, env: Environment) -> bool {
        env.gcs != Some(false) && !(self.exception() && env.el == Some(ExceptionLevel::EL0))
    }

    pub(super) fn registers(self, env: Environment, emit: &mut dyn FnMut(RegisterAccess)) -> bool {
        if !self.active(env) {
            return false;
        }
        let lengths = VectorLengths::current(env.vl_bytes);
        let definite = env.gcs == Some(true) && env.el.is_some();
        let read = if definite {
            Access::Read
        } else {
            Access::ConditionalRead
        };
        let write = if definite {
            Access::Write
        } else {
            Access::ConditionalWrite
        };
        use ExceptionLevel::*;
        for el in [EL0, EL1, EL2, EL3] {
            if env.el.is_some_and(|level| level != el) || el == EL0 && self.exception() {
                continue;
            }
            for access in [read, write] {
                emit(RegisterAccess {
                    storage: Storage::System(pointer(el)),
                    access,
                    lengths,
                    bits: Some(Selection::Fixed(Runs {
                        first: 3,
                        size: 61,
                        stride: 0,
                        count: 1,
                    })),
                });
            }
            if matches!(self, Self::PushException | Self::CheckException) {
                let [link, saved, ..] = BANKS[el as usize - 1];
                for reg in [link, saved] {
                    emit(RegisterAccess {
                        storage: Storage::System(reg),
                        access: read,
                        bits: None,
                        lengths,
                    });
                }
            }
        }
        true
    }

    pub(super) fn memory(self, word: u32, env: Environment, emit: &mut dyn FnMut(MemoryAccess)) {
        if !self.active(env) {
            return;
        }
        let direction = MemoryDirection {
            order: MemoryOrder::Relaxed,
            conditional: env.gcs.is_none(),
        };
        let mut access = MemoryAccess {
            address: MemoryAddress::Gcs {
                el: env.el,
                offset: 0,
            },
            range: MemoryRange::single(8),
            operation: MemoryOperation::Gcs,
            atomic_to_zero: false,
            lengths: VectorLengths::current(env.vl_bytes),
            read: Some(direction),
            write: None,
        };
        if matches!(self, Self::SwitchIn) {
            access.address = MemoryAddress::Base(Field::X(0).register(word).into());
            access.operation = MemoryOperation::GcsAtomic;
            access.write = Some(direction);
        } else if matches!(self, Self::SwitchOut) {
            emit(access);
            access.address = MemoryAddress::GcsCap { source: 0 };
            access.read = None;
            access.write = Some(direction);
        } else {
            let entries = if self.exception() { 4 } else { 1 };
            access.range = MemoryRange::contiguous(8, 1, entries);
            if matches!(self, Self::Call | Self::Push | Self::PushException) {
                access.address = MemoryAddress::Gcs {
                    el: env.el,
                    offset: -8 * (entries as i8),
                };
                access.read = None;
                access.write = Some(direction);
            }
        }
        emit(access)
    }
}
