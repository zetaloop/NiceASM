use super::super::{Mnemonic, StateAccess};
use super::{Data, Effects, MemoryAccess, RegisterValues, Rule, Transfer};
use crate::arm::state::Action;

impl MemoryAccess {
    /// A successful write can invalidate overlapping reservations on shareable memory.
    pub const fn may_clear_exclusives(&self) -> bool {
        self.write.is_some()
    }
}

impl<V: RegisterValues, C: super::super::cpu::Target + ?Sized> Effects<'_, V, C> {
    /// Visits direct monitor and event operations on normal completion.
    pub fn state(&self, emit: impl FnMut(StateAccess)) {
        let inst = self.instruction;
        let action = match inst.code.mnemonic() {
            Mnemonic::CLREX => Action::Clear,
            Mnemonic::SEV => Action::Broadcast,
            Mnemonic::SEVL => Action::Signal,
            Mnemonic::WFE => Action::Wait,
            _ => match inst.code.register_rule() {
                Rule::Address(Data::Core {
                    exclusive: true,
                    load,
                    ..
                }) => {
                    if load {
                        Action::Load
                    } else {
                        Action::Store
                    }
                }
                _ if matches!(
                    inst.code.transfer(inst),
                    Some(Transfer::Saved { .. } | Transfer::Memory | Transfer::Eret)
                ) =>
                {
                    Action::Return
                }
                _ => return,
            },
        };
        let execute = self.flag_access(true).1;
        if execute != Some(false) {
            action.visit(execute.is_none() || inst.unpredictable(), emit);
        }
    }
}
