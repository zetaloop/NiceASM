use super::{Effects, RegisterValues, cpu, generated};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateResource {
    LocalMonitor,
    /// The executing PE's global exclusive reservation.
    GlobalMonitor,
    EventRegister,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateOperation {
    Set,
    Check,
    Clear,
    /// Set the local event register and signal all other PEs.
    Broadcast,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateAccess {
    pub resource: StateResource,
    pub operation: StateOperation,
    pub conditional: bool,
}

impl StateAccess {
    /// Index of the exclusive transfer in `Effects::memory`, including a
    /// conditional store whose reservation is checked before it can write.
    pub const fn memory(self) -> Option<usize> {
        match (self.resource, self.operation) {
            (
                StateResource::LocalMonitor | StateResource::GlobalMonitor,
                StateOperation::Set | StateOperation::Check,
            ) => Some(0),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::aarch64) enum Action {
    Load,
    Store,
    Clear,
    Return,
    DebugReturn,
    Broadcast,
    Signal,
    Wait,
}

impl<V: RegisterValues, C: cpu::Target> Effects<'_, V, C> {
    /// Visits direct monitor and event operations on normal completion.
    pub fn state(&self, mut emit: impl FnMut(StateAccess)) {
        use StateOperation::*;
        use StateResource::*;
        let inst = self.instruction;
        let Some(action) = generated::state(inst.code) else {
            return;
        };
        if self
            .executing(&generated::execution(inst), &mut cpu::Inputs::default())
            .is_none()
        {
            return;
        }
        let mut visit = |resource, operation, conditional| {
            emit(StateAccess {
                resource,
                operation,
                conditional,
            });
        };
        match action {
            Action::Load => {
                visit(LocalMonitor, Set, inst.unpredictable());
                visit(GlobalMonitor, Set, true);
            }
            Action::Store => {
                let optional = inst.unpredictable();
                visit(LocalMonitor, Check, optional);
                visit(GlobalMonitor, Check, true);
                visit(LocalMonitor, Clear, optional);
                visit(GlobalMonitor, Clear, true);
            }
            Action::Clear | Action::Return | Action::DebugReturn => {
                let optional = action == Action::DebugReturn;
                visit(LocalMonitor, Clear, optional);
                visit(GlobalMonitor, Clear, true);
                if action != Action::Clear {
                    visit(EventRegister, Set, optional);
                }
            }
            Action::Broadcast => visit(EventRegister, Broadcast, false),
            Action::Signal => visit(EventRegister, Set, false),
            Action::Wait => {
                visit(EventRegister, Check, false);
                visit(EventRegister, Clear, true);
            }
        }
    }
}
