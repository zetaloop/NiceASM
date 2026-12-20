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
pub(crate) enum Action {
    Load,
    Store,
    Clear,
    Return,
    #[cfg(feature = "aarch64")]
    DebugReturn,
    Broadcast,
    Signal,
    Wait,
}

impl Action {
    pub(crate) fn visit(self, optional: bool, mut emit: impl FnMut(StateAccess)) {
        use StateOperation::*;
        use StateResource::*;
        let mut visit = |resource, operation, conditional| {
            emit(StateAccess {
                resource,
                operation,
                conditional,
            });
        };
        match self {
            Action::Load => {
                visit(LocalMonitor, Set, optional);
                visit(GlobalMonitor, Set, true);
            }
            Action::Store => {
                visit(LocalMonitor, Check, optional);
                visit(GlobalMonitor, Check, true);
                visit(LocalMonitor, Clear, optional);
                visit(GlobalMonitor, Clear, true);
            }
            Action::Clear | Action::Return => {
                visit(LocalMonitor, Clear, optional);
                visit(GlobalMonitor, Clear, true);
                if self == Action::Return {
                    visit(EventRegister, Set, optional);
                }
            }
            #[cfg(feature = "aarch64")]
            Action::DebugReturn => Action::Return.visit(true, emit),
            Action::Broadcast => visit(EventRegister, Broadcast, optional),
            Action::Signal => visit(EventRegister, Set, optional),
            Action::Wait => {
                visit(EventRegister, Check, optional);
                visit(EventRegister, Clear, true);
            }
        }
    }
}
