/// The control operation specified by an instruction, excluding incidental faults and asynchronous events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Flow {
    pub kind: FlowKind,
    /// Whether a condition guards the control operation, even when its outcome is known.
    /// Predicated data operations are still unconditional [`FlowKind::Next`].
    pub conditional: bool,
}

impl Flow {
    /// An ordinary procedure call, direct or indirect.
    pub const fn is_call(self) -> bool {
        matches!(self.kind, FlowKind::DirectCall | FlowKind::IndirectCall)
    }

    pub const fn is_jump(self) -> bool {
        matches!(self.kind, FlowKind::DirectJump | FlowKind::IndirectJump)
    }
}

/// Direct and indirect describe the transfer mechanism. An indirect transfer can have a statically known destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlowKind {
    /// An invalid instruction sentinel.
    Invalid,
    Next,
    DirectJump,
    IndirectJump,
    DirectCall,
    IndirectCall,
    /// An explicit subroutine return.
    Return,
    /// Entry to a system or hypervisor service.
    SystemCall,
    SystemReturn,
    /// A software interrupt.
    Interrupt,
    /// An explicit exception, including conditional faults and permanently undefined instructions.
    Exception,
    ExceptionReturn,
    /// The encoded target is the fallback address on abort.
    TransactionBegin,
    TransactionEnd,
    TransactionAbort,
    /// A transfer to another execution context, possibly selected by a register.
    ContextSwitch,
    DebugStateChange,
    Halt,
}
