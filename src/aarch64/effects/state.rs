use super::{Effects, RegisterValues, cpu, generated};

pub(in crate::aarch64) use crate::arm::state::Action;
pub use crate::arm::state::{StateAccess, StateOperation, StateResource};

impl<V: RegisterValues, C: cpu::Target + ?Sized> Effects<'_, V, C> {
    /// Visits direct monitor and event operations on normal completion.
    pub fn state(&self, emit: impl FnMut(StateAccess)) {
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
        let optional = matches!(action, Action::Load | Action::Store) && inst.unpredictable();
        action.visit(optional, emit);
    }
}
