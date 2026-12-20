/// Access types ordered before and after a data barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierAccess {
    /// Reads before, reads and writes after.
    Reads,
    /// Writes on both sides.
    Writes,
    /// Reads and writes on both sides.
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaintenanceScope {
    NonShareable,
    InnerShareable,
    OuterShareable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierKind {
    DataMemory(BarrierAccess),
    DataSynchronization {
        access: BarrierAccess,
        maintenance: Option<MaintenanceScope>,
        /// Effective nXS, including the EL2 override.
        nxs: Option<bool>,
    },
    /// Context synchronization includes instruction fetch synchronization.
    Context,
    InstructionFetch,
    Speculation,
    StoreBypassVirtual,
    StoreBypassPhysical,
    Consumption,
    Error,
    Profiling,
    Trace,
    Gcs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierCondition {
    Always,
    Conditional,
    /// On exception entry when context synchronization is disabled.
    WithoutContext,
    /// Test a bit of the logical entry extracted from this memory read.
    Transition {
        source: usize,
        bit: u8,
        requires_legal_return: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BarrierEffect {
    pub kind: BarrierKind,
    pub condition: BarrierCondition,
}

impl BarrierAccess {
    pub(crate) fn from_option(option: u32) -> Self {
        match option & 3 {
            1 => Self::Reads,
            2 => Self::Writes,
            _ => Self::All,
        }
    }
}

impl BarrierKind {
    pub(crate) fn dsb(option: u32, nxs: Option<bool>) -> Self {
        let access = BarrierAccess::from_option(option);
        let maintenance = (access == BarrierAccess::All).then_some(match option {
            7 => MaintenanceScope::NonShareable,
            11 => MaintenanceScope::InnerShareable,
            _ => MaintenanceScope::OuterShareable,
        });
        Self::DataSynchronization {
            access,
            maintenance,
            nxs,
        }
    }
}

pub(crate) fn and(a: Option<bool>, b: impl FnOnce() -> Option<bool>) -> Option<bool> {
    match a {
        Some(false) => Some(false),
        Some(true) => b(),
        None => b().filter(|v| !*v),
    }
}

pub(crate) fn or(a: Option<bool>, b: impl FnOnce() -> Option<bool>) -> Option<bool> {
    match a {
        Some(true) => Some(true),
        Some(false) => b(),
        None => b().filter(|v| *v),
    }
}

pub(crate) fn merge(mut values: impl Iterator<Item = Option<bool>>) -> Option<bool> {
    let first = values.next()??;
    values.all(|v| v == Some(first)).then_some(first)
}
