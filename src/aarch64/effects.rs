pub(super) mod barrier;
pub(super) mod float;
pub(super) mod gcs;
pub(super) mod general;
pub(super) mod input;
pub(super) mod lanes;
pub(super) mod lookup;
pub(super) mod matrix;
pub(super) mod memory;
pub(super) mod mops;
pub(super) mod predicate;
pub(super) mod ranges;
pub(super) mod rcw;
pub(super) mod select;
pub(super) mod simd;
pub(super) mod stack;
pub(super) mod state;
pub(super) mod system;
pub(super) mod transition;

use super::{Feature, Instruction, Register, SysReg, cpu, generated};
pub use barrier::{BarrierAccess, BarrierCondition, BarrierEffect, BarrierKind, MaintenanceScope};
pub use input::{RegisterInput, RegisterValues, Snapshot};
pub use memory::{
    BlockSize, MemoryAccess, MemoryAddress, MemoryDirection, MemoryOperation, MemoryOrder,
    MemoryRange, VectorUnit,
};
pub use mops::{MopsCursor, MopsProgress, MopsRegion, MopsStage};
pub use ranges::{Access, RegisterAccess, Selection, VectorLengths};
pub use state::{StateAccess, StateOperation, StateResource};
pub use transition::{TransitionEntry, TransitionTable, TransitionTarget};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExceptionLevel {
    EL0,
    EL1,
    EL2,
    EL3,
}

/// Known execution state for resolving architectural register accesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Environment {
    pub el: Option<ExceptionLevel>,
    pub spsel: Option<bool>,
    /// Effective host state of EL2 (ELIsInHost(EL2)).
    pub el2_host: Option<bool>,
    /// Effective `HCR_EL2.[NV2, NV1, NV]` in bits 2:0.
    pub nvx: Option<u8>,
    /// Effective `HCRX_EL2.NVTGE`.
    pub nvtge: Option<bool>,
    /// Effective use of 128-bit translation descriptors.
    pub d128: Option<bool>,
    /// Effective descriptor protection, always enabled for 128-bit descriptors.
    pub protection: Option<bool>,
    /// Endianness of explicit data accesses in the current context.
    pub big_endian: Option<bool>,
    /// Effective permission for block allocation tag instructions at EL0.
    pub gm0: Option<bool>,
    /// Effective guarded control stack enablement at the current exception level.
    pub gcs: Option<bool>,
    /// Current effective vector length, in bytes.
    pub vl_bytes: Option<u32>,
    /// Streaming vector length, in bytes.
    pub svl_bytes: Option<u32>,
    /// Current PSTATE.SM.
    pub streaming: Option<bool>,
    /// Current PSTATE.ZA, independent of streaming mode.
    pub za: Option<bool>,
    /// Effective IsFullA64Enabled() in streaming mode.
    pub full_a64: Option<bool>,
}

/// The register or processor state an operand accesses. For example, `W0` and `X0` share the same storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Storage {
    Register(Register),
    Stack(ExceptionLevel),
    System(SysReg),
    /// The execution state determines which register this selector accesses.
    Selector(SysReg),
    Pc,
    Ffr,
    Za,
    Zt0,
}

#[derive(Default)]
pub(super) struct Execution {
    pub transition: Option<transition::Transition>,
    pub gcs: Option<gcs::Gcs>,
    pub mops: Option<mops::Mops>,
    pub rcw: Option<rcw::Rcw>,
    pub gm: bool,
    pub privileged: bool,
    pub streaming: bool,
    pub full: bool,
    pub za: bool,
    pub zt0: bool,
    pub sve: bool,
    pub fpcr: bool,
    pub normal_requires: Option<Feature>,
    pub restricted_requires: Option<Feature>,
}

struct Paths {
    normal: bool,
    full: bool,
    restricted: bool,
}

impl Paths {
    fn empty(&self) -> bool {
        !(self.normal || self.full || self.restricted)
    }
}

impl Default for Environment {
    fn default() -> Self {
        Self::UNKNOWN
    }
}

impl From<ExceptionLevel> for Environment {
    fn from(el: ExceptionLevel) -> Self {
        Self {
            el: Some(el),
            ..Self::UNKNOWN
        }
    }
}

impl Environment {
    const UNKNOWN: Self = Self {
        el: None,
        spsel: None,
        el2_host: None,
        nvx: None,
        nvtge: None,
        d128: None,
        protection: None,
        big_endian: None,
        gm0: None,
        gcs: None,
        vl_bytes: None,
        svl_bytes: None,
        streaming: None,
        za: None,
        full_a64: None,
    };

    const fn contexts(self) -> u128 {
        // One byte per (EL, host) pair, one bit for each effective NVx value.
        let mut bits = u64::MAX;
        if let Some(el) = self.el {
            bits &= 0xffff << (16 * el as u8);
        }
        if let Some(host) = self.el2_host {
            bits &= 0x00ff_00ff_00ff_00ff << (8 * host as u8);
        }
        if let Some(nvx) = self.nvx {
            bits &= 0x0101_0101_0101_0101 << (nvx & 7);
        }
        let bits = bits as u128;
        match self.nvtge {
            Some(false) => bits,
            Some(true) => bits << 64,
            None => bits | (bits << 64),
        }
    }

    pub const fn stack_pointer(self) -> Storage {
        match (self.el, self.spsel) {
            (Some(ExceptionLevel::EL0), _) | (_, Some(false)) => {
                Storage::Stack(ExceptionLevel::EL0)
            }
            (Some(el), Some(true)) => Storage::Stack(el),
            _ => Storage::Register(Register::SP),
        }
    }
}

impl Register {
    pub const fn storage(self, env: Environment) -> Option<Storage> {
        match self.root() {
            Some(Self::SP) => Some(env.stack_pointer()),
            Some(r) => Some(Storage::Register(r)),
            None => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Binding {
    Register(SysReg),
    Memory(u16),
    Unresolved,
}

impl Binding {
    const fn storage(self, selector: SysReg) -> Option<Storage> {
        Some(match self {
            Self::Register(SysReg::SP_EL0) => Storage::Stack(ExceptionLevel::EL0),
            Self::Register(SysReg::SP_EL1) => Storage::Stack(ExceptionLevel::EL1),
            Self::Register(SysReg::SP_EL2) => Storage::Stack(ExceptionLevel::EL2),
            Self::Register(r) => Storage::System(r),
            Self::Unresolved => Storage::Selector(selector),
            Self::Memory(_) => return None,
        })
    }
}

impl SysReg {
    const fn binding(self, env: Environment, write: Option<bool>) -> Option<Binding> {
        use generated::system::{CONTEXTS, OFFSETS, ROUTES};
        if self.0 & 0x8000 != 0 {
            return Some(Binding::Register(self));
        }
        let mut i = OFFSETS[self.0 as usize] as usize;
        let end = OFFSETS[self.0 as usize + 1] as usize;
        if i == end {
            return Some(Binding::Register(self));
        }
        let contexts = env.contexts();
        let mut result = None;
        while i < end {
            let (mask, binding) = ROUTES[i];
            let (read, store) = CONTEXTS[mask as usize];
            let applicable = match write {
                Some(false) => read,
                Some(true) => store,
                None => read | store,
            };
            if applicable & contexts != 0 {
                if result.is_some() {
                    return Some(Binding::Unresolved);
                }
                result = Some(binding);
            }
            i += 1;
        }
        result
    }

    /// Resolves the selected bank. A memory redirection or an unavailable route has no register storage.
    pub const fn storage(self, env: Environment) -> Option<Storage> {
        let register = if self.0 & 0x8000 != 0 {
            Self::lookup(self.0, 3)
        } else {
            self
        };
        match register.binding(env, None) {
            Some(binding) => binding.storage(register),
            None => None,
        }
    }
}

/// The execution effects of a concrete instruction.
#[derive(Debug, Clone, Copy)]
pub struct Effects<'a, V = (), C: ?Sized = cpu::Profile> {
    instruction: &'a Instruction,
    env: Environment,
    values: V,
    cpu: Option<&'a C>,
}

impl Instruction {
    pub const fn effects(&self) -> Effects<'_> {
        Effects {
            instruction: self,
            env: Environment::UNKNOWN,
            values: (),
            cpu: None,
        }
    }
}

/// NZCV register accesses in bits 31 through 28.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlagEffects {
    /// Bits that may be read, including conditional reads.
    pub read: u32,
    /// Bits assigned during execution, including assignments of constant values.
    pub written: u32,
    /// Subset of `read` that can be skipped.
    pub conditional_read: u32,
}

impl<'a, V: RegisterValues, C: cpu::Target + ?Sized> Effects<'a, V, C> {
    fn feature(&self, feature: Feature) -> Option<bool> {
        self.cpu.and_then(|target| target.feature(feature))
    }

    fn have_el(&self, level: ExceptionLevel) -> bool {
        let (el, aa64) = match level {
            ExceptionLevel::EL0 | ExceptionLevel::EL1 => return true,
            ExceptionLevel::EL2 => (Feature::EL2, Feature::AA64EL2),
            ExceptionLevel::EL3 => (Feature::EL3, Feature::AA64EL3),
        };
        self.feature(aa64) != Some(false) && self.feature(el) != Some(false)
    }

    fn paths(&self) -> Paths {
        self.execution(
            &generated::execution(self.instruction),
            &mut cpu::Inputs::default(),
        )
    }

    #[inline(always)]
    fn executing(
        &self,
        execution: &Execution,
        inputs: &mut cpu::Inputs,
    ) -> Option<(Effects<'a, &V, C>, Option<transition::Tables>)> {
        let paths = self.execution(execution, inputs);
        if paths.empty() {
            return None;
        }
        let mut env = self.env;
        let tables = if let Some(kind) = execution.transition {
            let tables = self.transition(kind)?;
            if let Some(el) = tables.level() {
                env.el = Some(el);
            }
            Some(tables)
        } else {
            None
        };
        if execution.gcs.is_some()
            && env.gcs != Some(false)
            && self.feature(Feature::GCS) == Some(false)
        {
            env.gcs = Some(false);
        }
        if !paths.normal {
            env.streaming = Some(true);
            env.vl_bytes = env.vl_bytes.or(env.svl_bytes);
            env.svl_bytes = env.vl_bytes;
        } else if !(paths.full || paths.restricted) {
            env.streaming = Some(false);
        }
        if paths.full != paths.restricted {
            env.full_a64 = Some(paths.full);
        }
        Some((
            Effects {
                instruction: self.instruction,
                values: &self.values,
                env,
                cpu: self.cpu,
            },
            tables,
        ))
    }

    fn execution(&self, execution: &Execution, inputs: &mut cpu::Inputs) -> Paths {
        let env = self.env;
        if let Some(cpu) = self.cpu
            && self.instruction.requirements().evaluate(cpu, inputs) == Some(false)
        {
            return Paths {
                normal: false,
                full: false,
                restricted: false,
            };
        }
        let available =
            |feature| inputs.get(feature).unwrap_or_else(|| self.feature(feature)) != Some(false);
        let needs_sme = execution.za || execution.streaming;
        let allowed = (execution.mops.is_none() || !self.instruction.unpredictable())
            && execution.rcw.is_none_or(|rcw| rcw.allowed(env, available))
            && (!execution.gm
                || env.el != Some(ExceptionLevel::EL0)
                || (env.gm0 != Some(false) && available(Feature::MTE_GM0)))
            && !(execution.privileged && env.el == Some(ExceptionLevel::EL0)
                || execution.za && env.za == Some(false)
                || execution.streaming && env.streaming == Some(false))
            && (!execution.zt0 || available(Feature::SME2))
            && (!needs_sme || available(Feature::SME));
        let varies = execution.sve
            || execution.fpcr
            || execution.full
            || execution.restricted_requires.is_some();
        let streaming = allowed
            && env.streaming != Some(false)
            && !matches!((env.vl_bytes, env.svl_bytes), (Some(vl), Some(svl)) if vl != svl)
            && (needs_sme || !varies || available(Feature::SME));
        let restricted = streaming
            && env.full_a64 != Some(true)
            && !execution.full
            && execution.restricted_requires.is_none_or(available);
        Paths {
            normal: allowed
                && env.streaming != Some(true)
                && !execution.streaming
                && (!execution.sve || available(Feature::SVE))
                && execution.normal_requires.is_none_or(available),
            full: streaming
                && env
                    .full_a64
                    .unwrap_or_else(|| !varies || available(Feature::SME_FA64)),
            restricted,
        }
    }

    /// Pass an [`ExceptionLevel`] if only the current exception level is known.
    pub fn with_env(mut self, env: impl Into<Environment>) -> Self {
        self.env = env.into();
        self
    }

    /// Supplies target capabilities separately from the current execution state.
    pub fn with_cpu<'b, F: cpu::Target + ?Sized>(self, target: &'b F) -> Effects<'b, V, F>
    where
        'a: 'b,
    {
        Effects {
            instruction: self.instruction,
            env: self.env,
            values: self.values,
            cpu: Some(target),
        }
    }

    /// Borrows the register values from before the instruction executes.
    pub fn with_snapshot<'b, R: RegisterValues + ?Sized>(
        self,
        values: &'b R,
    ) -> Effects<'a, Snapshot<impl Fn(RegisterInput) -> Option<u64> + Copy + 'b>, C> {
        self.with_registers(move |input| values.read(input))
    }

    /// `read` supplies register values from before the instruction executes. Return `None` for an unknown value.
    pub fn with_registers<F: Fn(RegisterInput) -> Option<u64>>(
        self,
        read: F,
    ) -> Effects<'a, Snapshot<F>, C> {
        Effects {
            instruction: self.instruction,
            env: self.env,
            values: Snapshot(read),
            cpu: self.cpu,
        }
    }

    /// NZCV data accesses, including state saved or restored by an explicit exception transfer.
    pub fn flags(&self) -> FlagEffects {
        let code = self.instruction.code.0 as usize;
        if generated::FLAG_CODES[code >> 6] & (1 << (code & 63)) == 0 {
            return FlagEffects::default();
        }
        let execution = generated::execution(self.instruction);
        if self
            .executing(&execution, &mut cpu::Inputs::default())
            .is_none()
        {
            FlagEffects::default()
        } else if let Some(op) = execution.mops {
            op.flags(self.instruction.fields, &self.values)
        } else {
            generated::flag_effects(self.instruction, &self.values)
        }
    }
}

impl FlagEffects {
    pub(super) const fn masks(read: u8, written: u8) -> Self {
        Self {
            read: (read as u32) << 28,
            written: (written as u32) << 28,
            conditional_read: 0,
        }
    }

    pub(super) const fn possible_read(mask: u8) -> Self {
        Self {
            conditional_read: (mask as u32) << 28,
            ..Self::masks(mask, 0)
        }
    }

    pub(super) fn condition(inst: &Instruction, written: u8) -> Self {
        Self {
            read: inst.condition().unwrap().flags_read(),
            ..Self::masks(0, written)
        }
    }

    pub(super) fn save(taken: Option<bool>) -> Self {
        match taken {
            Some(true) => Self::masks(15, 0),
            Some(false) => Self::default(),
            None => Self::possible_read(15),
        }
    }

    pub(super) fn fault_condition(inst: &Instruction, taken: Option<bool>) -> Self {
        let c = inst.condition().unwrap();
        let mut flags = Self::save(taken);
        flags.read |= c.flags_read();
        flags.conditional_read &= !c.flags_read();
        flags
    }

    pub(super) fn terminate(taken: Option<bool>) -> Self {
        match taken {
            Some(true) => Self::masks(0, 9),
            Some(false) => Self::masks(2, 9),
            None => Self {
                written: 9 << 28,
                ..Self::possible_read(2)
            },
        }
    }

    pub(super) fn system(word: u32, start: u8, write: bool) -> Self {
        let raw = (word >> start) as u16 | 0x8000;
        if raw == const { SysReg::NZCV.selector() } {
            if write {
                Self::masks(0, 15)
            } else {
                Self::masks(15, 0)
            }
        } else if !write
            && (raw == const { SysReg::RNDR.selector() }
                || raw == const { SysReg::RNDRRS.selector() })
        {
            // Arm's RNDR and RNDRRS register descriptions specify NZCV even when no number is returned.
            Self::masks(0, 15)
        } else {
            Self::default()
        }
    }
}
