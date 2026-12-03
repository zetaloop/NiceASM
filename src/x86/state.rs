use super::{Access, Effects, Mnemonic, Operand, Register};

/// Source of a register number in an indexed processor-state space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateIndex {
    Immediate(u32),
    Register(Register),
    /// One eight-byte table entry per set bit of `mask`.
    List {
        base: Register,
        mask: Register,
    },
}

/// A hardware transfer to another saved execution context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContextSwitch {
    VmEntry,
    VmExit,
    SeamEntry,
    SeamReturn,
    SmmEntry,
    SmmReturn,
    EnclaveEntry,
    EnclaveExit,
    SecureLaunch,
    SecureExit,
    TaskSwitch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComponentMask {
    Fixed(u64),
    Xcr0,
    Xcr0OrXss,
}

impl ComponentMask {
    /// Requested components (RFBM), before the save/restore header and processor optimizations.
    pub const fn requested(self, edx_eax: u64, xcr0: u64, xss: u64) -> u64 {
        match self {
            Self::Fixed(mask) => mask,
            Self::Xcr0 => edx_eax & xcr0,
            Self::Xcr0OrXss => edx_eax & (xcr0 | xss),
        }
    }

    pub(super) fn selection(self, values: &impl super::RegisterValues) -> (u64, u64) {
        if let Self::Fixed(m) = self {
            return (m, m);
        }
        use super::AddressInput::{Msr, Register as Reg};
        let lo = values.read(Reg(Register::EAX)).map(|v| v as u32);
        let hi = values.read(Reg(Register::EDX)).map(|v| v as u32);
        let low_mask = u64::from(lo.unwrap_or(0)) | (u64::from(hi.unwrap_or(0)) << 32);
        let high_mask =
            u64::from(lo.unwrap_or(u32::MAX)) | (u64::from(hi.unwrap_or(u32::MAX)) << 32);
        if high_mask == 0 {
            return (0, 0);
        }
        let xcr = values.read(Reg(Register::XCR0));
        let xss = if self == Self::Xcr0OrXss {
            values.read(Msr(0xda0))
        } else {
            Some(0)
        };
        (
            self.requested(low_mask, xcr.unwrap_or(0), xss.unwrap_or(0)),
            self.requested(high_mask, xcr.unwrap_or(u64::MAX), xss.unwrap_or(u64::MAX)),
        )
    }

    pub(super) fn resolved(self, values: &impl super::RegisterValues) -> Self {
        let (lo, hi) = self.selection(values);
        if lo == hi { Self::Fixed(lo) } else { self }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateResource {
    Msr(StateIndex),
    PerformanceCounter(StateIndex),
    ProcessorRegister(StateIndex),
    VmcsField(StateIndex),
    /// XGETBV selector zero reads XCR0; selector one reads the in-use bitmap.
    ExtendedControl(StateIndex),
    ProtectionKeys,
    /// Protected enclave control structures selected by the processor.
    Enclave,
    ExtendedState(ComponentMask),
    /// Activation of the destination context; its registers are not accesses to the issuer's registers.
    Context(ContextSwitch),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateAccess {
    pub resource: StateResource,
    pub access: Access,
}

impl Effects<'_> {
    pub(super) fn saved_state(self) -> Option<StateAccess> {
        let (mask, access) = super::generated::effects::saved(self.instruction.code().mnemonic())?;
        Some(StateAccess {
            resource: StateResource::ExtendedState(mask),
            access,
        })
    }
}

impl<V: super::RegisterValues> Effects<'_, V> {
    /// Indexed processor-state operands, extended-state components and execution context transfers.
    pub fn state(&self) -> impl Iterator<Item = StateAccess> {
        (self
            .context()
            .permitted(super::generated::state_conditions(self.instruction.code()))
            != Some(false))
        .then_some(self)
        .into_iter()
        .flat_map(Self::state_accesses)
    }

    fn state_accesses(&self) -> impl Iterator<Item = StateAccess> {
        use Access::{ConditionalRead, ConditionalWrite, Read, Write};
        use Mnemonic as M;
        use StateResource::{
            ExtendedControl, Msr, PerformanceCounter, ProcessorRegister, ProtectionKeys, VmcsField,
        };
        let i = self.instruction;
        let register = |r| {
            self.values
                .read(super::AddressInput::Register(r))
                .map_or(StateIndex::Register(r), |v| StateIndex::Immediate(v as u32))
        };
        let ecx = || register(Register::ECX);
        let index = |slot| match i.operand(slot) {
            Some(Operand::Immediate(n)) => StateIndex::Immediate(n as u32),
            Some(Operand::Register(r)) => register(r),
            None => ecx(),
            _ => unreachable!(),
        };
        let list = StateIndex::List {
            base: Register::RSI,
            mask: Register::RCX,
        };
        let item = match i.code().mnemonic() {
            M::RDMSR | M::URDMSR => Some((Msr(index(1)), Read)),
            M::WRMSR | M::WRMSRNS | M::UWRMSR => Some((Msr(index(0)), Write)),
            M::RDMSRLIST => Some((Msr(list), ConditionalRead)),
            M::WRMSRLIST => Some((Msr(list), ConditionalWrite)),
            M::RDPMC => Some((PerformanceCounter(ecx()), Read)),
            M::RDPRU => Some((ProcessorRegister(ecx()), Read)),
            M::XGETBV => Some((ExtendedControl(ecx()), Read)),
            M::XSETBV => Some((ExtendedControl(ecx()), Write)),
            M::VMREAD => Some((VmcsField(index(1)), ConditionalRead)),
            M::VMWRITE => Some((VmcsField(index(0)), ConditionalWrite)),
            M::RDPKRU => Some((ProtectionKeys, Read)),
            M::WRPKRU => Some((ProtectionKeys, Write)),
            _ => None,
        };
        let saved = self.context().saved_state();
        let xss = saved
            .filter(|s| s.resource == StateResource::ExtendedState(ComponentMask::Xcr0OrXss))
            .map(|_| StateAccess {
                resource: Msr(StateIndex::Immediate(0xda0)),
                access: Read,
            });
        item.map(|(resource, access)| StateAccess { resource, access })
            .into_iter()
            .chain(saved.map(|mut s| {
                if V::PROVIDED
                    && let StateResource::ExtendedState(mask) = s.resource
                {
                    s.resource = StateResource::ExtendedState(mask.resolved(&self.values));
                }
                s
            }))
            .chain(xss)
            .chain(self.transitions())
    }

    fn transitions(&self) -> impl Iterator<Item = StateAccess> {
        use Access::{ConditionalWrite as May, Write};
        use ContextSwitch::*;
        use Mnemonic as M;
        let targets: &[(ContextSwitch, Access)] = match self.instruction.code().mnemonic() {
            M::TDCALL | M::VMMCALL => &[(VmExit, Write)],
            M::VMCALL => &[(VmExit, May), (SmmEntry, May)],
            M::VMLAUNCH | M::VMRESUME | M::VMRUN => &[(VmEntry, May)],
            M::SEAMCALL => &[(SeamEntry, May), (VmExit, May)],
            M::SEAMRET => &[(SeamReturn, May)],
            M::RSM => &[(SmmReturn, Write)],
            M::SKINIT => &[(SecureLaunch, Write)],
            M::CALL_FAR
            | M::JMP_FAR
            | M::INT
            | M::INT3
            | M::INT1
            | M::INTO
            | M::IRET
            | M::IRETD
                if self
                    .context()
                    .permitted(&[super::environment::When::Legacy])
                    != Some(false) =>
            {
                &[(TaskSwitch, May)]
            }
            _ => super::generated::leaf_transfers(
                self.instruction.code(),
                self.values.selector(),
                self.mode,
            ),
        };
        targets.iter().map(|&(target, access)| StateAccess {
            resource: StateResource::Context(target),
            access,
        })
    }
}
