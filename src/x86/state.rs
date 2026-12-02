use super::{Access, Bitness, Effects, Mnemonic, Operand, Register};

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
        use Access::{ConditionalRead, ConditionalWrite, Read, Write};
        use ComponentMask::{Fixed, Xcr0, Xcr0OrXss};
        use Mnemonic as M;
        let (mask, access) = match self.instruction.code().mnemonic() {
            M::FXSAVE | M::FXSAVE64 => (Fixed(3), Read),
            M::FXRSTOR | M::FXRSTOR64 => (Fixed(3), Write),
            M::XSAVE | M::XSAVE64 | M::XSAVEC | M::XSAVEC64 | M::XSAVEOPT | M::XSAVEOPT64 => {
                (Xcr0, ConditionalRead)
            }
            M::XSAVES | M::XSAVES64 => (Xcr0OrXss, ConditionalRead),
            M::XRSTOR | M::XRSTOR64 => (Xcr0, ConditionalWrite),
            M::XRSTORS | M::XRSTORS64 => (Xcr0OrXss, ConditionalWrite),
            _ => return None,
        };
        Some(StateAccess {
            resource: StateResource::ExtendedState(mask),
            access,
        })
    }

    /// Indexed processor-state operands, extended-state components and execution context transfers.
    pub fn state(self) -> impl Iterator<Item = StateAccess> {
        use Access::{ConditionalRead, ConditionalWrite, Read, Write};
        use Mnemonic as M;
        use StateResource::{
            ExtendedControl, Msr, PerformanceCounter, ProcessorRegister, ProtectionKeys, VmcsField,
        };
        let i = self.instruction;
        let ecx = StateIndex::Register(Register::ECX);
        let index = |slot| match i.operand(slot) {
            Some(Operand::Immediate(n)) => StateIndex::Immediate(n as u32),
            Some(Operand::Register(r)) => StateIndex::Register(r),
            None => ecx,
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
            M::RDPMC => Some((PerformanceCounter(ecx), Read)),
            M::RDPRU => Some((ProcessorRegister(ecx), Read)),
            M::XGETBV => Some((ExtendedControl(ecx), Read)),
            M::XSETBV => Some((ExtendedControl(ecx), Write)),
            M::VMREAD => Some((VmcsField(index(1)), ConditionalRead)),
            M::VMWRITE => Some((VmcsField(index(0)), ConditionalWrite)),
            M::RDPKRU => Some((ProtectionKeys, Read)),
            M::WRPKRU => Some((ProtectionKeys, Write)),
            _ => None,
        };
        let saved = self.saved_state();
        let xss = saved
            .filter(|s| s.resource == StateResource::ExtendedState(ComponentMask::Xcr0OrXss))
            .map(|_| StateAccess {
                resource: Msr(StateIndex::Immediate(0xda0)),
                access: Read,
            });
        item.map(|(resource, access)| StateAccess { resource, access })
            .into_iter()
            .chain(saved)
            .chain(xss)
            .chain(self.transitions())
    }

    fn transitions(self) -> impl Iterator<Item = StateAccess> {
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
            M::ENCLU => &[(EnclaveEntry, May), (EnclaveExit, May)],
            M::GETSEC => &[(SecureLaunch, May), (SecureExit, May)],
            M::SKINIT => &[(SecureLaunch, Write)],
            M::CALL_FAR
            | M::JMP_FAR
            | M::INT
            | M::INT3
            | M::INT1
            | M::INTO
            | M::IRET
            | M::IRETD
                if self.mode.code != Bitness::Bits64 =>
            {
                &[(TaskSwitch, May)]
            }
            _ => &[],
        };
        targets.iter().map(|&(target, access)| StateAccess {
            resource: StateResource::Context(target),
            access,
        })
    }
}
