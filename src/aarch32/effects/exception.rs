use super::super::{BankedRegister as Bank, Register, SysReg};
use super::{Access, Effects, Mode, RegisterAccess, RegisterValues, Storage, status::*};

/// AArch64 exception state in its native bit coordinates. Architecturally
/// mapped fields use the corresponding AArch32 bank or system register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExceptionRegister {
    ElrEl1,
    ElrEl2,
    ElrEl3,
    SpsrEl1,
    SpsrEl2,
    SpsrEl3,
    VbarEl1,
    VbarEl2,
    VbarEl3,
    EsrEl1,
    EsrEl2,
    EsrEl3,
    FarEl3,
    DlrEl0,
    DisrEl1,
    VdisrEl2,
    VsesrEl3,
    VdisrEl3,
    ScrEl3,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::aarch32) enum Entry {
    Supervisor,
    Hypervisor,
    Monitor,
    Breakpoint,
    Debug(u8),
}

// Each bit represents one possible destination of the handoff.
const LOW: u8 = 1;
const HIGH: u8 = 64;
const SVC: u8 = LOW | HIGH;
const HYP: u8 = 2;
const MON: u8 = 4;
const EL1: u8 = 8;
const EL2: u8 = 16;
const EL3: u8 = 32;

fn targets(aarch32: Option<bool>, arm: u8, wide: u8) -> u8 {
    match aarch32 {
        Some(true) => arm,
        Some(false) => wide,
        None => arm | wide,
    }
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn same_stack(&self, entry: Entry) -> bool {
        let same = match self.env.mode {
            Some(Mode::Supervisor) if entry != Entry::Breakpoint => SVC,
            Some(Mode::Abort) if entry == Entry::Breakpoint => SVC,
            Some(Mode::Hyp) => HYP,
            Some(Mode::Monitor) => MON,
            _ => return false,
        };
        self.destinations(entry, false, &mut |_| {}) & !same == 0
    }

    fn destinations(
        &self,
        entry: Entry,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) -> u8 {
        let env = self.env;
        let hyp = targets(env.el2_aarch32, HYP, EL2);
        if let Entry::Debug(level) = entry {
            return match level {
                1 if env.mode == Some(Mode::Hyp) => HYP,
                1 => {
                    let mut paths = targets(env.el1_aarch32, SVC, EL1);
                    if env.mode.is_none() && env.levels() & 4 != 0 {
                        paths |= HYP;
                    }
                    if env.mode.is_none_or(|m| m == Mode::User)
                        && env.el2_enabled == Some(true)
                        && self.system_bit(SysReg::HCR, 27) == Some(true)
                    {
                        paths &= if env.mode.is_none() { HYP | SVC } else { 0 };
                    }
                    paths
                }
                2 if env.el2_enabled == Some(false) => 0,
                2 => hyp,
                3 => targets(env.el3_aarch32, MON, EL3),
                _ => unreachable!(),
            };
        }
        if entry == Entry::Hypervisor {
            return hyp;
        }
        if entry == Entry::Monitor {
            return targets(env.el3_aarch32, MON, EL3);
        }
        if env.mode == Some(Mode::Hyp) {
            return HYP;
        }
        let mut result = if env.mode.is_none() && env.levels() & 4 != 0 {
            HYP
        } else {
            0
        };
        let breakpoint = entry == Entry::Breakpoint;
        let route = if env.el2_enabled == Some(false)
            || env.levels() & 3 == 0
            || !breakpoint && env.mode.is_some_and(|m| m != Mode::User)
        {
            Some(false)
        } else {
            let maybe = conditional || env.el2_enabled.is_none() || env.mode.is_none();
            emit(RegisterAccess::new(
                Storage::System(SysReg::HCR),
                RegisterAccess::direction(false, maybe),
                27,
                1,
            ));
            let tge = self.system_bit(SysReg::HCR, 27);
            if breakpoint && tge != Some(true) {
                emit(RegisterAccess::new(
                    Storage::System(SysReg::HDCR),
                    RegisterAccess::direction(false, maybe || tge.is_none()),
                    8,
                    1,
                ));
                match self.system_bit(SysReg::HDCR, 8) {
                    Some(true) => Some(true),
                    Some(false) => tge,
                    None => None,
                }
            } else {
                tge
            }
        };
        if route != Some(false) {
            result |= hyp;
        }
        if route != Some(true) || env.el2_enabled.is_none() {
            result |= targets(env.el1_aarch32, SVC, EL1);
        } else if env.mode.is_none() && (!breakpoint || env.levels() & 8 != 0) {
            // A privileged AArch32 caller remaining below EL2 needs an AArch32 vector.
            result |= SVC;
        }
        result
    }

    pub(super) fn exception(
        &self,
        entry: Entry,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        use ExceptionRegister::*;
        use Storage::{Banked, Exception, System};
        let mut paths = self.destinations(entry, conditional, emit);
        if paths == 0 {
            return;
        }
        let debug = matches!(entry, Entry::Debug(_));
        if !debug && paths & SVC != 0 {
            match self.system_bit(SysReg::SCTLR, 13) {
                Some(true) => paths &= !LOW,
                Some(false) => paths &= !HIGH,
                None => (),
            }
        }
        let breakpoint = entry == Entry::Breakpoint;
        let pc = Storage::Register(Register::PC);
        if !debug {
            emit(RegisterAccess::word(pc, false, conditional));
            emit(RegisterAccess::word(pc, true, conditional));
        }
        let mut field = |storage, write, on: u8, first, size| {
            if paths & on != 0 {
                emit(RegisterAccess::new(
                    storage,
                    RegisterAccess::direction(write, conditional || paths & !on != 0),
                    first,
                    size,
                ));
            }
        };
        // D1.10.1.5: LR_svc and ELR_EL1 are distinct, unlike ELR_hyp and ELR_EL2.
        let (lr, spsr) = if breakpoint {
            (Bank::LR_ABT, Bank::SPSR_ABT)
        } else {
            (Bank::LR_SVC, Bank::SPSR_SVC)
        };
        field(Banked(lr), true, SVC, 0, 32);
        field(
            Banked(spsr),
            true,
            if breakpoint { SVC } else { SVC | EL1 },
            0,
            32,
        );
        if breakpoint {
            field(Banked(Bank::SPSR_SVC), true, EL1, 0, 32);
            field(System(SysReg::IFSR), true, SVC, 0, 32);
            field(System(SysReg::DBGDSCREXT), true, SVC | HYP, 2, 4);
        }
        field(Banked(Bank::ELR_HYP), true, HYP | EL2, 0, 32);
        field(Banked(Bank::SPSR_HYP), true, HYP | EL2, 0, 32);
        field(Banked(Bank::LR_MON), true, MON, 0, 32);
        field(Banked(Bank::SPSR_MON), true, MON, 0, 32);
        field(Exception(ElrEl1), true, EL1, 0, 64);
        field(Exception(ElrEl2), true, EL2, 32, 32);
        field(Exception(ElrEl3), true, EL3, 0, 64);
        field(Exception(SpsrEl1), true, EL1, 32, 32);
        field(Exception(SpsrEl2), true, EL2, 32, 32);
        field(Exception(SpsrEl3), true, EL3, 0, 64);
        field(System(SysReg::DFSR), true, EL1, 0, 32);
        field(System(SysReg::HSR), true, HYP | EL2, 0, 32);
        field(Exception(EsrEl1), true, EL1, 32, 32);
        field(Exception(EsrEl2), true, EL2, 32, 32);
        field(Exception(EsrEl3), true, EL3, 0, 64);
        field(System(SysReg::SCTLR), false, SVC | MON, 25, 1);
        field(System(SysReg::HSCTLR), false, HYP, 25, 1);
        if debug {
            field(System(SysReg::DLR), true, paths, 0, 32);
            field(System(SysReg::DSPSR), true, paths, 0, 32);
            field(Exception(DlrEl0), true, EL1 | EL2 | EL3, 32, 32);
            field(
                Storage::Cpsr,
                true,
                if entry == Entry::Debug(1) {
                    paths & !HYP
                } else {
                    paths
                },
                0,
                5,
            );
            field(Storage::Cpsr, true, SVC | HYP | MON, 9, 1);
            if paths & (EL1 | EL2 | EL3) != 0 {
                emit(RegisterAccess::word(System(SysReg::DSPSR2), true, true));
            }
            if paths & (SVC | MON | EL1 | EL2) != 0 {
                RegisterAccess::mask(Storage::Cpsr, Access::ConditionalWrite, PAN, emit);
            }
            if self.env.mode == Some(Mode::Monitor) && paths & (SVC | MON) != 0 {
                emit(RegisterAccess::new(
                    System(SysReg::SCR),
                    RegisterAccess::direction(true, conditional),
                    0,
                    1,
                ));
            }
            return;
        }
        field(System(SysReg::DFAR), true, EL1, 0, 32);
        field(
            System(SysReg::IFAR),
            true,
            if breakpoint { SVC | EL1 } else { EL1 },
            0,
            32,
        );
        let far2 = if breakpoint { HYP | EL2 } else { EL2 };
        field(System(SysReg::HDFAR), true, far2, 0, 32);
        field(System(SysReg::HIFAR), true, far2, 0, 32);
        field(System(SysReg::HPFAR), true, HYP | EL2, 4, 28);
        field(Exception(FarEl3), true, EL3, 0, 64);
        field(System(SysReg::RVBAR_MVBAR), false, MON, 5, 27);
        field(Exception(VbarEl3), false, EL3, 11, 53);
        field(System(SysReg::HVBAR), false, HYP, 5, 6);
        field(System(SysReg::HVBAR), false, HYP | EL2, 11, 21);
        field(Exception(VbarEl2), false, EL2, 32, 32);
        field(Exception(VbarEl1), false, EL1, 32, 32);
        field(System(SysReg::VBAR), false, LOW, 5, 6);
        field(System(SysReg::VBAR), false, LOW | EL1, 11, 21);
        field(System(SysReg::SCTLR), false, SVC, 13, 1);
        for (reg, on) in [(SysReg::SCTLR, SVC | MON), (SysReg::HSCTLR, HYP)] {
            field(System(reg), false, on, 30, 1);
        }
        if paths & (SVC | MON) != 0
            && self.env.mode.is_none_or(|m| m == Mode::Monitor)
            && self.env.levels() & 8 != 0
        {
            let access = RegisterAccess::direction(true, conditional || self.env.mode.is_none());
            emit(RegisterAccess::new(System(SysReg::SCR), access, 0, 1));
        }
        // APSR is emitted by the shared condition and flag rules.
        const T: u32 = 1 << 5;
        let read = RegisterAccess::direction(false, conditional);
        RegisterAccess::mask(Storage::Cpsr, read, MODE | T | AIF | E | IL | IT, emit);
        RegisterAccess::mask(Storage::Cpsr, Access::ConditionalRead, SSBS_DIT | PAN, emit);
        let mut written = MODE | T | IT | IL;
        let mut optional = 1 << 23;
        if paths & !(SVC | HYP | MON) == 0 {
            written |= E;
        } else if paths & (SVC | HYP | MON) != 0 {
            optional |= E;
        }
        if paths & !HYP != 0 {
            optional |= PAN;
        }
        if paths & HYP != 0 {
            optional |= AIF;
        } else if paths & SVC != 0 {
            written |= if breakpoint { 3 << 7 } else { 1 << 7 };
            if paths & !SVC != 0 {
                optional |= AIF & !written;
            }
        } else {
            written |= AIF;
        }
        RegisterAccess::mask(
            Storage::Cpsr,
            RegisterAccess::direction(true, conditional),
            written,
            emit,
        );
        RegisterAccess::mask(Storage::Cpsr, Access::ConditionalWrite, optional, emit);
    }

    pub(super) fn halt(&self, conditional: bool, emit: &mut impl FnMut(RegisterAccess)) {
        let read = RegisterAccess::direction(false, conditional);
        let write = RegisterAccess::direction(true, conditional);
        emit(RegisterAccess::word(
            Storage::Register(Register::PC),
            false,
            conditional,
        ));
        for r in [SysReg::DLR, SysReg::DSPSR] {
            emit(RegisterAccess::word(Storage::System(r), true, conditional));
        }
        emit(RegisterAccess::word(
            Storage::System(SysReg::DSPSR2),
            true,
            true,
        ));
        RegisterAccess::mask(Storage::Cpsr, read, MODE | IT | IL | AIF | E | 1 << 5, emit);
        RegisterAccess::mask(Storage::Cpsr, Access::ConditionalRead, SSBS_DIT | PAN, emit);
        RegisterAccess::mask(Storage::Cpsr, write, IT | IL | AIF | 1 << 5, emit);
        RegisterAccess::mask(Storage::Cpsr, Access::ConditionalWrite, 1u32 << 23, emit);
    }

    pub(super) fn synchronize_errors(&self, emit: &mut impl FnMut(RegisterAccess)) {
        use Access::{ConditionalRead, ConditionalWrite};
        use ExceptionRegister::*;
        use Storage::{Exception, System};
        let levels = self.env.levels();
        let a32 = self.env.el1_aarch32;
        let mut field = |s, a, b, n| emit(RegisterAccess::new(s, a, b, n));
        field(Storage::Cpsr, ConditionalRead, 8, 1);
        field(System(SysReg::DISR), ConditionalWrite, 0, 32);
        field(System(SysReg::ISR), ConditionalWrite, 8, 1);
        if a32 != Some(true) {
            field(Exception(DisrEl1), ConditionalWrite, 32, 32);
        }
        let guest = levels & 3 != 0 && self.env.el2_enabled != Some(false);
        let mut virtual_error = guest;
        if guest {
            for bit in [8, 27, 5] {
                field(System(SysReg::HCR), ConditionalRead, bit, 1);
                if bit == 5 && self.env.el2_aarch32 != Some(true) {
                    break;
                }
                if self.system_bit(SysReg::HCR, bit) == Some(bit == 27) {
                    virtual_error = false;
                    break;
                }
            }
        }
        if virtual_error {
            field(System(SysReg::HCR), ConditionalWrite, 8, 1);
            field(System(SysReg::VDISR), ConditionalWrite, 0, 32);
            if a32 == Some(true) {
                field(System(SysReg::VDFSR), ConditionalRead, 12, 1);
                field(System(SysReg::VDFSR), ConditionalRead, 14, 2);
            } else {
                field(System(SysReg::VDFSR), ConditionalRead, 0, 25);
                field(Exception(VdisrEl2), ConditionalWrite, 32, 32);
            }
        }
        if a32 != Some(false) && levels & !4 != 0 {
            field(System(SysReg::TTBCR), ConditionalRead, 31, 1);
        }
        if self.env.el3_aarch32 != Some(true) && levels & 7 != 0 {
            field(Exception(VsesrEl3), ConditionalRead, 0, 25);
            field(Exception(VdisrEl3), ConditionalWrite, 0, 64);
            field(Exception(ScrEl3), ConditionalWrite, 57, 1);
        }
    }
}
