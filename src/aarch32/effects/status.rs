use super::{
    Access, Effects, FlagEffects, Mode, Operand, Psr, RegisterAccess, RegisterInput,
    RegisterValues, Rule, Storage, Transfer,
};

pub(super) const MODE: u32 = 31;
pub(super) const AIF: u32 = 7 << 6;
pub(super) const E: u32 = 1 << 9;
pub(super) const IT: u32 = (3 << 25) | (63 << 10);
pub(super) const IL: u32 = 1 << 20;
pub(super) const PAN: u32 = 1 << 22;
pub(super) const SSBS_DIT: u32 = (1 << 23) | (1 << 21);

impl<V, C: ?Sized> Effects<'_, V, C> {
    /// Whether a CPS or MSR mode request can take effect in the issuing mode.
    pub(super) fn mode_change(&self, mode: Mode, next: Mode) -> Option<bool> {
        if mode == Mode::User || (next == Mode::Hyp) != (mode == Mode::Hyp) {
            return Some(false);
        }
        if next == Mode::Monitor && mode != Mode::Monitor {
            if self.env.secure == Some(false) || self.env.el3_aarch32 == Some(false) {
                return Some(false);
            }
            return Some(self.env.secure? && self.env.el3_aarch32?);
        }
        // A Monitor return to EL1 can be blocked by HCR.TGE.
        if mode == Mode::Monitor && !matches!(next, Mode::Monitor | Mode::User) {
            return None;
        }
        Some(true)
    }

    fn write_mode(
        &self,
        value: Option<u32>,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let mut valid = value.is_none();
        let mut illegal = value.is_none();
        if let Some(bits) = value {
            let target = Mode::from_bits(bits);
            for mode in self.env.modes().filter(|m| *m != Mode::User) {
                let change = target.map_or(Some(false), |next| self.mode_change(mode, next));
                valid |= change != Some(false);
                illegal |= change != Some(true);
            }
        }
        let access = RegisterAccess::direction(true, conditional || valid && illegal);
        if valid {
            RegisterAccess::mask(Storage::Cpsr, access, MODE, emit);
        }
        if illegal {
            RegisterAccess::mask(Storage::Cpsr, access, IL, emit);
        }
    }

    pub(super) fn control(
        &self,
        rule: Rule,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let privileged = matches!(rule, Rule::Pan | Rule::ChangeMode);
        if privileged && self.env.mode == Some(Mode::User) {
            return;
        }
        let conditional = conditional
            || self.instruction.unpredictable()
            || privileged && self.env.mode.is_none();
        let bits = match rule {
            Rule::It => IT,
            Rule::Endian => E,
            Rule::Pan => PAN,
            Rule::ChangeMode => {
                let mut bits = 0;
                for op in self.instruction.operands() {
                    match op {
                        Operand::Interrupts(mask) => {
                            bits = if mask == 0 { AIF } else { u32::from(mask) << 6 }
                        }
                        Operand::Immediate(v) => {
                            self.write_mode(Some(v.value() as u32), conditional, emit)
                        }
                        _ => unreachable!(),
                    }
                }
                bits
            }
            _ => unreachable!(),
        };
        RegisterAccess::mask(
            Storage::Cpsr,
            RegisterAccess::direction(true, conditional),
            bits,
            emit,
        );
    }
}

impl<V: RegisterValues, C: ?Sized> Effects<'_, V, C> {
    pub(super) fn saved_mode(&self) -> Option<u32> {
        let Storage::Banked(reg) = Psr::SPSR.storage(self.env.mode)? else {
            return None;
        };
        self.values
            .read(RegisterInput::Banked(reg))
            .map(|psr| psr & MODE)
    }

    // IllegalExceptionReturn sets IL without selecting a new register bank.
    pub(super) fn return_allowed(&self, target: Mode) -> Option<bool> {
        use Mode::*;
        let env = self.env;
        let current = env.mode?;
        if current == target || target == User {
            return Some(true);
        }
        match target {
            Hyp if current != Monitor || env.el2_enabled == Some(false) => Some(false),
            Hyp => env.el2_enabled,
            Monitor if env.secure == Some(false) || env.el3_aarch32 == Some(false) => Some(false),
            Monitor => Some(env.secure? && env.el3_aarch32?),
            _ if matches!(current, Hyp | Monitor) && env.el2_enabled != Some(false) => {
                match self.system_bit(super::super::SysReg::HCR, 27) {
                    Some(false) => Some(true),
                    Some(true) if env.el2_enabled == Some(true) => Some(false),
                    _ => None,
                }
            }
            _ => Some(true),
        }
    }

    pub(super) fn restore_status(
        &self,
        transfer: Transfer,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let allowed = match transfer {
            Transfer::Memory => None,
            Transfer::Saved { .. } | Transfer::Eret => {
                if let Some(reg) = Psr::SPSR.storage(self.env.mode) {
                    emit(RegisterAccess::word(reg, false, conditional));
                }
                self.saved_mode().and_then(|v| match Mode::from_bits(v) {
                    Some(target) => self.return_allowed(target),
                    None => Some(false),
                })
            }
            _ => return,
        };
        let mut required = IT | IL | E | AIF | 1 << 5;
        let mut optional = PAN | SSBS_DIT;
        match allowed {
            Some(true) => required |= MODE,
            Some(false) => (),
            None => optional |= MODE,
        }
        if conditional {
            optional |= required;
            required = 0;
        }
        RegisterAccess::mask(Storage::Cpsr, Access::Write, required, emit);
        RegisterAccess::mask(Storage::Cpsr, Access::ConditionalWrite, optional, emit);
    }

    pub(super) fn status(&self, conditional: bool, emit: &mut impl FnMut(RegisterAccess)) {
        let inst = self.instruction;
        let (psr, data) = match (inst.operand(0), inst.operand(1)) {
            (Some(Operand::Psr(psr)), Some(data)) | (Some(data), Some(Operand::Psr(psr))) => {
                (psr, data)
            }
            _ => unreachable!(),
        };
        let mode = self.env.mode;
        let Some(storage) = psr.storage(mode) else {
            return;
        };
        let conditional = conditional || inst.unpredictable() || psr.saved && mode.is_none();
        let write = psr.mask.is_some();
        let selected = psr.mask.map_or(u32::MAX, |mask| {
            let mut bits = 0;
            for i in 0..4 {
                if mask & (1 << i) != 0 {
                    bits |= 255 << (i * 8);
                }
            }
            bits
        });
        // CPSR flag fields are already reported by flags().
        let (mut required, mut optional) = if psr.saved {
            (selected, 0)
        } else {
            let mut common = FlagEffects::APSR | if write { E } else { 0 };
            let privileged = MODE | AIF | PAN | if write { 0 } else { E };
            let mut optional = SSBS_DIT;
            match mode {
                Some(Mode::User) => (),
                None => optional |= privileged,
                _ => common |= privileged,
            }
            (selected & common, selected & optional)
        };
        if conditional {
            optional |= required;
            required = 0;
        }
        if let Operand::Register(r) = data {
            if write {
                let source = r.storage(mode);
                RegisterAccess::mask(source, Access::Read, required, emit);
                RegisterAccess::mask(source, Access::ConditionalRead, optional, emit);
            } else {
                emit(RegisterAccess::word(r.storage(mode), true, conditional));
            }
        }
        if !psr.saved {
            if write && (required | optional) & MODE != 0 {
                let value = match data {
                    Operand::Register(r) => self.values.read(RegisterInput::Register(r)),
                    Operand::Immediate(v) => Some(v.value() as u32),
                    _ => unreachable!(),
                };
                self.write_mode(value, conditional || mode.is_none(), emit);
                required &= !MODE;
                optional &= !MODE;
            }
            required &= !FlagEffects::APSR;
            optional &= !FlagEffects::APSR;
        }
        RegisterAccess::mask(
            storage,
            RegisterAccess::direction(write, false),
            required,
            emit,
        );
        RegisterAccess::mask(
            storage,
            RegisterAccess::direction(write, true),
            optional,
            emit,
        );
    }
}
