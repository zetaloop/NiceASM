use super::super::{BankedReg as Bank, Mode::*, Psr, Register, Storage};
use super::{Effects, Environment, Mode, Operand, RegisterAccess};

#[derive(Default)]
struct Paths {
    transfer: bool,
    skip: bool,
    unknown: bool,
}

impl Bank {
    fn members(mut bits: u64) -> impl Iterator<Item = Self> {
        core::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let b = Self(bits.trailing_zeros() as u8);
            bits &= bits - 1;
            Some(b)
        })
    }

    fn current(self, mode: Mode) -> bool {
        let target = Storage::Banked(self);
        match self.bits() {
            0..=4 | 8..=12 => Register::ALL[8 + (self.bits() & 7) as usize].storage(mode) == target,
            32.. => Psr::SPSR.storage(mode) == Some(target),
            _ => Register::SP.storage(mode) == target || Register::LR.storage(mode) == target,
        }
    }

    fn paths(self, env: Environment, mode: Mode) -> Paths {
        let current = self.current(mode);
        let mut p = Paths::default();
        if mode == User || current {
            p.skip = true;
            p.unknown = current;
        } else if matches!(self, Self::SP_MON | Self::LR_MON | Self::SPSR_MON) {
            p.skip = mode == Hyp || env.secure != Some(true);
            p.transfer = mode != Hyp && env.secure != Some(false) && env.el3_aarch32 != Some(false);
        } else {
            p.transfer = match self {
                Self::SP_HYP | Self::SPSR_HYP => mode == Monitor,
                Self::ELR_HYP => matches!(mode, Monitor | Hyp),
                _ => true,
            };
            p.skip = !p.transfer;
        }
        p
    }
}

impl<V, C: ?Sized> Effects<'_, V, C> {
    pub(super) fn banked(&self, conditional: bool) -> impl Iterator<Item = RegisterAccess> {
        let (reg, bank, load) = match (self.instruction.operand(0), self.instruction.operand(1)) {
            (Some(Operand::Register(r)), Some(Operand::Banked(b))) => (r, b, true),
            (Some(Operand::Banked(b)), Some(Operand::Register(r))) => (r, b, false),
            _ => unreachable!(),
        };
        let mut active = None;
        let mut targets = 0u64;
        let bit = 1u64 << bank.bits();
        let named = Bank::ALLOCATED & bit != 0;
        let candidates = if named {
            bit
        } else {
            Bank::ALLOCATED & (u64::from(u32::MAX) << (bank.bits() & 32))
        };
        let mut maybe = conditional || !named;
        // K1.1.33.6 also allows an inaccessible current register to become UNKNOWN.
        for mode in self.env.modes() {
            let mut source = false;
            for candidate in Bank::members(candidates) {
                let p = candidate.paths(self.env, mode);
                maybe |= p.skip;
                if p.transfer || (!load && p.unknown) {
                    targets |= 1 << candidate.bits();
                }
                source |= p.transfer || (load && p.skip);
            }
            if source {
                let storage = reg.storage(mode);
                active = Some(match active {
                    Some(previous) if previous != storage => Storage::Register(reg),
                    _ => storage,
                });
            }
        }
        active
            .into_iter()
            .map(move |s| RegisterAccess::word(s, load, maybe))
            .chain(
                Bank::members(targets)
                    .map(move |r| RegisterAccess::word(Storage::Banked(r), !load, maybe)),
            )
    }
}
