/// Trace register fields sized by TRCIDR2 and TRCIDR4 (IHI 0064H.b §7.3).
#[derive(Clone, Copy)]
pub(crate) enum Width {
    Address,
    Data,
    Context,
    Vmid,
    Broadcast,
    QFilter,
    IncludeExclude,
    StartStop,
    PeStartStop,
    SingleShot,
    PeInputs,
}

impl Width {
    /// Bits always present and bits possibly present in the selected storage.
    pub(crate) fn masks<R>(
        self,
        sizes: R,
        counts: R,
        read: impl FnOnce(R) -> Option<u64>,
    ) -> (u64, u64) {
        let (register, min, max) = match self {
            Self::Address | Self::Data => (sizes, 32, 64),
            Self::Context | Self::Vmid => (sizes, 0, 32),
            Self::QFilter | Self::SingleShot => (counts, 0, 8),
            // The remaining controls require at least one comparator or pair.
            _ => (counts, 1, 8),
        };
        let Some(id) = read(register) else {
            return (self.mask(min), self.mask(max));
        };
        let field = |start: u32| (id >> start) & 31;
        let count = match self {
            Self::Address => 8 * field(0).max(field(15)),
            Self::Data => 8 * field(20),
            Self::Context => 8 * field(5),
            Self::Vmid => 8 * field(10),
            Self::PeStartStop | Self::PeInputs => id >> 12 & 15,
            _ => id & 15,
        };
        let mask = self.mask(count.min(max));
        (mask, mask)
    }

    fn mask(self, count: u64) -> u64 {
        let low = |n: u64| ((1u128 << n) - 1) as u64;
        let bits = low(count);
        match self {
            Self::Broadcast | Self::QFilter => 1 << 8 | bits,
            Self::IncludeExclude | Self::PeStartStop => bits | bits << 16,
            Self::StartStop => low(2 * count) | low(2 * count) << 16,
            Self::SingleShot => 1 << 24 | bits << 16 | low(2 * count),
            _ => bits,
        }
    }
}
