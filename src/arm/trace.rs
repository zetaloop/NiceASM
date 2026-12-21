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
    ContextMask(u8),
    VmidMask(u8),
    #[cfg(feature = "aarch64")]
    VmidMask32(u8),
}

impl Width {
    /// Bits always present and bits possibly present in the selected storage.
    pub(crate) fn masks<R>(
        self,
        sizes: R,
        counts: R,
        mut read: impl FnMut(R) -> Option<u64>,
    ) -> (u64, u64) {
        let (register, min, max) = match self {
            Self::ContextMask(first) => return identifiers(first, read(counts), 24, Some(4)),
            Self::VmidMask(first) => {
                let bytes = read(sizes).map(|id| (id >> 10 & 31).min(4));
                return identifiers(first, read(counts), 28, bytes);
            }
            #[cfg(feature = "aarch64")]
            Self::VmidMask32(first) => return identifiers(first, read(counts), 28, Some(4)),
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

fn identifiers(first: u8, counts: Option<u64>, shift: u32, bytes: Option<u64>) -> (u64, u64) {
    let count = counts.map(|id| ((id >> shift) & 15).saturating_sub(first.into()).min(4));
    // Each COMP byte has one mask bit per implemented identifier byte.
    let mask = |count: u64, bytes: u64| {
        let field = (1 << bytes) - 1;
        (0..count).fold(0, |mask, _| mask << 8 | field)
    };
    (
        mask(count.unwrap_or(1), bytes.unwrap_or(2)),
        mask(count.unwrap_or(4), bytes.unwrap_or(4)),
    )
}
