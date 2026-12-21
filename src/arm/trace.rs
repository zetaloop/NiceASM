/// Trace register fields sized by TRCIDR2–4 (IHI 0064H.b §7.3).
#[derive(Clone, Copy)]
pub(crate) enum Width {
    Address,
    Attributes(u8),
    #[cfg(feature = "aarch64")]
    EteAttributes(Option<bool>),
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
        [sizes, levels, counts]: [R; 3],
        mut read: impl FnMut(R) -> Option<u64>,
    ) -> (u64, u64) {
        let (register, min, max) = match self {
            Self::Attributes(index) => {
                let counts = read(counts);
                let (mut certain, mut possible) = attributes(counts, read(levels));
                let mut data = 0;
                if counts.is_none_or(|v| v & 0x100 != 0) {
                    data |= 3;
                    let wide = read(sizes).map(|v| v >> 15 & 31 == 8);
                    if wide != Some(false) {
                        possible |= 1 << 21;
                    }
                    if wide == Some(true) && counts.is_some() {
                        certain |= 1 << 21;
                    }
                }
                // Only the lower address comparator in a pair selects a data value (§4.2).
                if index & 1 == 0 && counts.is_none_or(|v| v >> 4 & 15 > u64::from(index / 2)) {
                    data |= 0x1f0000;
                }
                if counts.is_some() {
                    certain |= data;
                }
                return (certain, possible | data);
            }
            #[cfg(feature = "aarch64")]
            Self::EteAttributes(rme) => {
                let (mut certain, mut possible) = attributes(read(counts), read(levels));
                if rme != Some(false) {
                    possible |= 7 << 16;
                }
                if rme == Some(true) {
                    certain |= 7 << 16;
                }
                return (certain, possible);
            }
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

fn attributes(counts: Option<u64>, levels: Option<u64>) -> (u64, u64) {
    let levels = levels.map(|v| v >> 8 & 0x7f00);
    let context = counts.map(|v| {
        let cid = v >> 24 & 15;
        let vmid = v >> 28 & 15;
        let index = cid.max(vmid).min(8).next_power_of_two() - 1;
        index << 4 | u64::from(vmid != 0) << 3 | u64::from(cid != 0) << 2
    });
    (
        levels.unwrap_or(0) | context.unwrap_or(0),
        levels.unwrap_or(0x7f00) | context.unwrap_or(0x7c),
    )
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
