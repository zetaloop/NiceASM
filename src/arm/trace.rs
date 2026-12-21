/// ETMv4 data widths from TRCIDR2, in bytes (IHI 0064H.b §7.3.34).
#[derive(Clone, Copy)]
pub(crate) enum Width {
    Address,
    Data,
    Context,
    Vmid,
}

impl Width {
    /// Bits always present and bits possibly present in the selected storage.
    pub(crate) fn masks(self, id: Option<u64>) -> (u64, u64) {
        let Some(id) = id else {
            return match self {
                Self::Address | Self::Data => (u32::MAX.into(), u64::MAX),
                Self::Context | Self::Vmid => (0, u32::MAX.into()),
            };
        };
        let field = |start: u32| (id >> start) & 31;
        let bytes = match self {
            Self::Address => field(0).max(field(15)),
            Self::Data => field(20),
            Self::Context => field(5).min(4),
            Self::Vmid => field(10).min(4),
        };
        let mask = if bytes >= 8 {
            u64::MAX
        } else {
            (1 << (8 * bytes)) - 1
        };
        (mask, mask)
    }
}
