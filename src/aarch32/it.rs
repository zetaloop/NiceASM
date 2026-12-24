use super::Condition;

/// The part of ITSTATE relevant to one instruction.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ItSlot {
    #[default]
    Outside,
    Inside(Condition),
    Last(Condition),
}

impl ItSlot {
    pub const fn condition(self) -> Option<Condition> {
        match self {
            Self::Outside => None,
            Self::Inside(c) | Self::Last(c) => Some(c),
        }
    }
}

/// The current and remaining Thumb conditions in architectural ITSTATE order.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ItState(pub(super) u8);

impl ItState {
    /// Builds the initial ITSTATE from an IT mnemonic and its first condition.
    pub const fn from_name(name: &str, condition: Condition) -> Option<Self> {
        let bytes = name.as_bytes();
        if bytes.len() < 2 || bytes.len() > 5 || !bytes.split_at(2).0.eq_ignore_ascii_case(b"it") {
            return None;
        }
        let mut state = (condition as u8) << 4 | (1 << (5 - bytes.len()));
        let mut i = 2;
        while i < bytes.len() {
            let bit = match bytes[i].to_ascii_lowercase() {
                b't' => condition as u8 & 1,
                b'e' => 1 - (condition as u8 & 1),
                _ => return None,
            };
            state |= bit << (5 - i);
            i += 1;
        }
        let it = Self(state);
        if it.valid() { Some(it) } else { None }
    }

    pub(super) fn after(self, code: Option<super::Code>, word: u32) -> Self {
        if code == Some(super::Code::IT_T1) {
            Self(word as u8)
        } else {
            self.advance()
        }
    }

    // After the initial condition, each slot contributes its polarity bit.
    #[cfg(feature = "alloc")]
    pub(super) fn recover(slots: impl Iterator<Item = ItSlot>) -> Option<Self> {
        let mut bits = 0;
        for (i, slot) in slots.take(4).enumerate() {
            let c = slot.condition()? as u8;
            if i == 0 {
                bits = c << 4;
            } else {
                bits |= (c & 1) << (4 - i);
            }
            if matches!(slot, ItSlot::Last(_)) {
                return Some(Self(bits | (8 >> i)));
            }
        }
        None
    }

    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn slot(self) -> ItSlot {
        let c = Condition::ALL[(self.0 >> 4) as usize];
        match self.0 & 15 {
            0 => ItSlot::Outside,
            8 => ItSlot::Last(c),
            _ => ItSlot::Inside(c),
        }
    }

    pub const fn advance(self) -> Self {
        if self.0 & 7 == 0 {
            Self(0)
        } else {
            Self((self.0 & 0xe0) | ((self.0 << 1) & 31))
        }
    }

    /// Whether this state can occur outside a block or after a valid IT instruction.
    pub const fn valid(self) -> bool {
        let mask = self.0 & 15;
        match self.0 >> 4 {
            _ if mask == 0 => self.0 == 0,
            14 => mask.is_power_of_two(),
            15 => false,
            _ => true,
        }
    }
}
