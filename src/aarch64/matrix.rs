use super::{Arrangement, Error, Operand};

/// One ZA tile. Its element width determines which rows of the array it occupies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tile {
    number: u8,
    element: Arrangement,
}

impl Tile {
    pub const fn new(number: u8, element: Arrangement) -> Option<Self> {
        let count = match element {
            Arrangement::B => 1,
            Arrangement::H => 2,
            Arrangement::S => 4,
            Arrangement::D => 8,
            Arrangement::Q => 16,
            _ => return None,
        };
        if number < count {
            Some(Self { number, element })
        } else {
            None
        }
    }

    pub const fn number(self) -> u8 {
        self.number
    }

    pub const fn element(self) -> Arrangement {
        self.element
    }
}

impl From<Tile> for Operand {
    fn from(tile: Tile) -> Self {
        Self::Tile(tile)
    }
}

/// Set of 64-bit ZA tiles selected by `ZERO`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct TileMask(u8);

impl TileMask {
    const PARTS: [(Arrangement, u8); 4] = [
        (Arrangement::B, 0xff),
        (Arrangement::H, 0x55),
        (Arrangement::S, 0x11),
        (Arrangement::D, 0x01),
    ];

    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub fn from_tiles(tiles: impl IntoIterator<Item = Tile>) -> Result<Self, Error> {
        let mut bits = 0;
        for tile in tiles {
            let (_, mask) = Self::PARTS
                .iter()
                .find(|(e, _)| *e == tile.element)
                .ok_or(Error::Operand)?;
            bits |= mask << tile.number;
        }
        Ok(Self(bits))
    }

    /// The fewest tiles whose union equals the mask, in order of their first physical row.
    pub fn tiles(self) -> impl Iterator<Item = Tile> {
        let mut remaining = self.0;
        core::iter::from_fn(move || {
            if remaining == 0 {
                return None;
            }
            let number = remaining.trailing_zeros() as u8;
            // Wider storage regions contain or are disjoint from every smaller tile.
            Self::PARTS.into_iter().find_map(|(element, mask)| {
                let tile = Tile::new(number, element)?;
                let mask = mask << number;
                if remaining & mask == mask {
                    remaining ^= mask;
                    Some(tile)
                } else {
                    None
                }
            })
        })
    }
}

impl From<TileMask> for Operand {
    fn from(mask: TileMask) -> Self {
        Self::TileMask(mask)
    }
}
