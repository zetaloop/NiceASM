use super::{Arrangement, Error, Operand, Register, RegisterClass};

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

    pub const fn slice(self, direction: SliceDirection, index: Register, offset: u8) -> TileSlice {
        TileSlice {
            tile: self,
            direction,
            index,
            offset,
            count: 1,
        }
    }
}

impl From<Tile> for Operand {
    fn from(tile: Tile) -> Self {
        Self::Tile(tile)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SliceDirection {
    Horizontal,
    Vertical,
}

/// One or more consecutive rows or columns of a ZA tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileSlice {
    pub tile: Tile,
    pub direction: SliceDirection,
    pub index: Register,
    pub offset: u8,
    pub count: u8,
}

impl From<TileSlice> for Operand {
    fn from(slice: TileSlice) -> Self {
        Self::TileSlice(slice)
    }
}

#[derive(Clone, Copy)]
pub(super) struct TileForm {
    pub element: Arrangement,
    pub start: u8,
    pub mask: u8,
}

impl TileForm {
    pub fn read(self, word: u32) -> Tile {
        Tile {
            number: (word >> self.start) as u8 & self.mask,
            element: self.element,
        }
    }

    pub fn encode(self, tile: Tile) -> Result<(u32, u32), Error> {
        if tile.element != self.element || tile.number > self.mask {
            return Err(Error::Operand);
        }
        Ok((
            u32::from(tile.number) << self.start,
            u32::from(self.mask) << self.start,
        ))
    }
}

pub(super) struct SliceForm {
    pub tile: TileForm,
    pub vertical: u8,
    pub index: (u8, u8, u8),
    pub offset: (u8, u8),
    pub count: u8,
}

impl SliceForm {
    pub fn read(&self, word: u32) -> TileSlice {
        let (shift, mask, base) = self.index;
        let index = Register {
            class: RegisterClass::W,
            number: base + ((word >> shift) as u8 & mask),
        };
        let (shift, mask) = self.offset;
        TileSlice {
            tile: self.tile.read(word),
            direction: if word & (1 << self.vertical) == 0 {
                SliceDirection::Horizontal
            } else {
                SliceDirection::Vertical
            },
            index,
            offset: ((word >> shift) as u8 & mask) * self.count,
            count: self.count,
        }
    }

    pub fn encode(&self, s: TileSlice) -> Result<(u32, u32), Error> {
        let (shift, mask, base) = self.index;
        if s.index.class != RegisterClass::W
            || s.index.number & !mask != base
            || s.count != self.count
            || !s.offset.is_multiple_of(self.count)
        {
            return Err(Error::Operand);
        }
        let offset = s.offset / self.count;
        let (start, limit) = self.offset;
        if offset > limit {
            return Err(Error::Operand);
        }
        let (bits, held) = self.tile.encode(s.tile)?;
        Ok((
            bits | u32::from(s.direction == SliceDirection::Vertical) << self.vertical
                | u32::from(s.index.number & mask) << shift
                | u32::from(offset) << start,
            held | 1 << self.vertical | u32::from(mask) << shift | u32::from(limit) << start,
        ))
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
