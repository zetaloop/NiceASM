use super::{Arrangement, Error, Operand, Register, RegisterClass};
use core::ops::Range;

/// The lookup table register or a slice of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Zt0 {
    Whole,
    ByteOffset(u8),
    VectorLength(u8),
}

impl From<Zt0> for Operand {
    fn from(table: Zt0) -> Self {
        Self::Zt0(table)
    }
}

#[derive(Clone, Copy)]
pub(super) enum TableForm {
    Whole,
    Bytes(u8),
    VectorLength(u8),
}

impl TableForm {
    pub fn read(self, word: u32) -> Zt0 {
        match self {
            Self::Whole => Zt0::Whole,
            Self::Bytes(start) => Zt0::ByteOffset(((word >> start) as u8 & 7) * 8),
            Self::VectorLength(start) => Zt0::VectorLength((word >> start) as u8 & 3),
        }
    }

    pub const fn encode(self, table: Zt0) -> Result<(u32, u32), Error> {
        match (self, table) {
            (Self::Whole, Zt0::Whole) => Ok((0, 0)),
            (Self::VectorLength(start), Zt0::Whole) => Ok((0, 3 << start)),
            (Self::Bytes(start), Zt0::ByteOffset(n)) if n <= 56 && n.is_multiple_of(8) => {
                Ok((((n / 8) as u32) << start, 7 << start))
            }
            (Self::VectorLength(start), Zt0::VectorLength(n)) if n <= 3 => {
                Ok(((n as u32) << start, 3 << start))
            }
            _ => Err(Error::Operand),
        }
    }
}

/// One ZA tile. Its element width determines which rows of the array it occupies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tile {
    number: u8,
    element: Arrangement,
}

impl Tile {
    pub const fn new(number: u8, element: Arrangement) -> Option<Self> {
        use Arrangement::{B, D, H, Q, S};
        if matches!(element, B | H | S | D | Q) && number < element.element_bytes() {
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

    /// Physical ZA row numbers at the specified streaming vector length in bytes.
    pub fn rows(
        self,
        svl_bytes: usize,
    ) -> impl ExactSizeIterator<Item = usize> + DoubleEndedIterator {
        (usize::from(self.number)..svl_bytes).step_by(usize::from(self.element.element_bytes()))
    }

    /// Whether the two tiles contain any of the same ZA rows, at any architectural SVL.
    pub const fn overlaps(self, other: Self) -> bool {
        let a = self.element.element_bytes();
        let b = other.element.element_bytes();
        let stride = if a < b { a } else { b };
        self.number % stride == other.number % stride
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

/// A selection of vectors in ZA, with adjacent vectors in each group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArraySlice {
    pub element: Option<Arrangement>,
    pub index: Register,
    pub offset: u8,
    pub count: u8,
    pub groups: u8,
}

fn byte_runs(
    start: usize,
    stride: usize,
    size: usize,
    count: usize,
) -> impl ExactSizeIterator<Item = Range<usize>> + DoubleEndedIterator {
    (0..count).map(move |i| {
        let pos = start + i * stride;
        pos..pos + size
    })
}

impl TileSlice {
    /// Byte ranges in row-major ZA for a streaming vector length in bytes and the value of the index register.
    pub fn byte_ranges(
        self,
        svl_bytes: usize,
        index: u32,
    ) -> Option<impl ExactSizeIterator<Item = Range<usize>> + DoubleEndedIterator> {
        let bytes = usize::from(self.tile.element.element_bytes());
        let count = usize::from(self.count);
        let dim = svl_bytes / bytes;
        svl_bytes.checked_mul(svl_bytes)?;
        if count == 0
            || dim < count
            || !svl_bytes.is_multiple_of(bytes)
            || !dim.is_multiple_of(count)
        {
            return None;
        }
        let base = (u64::from(index) / count as u64 * count as u64 + u64::from(self.offset))
            % (dim as u64);
        let base = base as usize;
        if base + count > dim {
            return None;
        }
        let stride = bytes * svl_bytes;
        let start = usize::from(self.tile.number) * svl_bytes;
        Some(match self.direction {
            SliceDirection::Horizontal => {
                byte_runs(start + base * stride, stride, svl_bytes, count)
            }
            SliceDirection::Vertical => byte_runs(start + base * bytes, stride, count * bytes, dim),
        })
    }
}

impl ArraySlice {
    /// Byte ranges in row-major ZA for a streaming vector length in bytes and the value of the index register.
    pub fn byte_ranges(
        self,
        svl_bytes: usize,
        index: u32,
    ) -> Option<impl ExactSizeIterator<Item = Range<usize>> + DoubleEndedIterator> {
        let groups = usize::from(self.groups);
        let count = usize::from(self.count);
        svl_bytes.checked_mul(svl_bytes)?;
        if groups == 0 || count == 0 || !svl_bytes.is_multiple_of(groups) {
            return None;
        }
        let stride = svl_bytes / groups;
        if stride < count || !stride.is_multiple_of(count) {
            return None;
        }
        let first = ((u64::from(index) + u64::from(self.offset)) % stride as u64) as usize;
        Some(byte_runs(
            (first - first % count) * svl_bytes,
            stride * svl_bytes,
            count * svl_bytes,
            groups,
        ))
    }
}

impl From<ArraySlice> for Operand {
    fn from(slice: ArraySlice) -> Self {
        Self::ArraySlice(slice)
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

    pub const fn encode(self, tile: Tile) -> Result<(u32, u32), Error> {
        if tile.element as u8 != self.element as u8 || tile.number > self.mask {
            return Err(Error::Operand);
        }
        Ok((
            (tile.number as u32) << self.start,
            (self.mask as u32) << self.start,
        ))
    }
}

#[derive(Clone, Copy)]
pub(super) struct SliceIndex {
    pub index: (u8, u8, u8),
    pub offset: (u8, u8),
    pub count: u8,
}

impl SliceIndex {
    fn read(self, word: u32) -> (Register, u8) {
        let (shift, mask, base) = self.index;
        let index = Register {
            class: RegisterClass::W,
            number: base + ((word >> shift) as u8 & mask),
        };
        let (shift, mask) = self.offset;
        (index, ((word >> shift) as u8 & mask) * self.count)
    }

    const fn encode(self, index: Register, offset: u8, count: u8) -> Result<(u32, u32), Error> {
        let (shift, mask, base) = self.index;
        if !matches!(index.class, RegisterClass::W)
            || index.number & !mask != base
            || count != self.count
            || !offset.is_multiple_of(self.count)
        {
            return Err(Error::Operand);
        }
        let offset = offset / self.count;
        let (start, limit) = self.offset;
        if offset > limit {
            return Err(Error::Operand);
        }
        Ok((
            ((index.number & mask) as u32) << shift | (offset as u32) << start,
            (mask as u32) << shift | (limit as u32) << start,
        ))
    }
}

pub(super) struct SliceForm {
    pub tile: TileForm,
    pub vertical: u8,
    pub index: SliceIndex,
}

impl SliceForm {
    pub fn read(&self, word: u32) -> TileSlice {
        let (index, offset) = self.index.read(word);
        TileSlice {
            tile: self.tile.read(word),
            direction: if word & (1 << self.vertical) == 0 {
                SliceDirection::Horizontal
            } else {
                SliceDirection::Vertical
            },
            index,
            offset,
            count: self.index.count,
        }
    }

    pub const fn encode(&self, s: TileSlice) -> Result<(u32, u32), Error> {
        let (index, index_mask) = pass!(self.index.encode(s.index, s.offset, s.count));
        let (bits, held) = pass!(self.tile.encode(s.tile));
        Ok((
            bits | index
                | ((matches!(s.direction, SliceDirection::Vertical)) as u32) << self.vertical,
            held | index_mask | 1 << self.vertical,
        ))
    }
}

pub(super) struct ArrayForm {
    pub elements: &'static [Option<Arrangement>],
    pub size_bit: u8,
    pub index: SliceIndex,
    pub groups: u8,
}

impl ArrayForm {
    pub fn read(&self, word: u32) -> ArraySlice {
        let (index, offset) = self.index.read(word);
        ArraySlice {
            element: self.elements[((word >> self.size_bit) as usize) & (self.elements.len() - 1)],
            index,
            offset,
            count: self.index.count,
            groups: self.groups,
        }
    }

    pub const fn encode(&self, slice: ArraySlice) -> Result<(u32, u32), Error> {
        if slice.groups != self.groups {
            return Err(Error::Operand);
        }
        let size = locate!(self.elements, |e| Arrangement::same(*e, slice.element));
        let (bits, mask) = pass!(self.index.encode(slice.index, slice.offset, slice.count));
        Ok((
            bits | (size as u32) << self.size_bit,
            mask | ((self.elements.len() - 1) as u32) << self.size_bit,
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
