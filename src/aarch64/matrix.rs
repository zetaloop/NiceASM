use super::{Arrangement, Operand};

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
