use core::{fmt, ops::Range};

use super::{Bitness, DecodeError, Decoder, DecoderOptions, Instruction, legacy};
use crate::x86::{EncodeError, Error, generated};

mod edit;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldKind {
    /// One prefix, including its payload bytes.
    Prefix,
    /// The bytes selecting a legacy opcode map.
    Escape,
    Opcode,
    ModRm,
    Sib,
    Displacement,
    /// An immediate field encoding a literal, a register number, or both.
    Immediate,
    Immediate2,
}

/// A field in byte order, at `offset` from the start of the instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodingField<B> {
    pub kind: FieldKind,
    pub offset: usize,
    pub bytes: B,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditError {
    Decode(DecodeError),
    Operand(Error),
    Encode(EncodeError),
    Layout,
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decode(err) => fmt::Display::fmt(err, f),
            Self::Operand(err) => fmt::Display::fmt(err, f),
            Self::Encode(err) => fmt::Display::fmt(err, f),
            Self::Layout => f.write_str("instruction field layout changed"),
        }
    }
}

impl core::error::Error for EditError {}

/// An instruction together with its original encoding and decoding context.
#[derive(Debug, Clone)]
pub struct Decoded {
    instruction: Instruction,
    ip: u64,
    bitness: Bitness,
    options: DecoderOptions,
    bytes: [u8; 15],
    len: u8,
    fields: [Option<FieldKind>; 15],
}

impl Decoder<'_> {
    pub fn decode_record(&mut self) -> Result<Decoded, DecodeError> {
        let ip = self.ip();
        let mut instruction = self.start_instruction();
        self.read_instruction(&mut instruction)?;
        let raw = &self.window[..usize::from(self.length)];
        let mut bytes = [0; 15];
        bytes[..raw.len()].copy_from_slice(raw);
        Ok(Decoded {
            instruction,
            ip,
            bitness: self.bitness,
            options: self.options,
            bytes,
            len: self.length,
            fields: self.field_starts(raw),
        })
    }

    fn field_starts(&self, bytes: &[u8]) -> [Option<FieldKind>; 15] {
        use FieldKind::*;
        let mut fields = [None; 15];
        let mut n = 0;
        while generated::legacy::is_prefix(bytes[n], self.bitness == Bitness::Bits64) {
            fields[n] = Some(Prefix);
            n += 1;
        }
        let lead = bytes[n];
        let vector = matches!(lead, 0x62 | 0x8f | 0xc4 | 0xc5)
            && legacy::is_vector(lead, bytes.get(n + 1), self.bitness);
        let mut trailing = false;
        if vector {
            fields[n] = Some(Prefix);
            n += match lead {
                0xc5 => 2,
                0x62 => 4,
                _ => 3,
            };
        } else if lead == 0xd5 && self.apx() {
            fields[n] = Some(Prefix);
            n += 2;
        } else if lead == 0x0f {
            fields[n] = Some(Escape);
            let map = legacy::escape_map(bytes[n + 1]);
            trailing = map == 4;
            n += 1 + usize::from(map != 1);
        }
        let end = bytes.len() - usize::from(trailing);
        fields[if trailing { end } else { n }] = Some(Opcode);
        n += usize::from(!trailing);

        let constants = [
            (&self.offsets.displacement, Displacement),
            (&self.offsets.immediate, Immediate),
            (&self.offsets.immediate2, Immediate2),
        ];
        let first = constants
            .iter()
            .find(|(r, _)| !r.is_empty())
            .map_or(end, |(r, _)| usize::from(r.start));
        if n < first {
            fields[n] = Some(ModRm);
            n += 1;
            // A vector register selector can follow ModRM even in a register-only form.
            let sib = if vector {
                self.state.r#mod != 3 && self.state.rm == 4 && self.state.easz != 1
            } else {
                n < first
            };
            if sib {
                fields[n] = Some(Sib);
                n += 1;
            }
        }
        for (r, kind) in constants {
            if !r.is_empty() {
                fields[usize::from(r.start)] = Some(kind);
                n = usize::from(r.end);
            }
        }
        if n < end {
            fields[n] = Some(Immediate);
        }
        fields
    }
}

impl Decoded {
    pub const fn instruction(&self) -> &Instruction {
        &self.instruction
    }

    pub const fn ip(&self) -> u64 {
        self.ip
    }

    pub const fn bitness(&self) -> Bitness {
        self.bitness
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }

    fn ranges(&self) -> impl Iterator<Item = (FieldKind, Range<usize>)> {
        let len = usize::from(self.len);
        let mut starts = self.fields[..len]
            .iter()
            .enumerate()
            .filter_map(|(offset, &kind)| Some((offset, kind?)))
            .peekable();
        core::iter::from_fn(move || {
            let (start, kind) = starts.next()?;
            Some((kind, start..starts.peek().map_or(len, |&(end, _)| end)))
        })
    }

    pub fn encoding(&self) -> impl Iterator<Item = EncodingField<&[u8]>> {
        self.ranges().map(|(kind, range)| EncodingField {
            kind,
            offset: range.start,
            bytes: &self.bytes[range],
        })
    }

    /// Edits the physical fields together. The instruction length and field positions are fixed.
    pub fn set_fields(
        &mut self,
        mut edit: impl FnMut(EncodingField<&mut [u8]>),
    ) -> Result<(), EditError> {
        let mut bytes = self.bytes;
        for (kind, range) in self.ranges() {
            edit(EncodingField {
                kind,
                offset: range.start,
                bytes: &mut bytes[range],
            });
        }
        *self = self.reinterpret(&bytes)?;
        Ok(())
    }

    fn reinterpret(&self, bytes: &[u8; 15]) -> Result<Self, EditError> {
        let mut decoder = Decoder::new(self.bitness, &bytes[..usize::from(self.len)], self.ip);
        decoder.options = self.options;
        let result = decoder.decode_record().map_err(EditError::Decode)?;
        if result.len != self.len || result.fields != self.fields {
            return Err(EditError::Layout);
        }
        Ok(result)
    }
}
