use crate::x86::CodeMode;
use core::{fmt, ops::Range};

use super::{Bitness, DecodeError, Decoder, DecoderOptions, Instruction, legacy};
use crate::x86::{
    Code, EncodeError, Encoded, Error, Feature, Register, Requirements,
    encoder::{branch_form, relative::Reach},
    generated,
};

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
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Record {
    instruction: Instruction,
    ip: u64,
    mode: CodeMode,
    options: DecoderOptions,
    bytes: [u8; 15],
    len: u8,
    fields: [Option<FieldKind>; 15],
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AddressKind {
    Relative(u8),
    Absolute,
    #[cfg(feature = "alloc")]
    SignExtended,
}

pub(crate) enum AddressRange {
    Relative(Reach),
    Absolute(u64, u64),
}

#[derive(Clone, Copy)]
pub(crate) struct AddressField {
    offset: u8,
    width: u8,
    kind: AddressKind,
}

impl AddressField {
    #[cfg(feature = "alloc")]
    pub(crate) fn new(offset: u8, width: u8, kind: AddressKind) -> Self {
        Self {
            offset,
            width,
            kind,
        }
    }

    pub(crate) fn range(self, len: u8, mask: u64) -> AddressRange {
        match self.kind {
            AddressKind::Relative(bits) => {
                AddressRange::Relative(Reach::new(len, self.width, bits))
            }
            AddressKind::Absolute => {
                AddressRange::Absolute(0, mask.min(u64::MAX >> (64 - 8 * self.width)))
            }
            #[cfg(feature = "alloc")]
            AddressKind::SignExtended => AddressRange::Absolute(
                if mask == u64::MAX { i32::MIN as u64 } else { 0 },
                mask.min(i32::MAX as u64),
            ),
        }
    }

    pub(crate) fn write(&self, bytes: &mut [u8], ip: u64, target: u64) -> Result<(), EncodeError> {
        let value = match self.range(bytes.len() as u8, u64::MAX) {
            AddressRange::Relative(reach) => {
                reach.delta(ip, target).ok_or(EncodeError::Displacement)?
            }
            AddressRange::Absolute(min, max) => {
                if target.wrapping_sub(min) > max.wrapping_sub(min) {
                    return Err(EncodeError::Displacement);
                }
                target
            }
        };
        let start = usize::from(self.offset);
        let n = usize::from(self.width);
        bytes[start..start + n].copy_from_slice(&value.to_le_bytes()[..n]);
        Ok(())
    }
}

struct Head {
    prefixes: usize,
    lead: Option<FieldKind>,
    map: Option<u8>,
    opcode: usize,
    operands: usize,
}

impl Head {
    fn read(bytes: &[u8], bitness: Bitness, apx: bool) -> Self {
        let prefixes = bytes
            .iter()
            .take_while(|&&b| generated::legacy::is_prefix(b, bitness == Bitness::Bits64))
            .count();
        let n = prefixes;
        let (lead, map, body) = match bytes[n] {
            b @ (0x62 | 0x8f | 0xc4 | 0xc5) if legacy::is_vector(b, bytes.get(n + 1), bitness) => (
                Some(FieldKind::Prefix),
                None,
                n + match b {
                    0xc5 => 2,
                    0x62 => 4,
                    _ => 3,
                },
            ),
            0xd5 if apx => (Some(FieldKind::Prefix), Some(bytes[n + 1] >> 7), n + 2),
            0x0f => {
                let m = legacy::escape_map(bytes[n + 1]);
                (
                    Some(FieldKind::Escape),
                    Some(m as u8),
                    n + 1 + usize::from(m != 1),
                )
            }
            _ => (None, Some(0), n),
        };
        let trailing = map == Some(4);
        Self {
            prefixes,
            lead,
            map,
            opcode: if trailing { bytes.len() - 1 } else { body },
            operands: body + usize::from(!trailing),
        }
    }
}

impl Decoder<'_> {
    pub fn decode_record(&mut self) -> Result<Record, DecodeError> {
        let ip = self.ip();
        let mut instruction = self.start_instruction();
        self.read_instruction(&mut instruction)?;
        let raw = &self.window[..usize::from(self.length)];
        let mut bytes = [0; 15];
        bytes[..raw.len()].copy_from_slice(raw);
        Ok(Record {
            instruction,
            ip,
            mode: self.mode,
            options: self.options,
            bytes,
            len: self.length,
            fields: self.field_starts(raw),
        })
    }

    fn field_starts(&self, bytes: &[u8]) -> [Option<FieldKind>; 15] {
        use FieldKind::*;
        let mut fields = [None; 15];
        let head = Head::read(bytes, self.bitness(), self.apx());
        fields[..head.prefixes].fill(Some(Prefix));
        fields[head.prefixes] = head.lead;
        fields[head.opcode] = Some(Opcode);
        let end = bytes.len() - usize::from(head.map == Some(4));
        let mut n = head.operands;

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
            let sib = if head.map.is_none() {
                self.state.has_sib()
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

pub(crate) fn requirements(
    bitness: Bitness,
    bytes: &[u8],
    code: Code,
    options: DecoderOptions,
    mut matches: impl FnMut(DecoderOptions) -> bool,
) -> Requirements {
    let head = Head::read(bytes, bitness, bitness == Bitness::Bits64 && options.apx);
    let mr = bytes.get(head.operands).copied().unwrap_or(0);
    let mut result = Requirements::new(code, bitness, mr);
    let (mut first, mut last) = (0, 0);
    let mut required = None;
    let mut osz = 0;
    for &byte in &bytes[..head.prefixes] {
        osz |= u8::from(byte == 0x66);
        match byte {
            b @ (0xf2 | 0xf3) => {
                last = b & 3;
                if first == 0 {
                    first = last
                }
            }
            0x64..=0x67 if bitness == Bitness::Bits16 => required = Some(Feature::I386),
            _ => {}
        }
    }
    let mut w = u8::from(
        bitness == Bitness::Bits64
            && bytes[..head.prefixes]
                .last()
                .is_some_and(|b| matches!(b, 0x48..=0x4f)),
    );
    if bitness == Bitness::Bits64 && head.lead == Some(FieldKind::Prefix) {
        match bytes[head.prefixes] {
            0xd5 => {
                required = Some(Feature::APX_F);
                w = (bytes[head.prefixes + 1] >> 3) & 1;
            }
            0x62 => {
                let p = &bytes[head.prefixes + 1..];
                if p[0] & 8 != 0
                    || mr < 0xc0 && p[1] & 4 == 0
                    || code
                        .evex_form()
                        .expect("EVEX encoding")
                        .requires_apx(p[0] & 16 == 0, p[2] & 8 == 0)
                {
                    required = Some(Feature::APX_F);
                }
            }
            _ => {}
        }
    }
    let rule = |rep| {
        if head.map.is_some() {
            generated::legacy::recognition(code, bitness as u8 * 2 + osz + 2 * w, rep, mr)
        } else {
            (&[][..], 1)
        }
    };
    let end = rule(last);
    let begin = if first != last {
        result.add(Feature::FIRST_REPEAT);
        rule(first)
    } else {
        end
    };
    for &f in end.0.iter().chain(begin.0) {
        result.add(f);
    }
    if let Some(f) = required {
        result.add(f);
    }
    result.resolve(|features, values| {
        let value = |f| {
            values
                & (1 << features
                    .iter()
                    .position(|&a| a == f)
                    .expect("selected feature"))
                != 0
        };
        if required.is_some_and(|f| !value(f)) {
            return false;
        }
        let earliest = first != last && value(Feature::FIRST_REPEAT);
        let (keys, mask) = if earliest { begin } else { end };
        let state = keys
            .iter()
            .enumerate()
            .fold(0, |s, (j, &f)| s | (usize::from(value(f)) << j));
        if mask & (1 << state) == 0 {
            return false;
        }
        if first != last && earliest != options.first_repeat {
            let mut target = options;
            target.first_repeat = earliest;
            for &f in keys {
                generated::cpu::configure(f, &mut target, value(f));
            }
            return matches(target);
        }
        true
    });
    result
}

impl Record {
    pub const fn instruction(&self) -> &Instruction {
        &self.instruction
    }

    pub const fn ip(&self) -> u64 {
        self.ip
    }

    pub const fn mode(&self) -> CodeMode {
        self.mode
    }

    pub const fn bitness(&self) -> Bitness {
        self.mode.bitness()
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }

    /// Re-encodes this record at a new address while retaining its original fields.
    pub fn encode(&self, ip: u64) -> Result<Encoded, EncodeError> {
        let mut bytes = self.bytes;
        if let Some((target, field)) = self.address_field() {
            field.write(&mut bytes[..usize::from(self.len)], ip, target)?;
        }
        Ok(Encoded::from_bytes(&bytes[..usize::from(self.len)]))
    }

    pub(crate) fn address_field(&self) -> Option<(u64, AddressField)> {
        let inst = &self.instruction;
        let (target, ip_bits) = if let Some(target) = inst.near_branch_target() {
            let bits = branch_form(inst.code()).map(|form| {
                let [normal, overridden] = form.target_widths(self.bitness());
                if normal != overridden
                    && self
                        .encoding()
                        .take_while(|f| f.kind == FieldKind::Prefix)
                        .any(|f| f.bytes == [0x66])
                {
                    overridden
                } else {
                    normal
                }
            });
            (target, bits)
        } else {
            (
                inst.ip_relative_memory_address()?,
                Some(if inst.base == Register::EIP { 32 } else { 64 }),
            )
        };
        Some((
            target,
            self.displacement_field(ip_bits.map_or(AddressKind::Absolute, AddressKind::Relative)),
        ))
    }

    pub(crate) fn displacement_field(&self, kind: AddressKind) -> AddressField {
        let r = self
            .range(FieldKind::Displacement)
            .expect("recorded address field");
        AddressField {
            offset: r.start as u8,
            width: r.len() as u8,
            kind,
        }
    }

    /// CPU requirements of these bytes at the recorded code width, including opcode aliases.
    pub fn requirements(&self) -> Requirements {
        requirements(
            self.bitness(),
            self.bytes(),
            self.instruction.code(),
            self.options,
            |options| {
                if options == self.options {
                    return true;
                }
                let mut decoder = Decoder::new(self.mode, self.bytes(), self.ip);
                decoder.options = options;
                decoder.decode() == Ok(self.instruction) && decoder.position() == self.bytes().len()
            },
        )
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

    fn range(&self, kind: FieldKind) -> Option<Range<usize>> {
        self.ranges().find(|(k, _)| *k == kind).map(|(_, r)| r)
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
        let mut decoder = Decoder::new(self.mode, &bytes[..usize::from(self.len)], self.ip);
        decoder.options = self.options;
        let result = decoder.decode_record().map_err(EditError::Decode)?;
        if result.len != self.len || result.fields != self.fields {
            return Err(EditError::Layout);
        }
        Ok(result)
    }
}
