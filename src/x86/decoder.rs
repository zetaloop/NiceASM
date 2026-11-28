use std::{fmt, iter::FusedIterator, mem::MaybeUninit, ops::Range};

use super::generated::{
    decode::{self, ENTRIES, State},
    vex,
};
use super::{Bitness, Code, Instruction, Register};

pub(crate) mod handler;
pub(crate) mod legacy;
mod operands;
pub(crate) use operands::{EvexForm, Pair, Triple, VectorPair, VectorTriple};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    InvalidInstruction,
    NoMoreBytes,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidInstruction => "invalid instruction",
            Self::NoMoreBytes => "incomplete instruction",
        })
    }
}

impl std::error::Error for DecodeError {}

#[derive(Debug, Clone, Copy)]
pub struct DecoderOptions {
    pub pause: bool,
    pub lzcnt: bool,
    pub tzcnt: bool,
    pub mpx: bool,
    pub cet: bool,
    pub cldemote: bool,
    pub prefetchit: bool,
    pub prefetchrst: bool,
    pub wbnoinvd: bool,
    pub ibhf: bool,
    pub apx: bool,
    pub pentium: bool,
    pub short_ud0: bool,
}

impl Default for DecoderOptions {
    fn default() -> Self {
        Self {
            pause: true,
            lzcnt: true,
            tzcnt: true,
            mpx: true,
            cet: true,
            cldemote: true,
            prefetchit: true,
            prefetchrst: true,
            wbnoinvd: true,
            ibhf: true,
            apx: true,
            pentium: false,
            short_ud0: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConstantOffsets {
    pub displacement: Range<u8>,
    pub immediate: Range<u8>,
    pub immediate2: Range<u8>,
}

pub struct Decoder<'a> {
    primary_map: &'static [handler::Handler<u16>; 256],
    data: &'a [u8],
    position: usize,
    window: &'a [u8],
    length: u8,
    start_ip: u64,
    bitness: Bitness,
    pub(super) state: State,
    offsets: ConstantOffsets,
    pub options: DecoderOptions,
}

pub(crate) struct Opcode {
    pub index: u16,
    pub select: u16,
}

const GATHER: u16 = 1 << 1;
const EVEX_MASK: u16 = 1 << 2;
const DISTINCT_REGISTERS: u16 = 1 << 3;
const DISTINCT_DESTINATION: u16 = 1 << 4;

impl<'a> Decoder<'a> {
    pub fn new(bitness: Bitness, data: &'a [u8], ip: u64) -> Self {
        Self {
            primary_map: super::generated::legacy::PRIMARY[bitness as usize],
            data,
            position: 0,
            window: &[],
            length: 0,
            start_ip: ip,
            bitness,
            state: State::default(),
            offsets: ConstantOffsets::default(),
            options: DecoderOptions::default(),
        }
    }

    pub const fn position(&self) -> usize {
        self.position
    }

    pub const fn ip(&self) -> u64 {
        self.start_ip.wrapping_add(self.position as u64)
    }

    pub const fn constant_offsets(&self) -> &ConstantOffsets {
        &self.offsets
    }

    pub fn decode(&mut self) -> Result<Instruction, DecodeError> {
        *self.read_result(&mut MaybeUninit::uninit())
    }

    // Keeping the writer out of line lets decode() forward its return slot.
    #[inline(never)]
    fn read_result<'r>(
        &mut self,
        output: &'r mut MaybeUninit<Result<Instruction, DecodeError>>,
    ) -> &'r Result<Instruction, DecodeError> {
        let result = output.write(Ok(self.start_instruction()));
        if let Ok(instruction) = result
            && let Err(error) = self.read_instruction(instruction)
        {
            *result = Err(error);
        }
        result
    }

    /// Decodes the next instruction into `instruction`.
    ///
    /// On error, the destination's contents are unspecified. The decoder advances as in [`Self::decode`].
    pub fn decode_out(&mut self, instruction: &mut Instruction) -> Result<(), DecodeError> {
        *instruction = self.start_instruction();
        self.read_instruction(instruction)
    }

    #[inline(always)]
    fn start_instruction(&mut self) -> Instruction {
        let remaining = &self.data[self.position..];
        self.window = &remaining[..remaining.len().min(15)];
        self.length = 0;
        self.offsets = ConstantOffsets::default();
        self.state = State {
            mode: self.bitness as u8,
            easz: self.bitness as u8 + 1,
            ..State::default()
        };
        let mut instruction = Instruction::default();
        instruction.set_address_size_bits(self.state.easz);
        instruction
    }

    #[inline(always)]
    fn read_instruction(&mut self, instruction: &mut Instruction) -> Result<(), DecodeError> {
        let result = self.primary(instruction);
        self.position += usize::from(self.length);
        result
    }

    fn read<const N: usize>(&mut self) -> Result<[u8; N], DecodeError> {
        let start = usize::from(self.length);
        let end = start + N;
        let Some(bytes) = self.window.get(start..end) else {
            return Err(self.truncated());
        };
        self.length = end as u8;
        Ok(bytes.try_into().expect("matching byte width"))
    }

    #[cold]
    fn truncated(&mut self) -> DecodeError {
        self.length = self.window.len() as u8;
        if self.length == 15 {
            DecodeError::InvalidInstruction
        } else {
            DecodeError::NoMoreBytes
        }
    }

    #[inline(always)]
    fn byte(&mut self) -> Result<u8, DecodeError> {
        let Some(&byte) = self.window.get(usize::from(self.length)) else {
            return Err(self.truncated());
        };
        self.length += 1;
        Ok(byte)
    }

    fn value(&mut self, width: u8) -> Result<u64, DecodeError> {
        Ok(match width {
            0 => 0,
            8 => u64::from(self.byte()?),
            16 => u64::from(u16::from_le_bytes(self.read()?)),
            32 => u64::from(u32::from_le_bytes(self.read()?)),
            64 => u64::from_le_bytes(self.read()?),
            _ => return Err(DecodeError::InvalidInstruction),
        })
    }

    fn apx(&self) -> bool {
        self.bitness == Bitness::Bits64 && self.options.apx
    }

    fn extended(&mut self, first: u8, instruction: &mut Instruction) -> Result<(), DecodeError> {
        if self.state.rex != 0 || self.state.prefix66 != 0 || instruction.repeat_prefix() != 0 {
            return Err(DecodeError::InvalidInstruction);
        }
        if first == 0x62 {
            return self.evex(instruction);
        }
        if first == 0xc5 {
            let p0 = self.byte()?;
            self.state.vexvalid = 1;
            self.state.map = 1;
            self.state.reg_ext = (!p0 >> 4) & 8;
            self.state.vvvv = (!p0 >> 3) & 15;
            self.state.vl = (p0 >> 2) & 1;
            self.state.pp = p0 & 3;
        } else {
            let [p0, p1] = self.read()?;
            let long = self.bitness == Bitness::Bits64;
            self.state.reg_ext = (!p0 >> 4) & 8;
            self.state.index_ext = (!p0 >> 3) & 8;
            self.state.base_ext = if long { (!p0 >> 2) & 8 } else { 0 };
            self.state.rexw = p1 >> 7;
            self.state.vvvv = (!p1 >> 3) & 15;
            self.state.pp = p1 & 3;
            self.state.vexvalid = if first == 0x8f {
                // AMD APM vol. 3, table 1-18: encoded R/X must be one outside 64-bit mode; B is ignored.
                if self.bitness != Bitness::Bits64 && p0 & 0xc0 != 0xc0 {
                    return Err(DecodeError::InvalidInstruction);
                }
                3
            } else {
                1
            };
            self.state.map = p0 & 31;
            self.state.vl = (p1 >> 2) & 1;
        }
        let key = (self.state.pp << 2) | (self.state.vl << 1) | self.state.rexw;
        let page = vex::page(self.state.vexvalid, self.state.map, key)
            .ok_or(DecodeError::InvalidInstruction)?;
        let op = self.byte()?;
        self.vex(vex::opcode(page, op), instruction)
    }

    fn evex(&mut self, instruction: &mut Instruction) -> Result<(), DecodeError> {
        let start = usize::from(self.length);
        let [p0, p1, p2, ref rest @ ..] = self.window[start..] else {
            return Err(self.truncated());
        };
        self.length += 3;
        let long = self.bitness == Bitness::Bits64;
        let apx = self.apx();
        if p2 & 0x87 == 0x80 || (!long && p2 & 8 == 0) {
            return Err(DecodeError::InvalidInstruction);
        }
        let map = p0 & if apx { 7 } else { 15 };
        let key = ((p1 & 3) << 1) | (p1 >> 7);
        let page = decode::page(2, map, key).ok_or(DecodeError::InvalidInstruction)?;
        let [op, modrm, ..] = *rest else {
            return Err(self.truncated());
        };
        self.length += 2;
        let opcode = decode::opcode(page, op);
        self.state.vexvalid = 2;
        self.state.reg_ext = ((!p0 >> 4) & 8) | if long { !p0 & 16 } else { 0 };
        self.state.index_ext = (!p0 >> 3) & 8;
        self.state.base_ext = if long { (!p0 >> 2) & 8 } else { 0 };
        self.state.vector_rm_ext = self.state.base_ext | (self.state.index_ext << 1);
        self.state.rexw = p1 >> 7;
        self.state.osz = u8::from(p1 & 3 == 1);
        self.state.vvvv = ((!p1 >> 3) & 15) | ((!p2 & 8) << 1);
        self.state.ubit = (p1 >> 2) & 1;
        self.state.zeroing = p2 >> 7;
        self.state.llrc = (p2 >> 5) & 3;
        self.state.vl = self.state.llrc;
        self.state.bcrc = (p2 >> 4) & 1;
        self.state.mask = p2 & 7;
        if apx {
            self.state.base_ext |= (p0 & 8) << 1;
            self.state.nd = self.state.bcrc;
            self.state.nf = (p2 >> 2) & 1;
            if map == 4 {
                self.state.scc = p2 & 15;
            }
        }
        self.osz_nonterm()?;
        self.modrm(modrm, true)?;
        if self.state.llrc == 3 && (self.state.r#mod != 3 || self.state.bcrc == 0) {
            return Err(DecodeError::InvalidInstruction);
        }
        if self.state.r#mod != 3 && self.apx() {
            self.state.index_ext |= (self.state.ubit ^ 1) << 4;
            self.state.ubit = 1;
        }
        let index = decode::SELECT[usize::from(opcode.select)](self, opcode.index);
        let entry = ENTRIES
            .get(index.wrapping_sub(1) as usize)
            .ok_or(DecodeError::InvalidInstruction)?;
        entry.run(self, (), instruction)
    }

    #[inline(always)]
    fn read_modrm(&mut self, kind: u8) -> Result<(), DecodeError> {
        if kind != 0 && !(kind == 3 && self.options.short_ud0) {
            let byte = self.byte()?;
            self.modrm(byte, kind != 2)?;
        }
        Ok(())
    }

    #[inline(always)]
    fn modrm(&mut self, byte: u8, addressing: bool) -> Result<(), DecodeError> {
        self.state.r#mod = byte >> 6;
        self.state.reg = (byte >> 3) & 7;
        self.state.rm = byte & 7;
        if addressing && byte < 0xc0 && byte & 7 == 4 && self.state.easz != 1 {
            self.state.sib = self.byte()?;
        }
        Ok(())
    }

    pub(super) fn next_ip(&self) -> u64 {
        self.ip().wrapping_add(u64::from(self.length))
    }

    pub(super) fn immediate<const EXPLICIT: bool>(&mut self) -> Result<(), DecodeError> {
        let width = self.state.imm_width;
        if width != 0 {
            let start = self.length;
            let value = self.value(width)?;
            if EXPLICIT {
                self.offsets.immediate = start..self.length;
            }
            self.state.esrc = (value as u8) >> 4;
            self.state.uimm0 = if self.state.imm0signed != 0 {
                sign_extend(value, width) as u64
            } else {
                value
            };
        }
        Ok(())
    }

    pub(super) fn validate_registers(
        &self,
        flags: u16,
        instruction: &Instruction,
        slots: &[usize],
    ) -> Result<(), DecodeError> {
        let mut registers = slots.iter().map(|&i| instruction.registers[i]);
        let first = registers.next();
        let second = registers.next();
        let third = registers.next();
        if flags & GATHER != 0 {
            let index = instruction.index.enclosing(self.bitness);
            if first.is_some_and(|register| register.enclosing(self.bitness) == index)
                || (flags & EVEX_MASK == 0
                    && (second.is_some_and(|register| register.enclosing(self.bitness) == index)
                        || first.zip(second).is_some_and(|(a, b)| {
                            a.enclosing(self.bitness) == b.enclosing(self.bitness)
                        })))
            {
                return Err(DecodeError::InvalidInstruction);
            }
        }
        if flags & (DISTINCT_REGISTERS | DISTINCT_DESTINATION) != 0
            && (first.zip(second).is_some_and(|(a, b)| a == b)
                || first.zip(third).is_some_and(|(a, b)| a == b)
                || (flags & DISTINCT_REGISTERS != 0
                    && second.zip(third).is_some_and(|(a, b)| a == b)))
        {
            return Err(DecodeError::InvalidInstruction);
        }
        Ok(())
    }
}

impl Iterator for Decoder<'_> {
    type Item = Result<Instruction, DecodeError>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.position >= self.data.len() {
            return None;
        }
        let result = self.decode();
        if result.is_err() {
            std::hint::cold_path();
        }
        Some(result)
    }
}

impl FusedIterator for Decoder<'_> {}

fn sign_extend(value: u64, width: u8) -> i64 {
    ((value << (64 - width)) as i64) >> (64 - width)
}

impl State {
    pub(super) fn disp8_scale(&self) -> i64 {
        if self.nelem == 0 {
            1
        } else {
            (i64::from(self.nelem) * i64::from(self.element_size)) >> 3
        }
    }
}
