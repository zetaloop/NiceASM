use std::{fmt, iter::FusedIterator, ops::Range};

use super::generated::decode::{self, ENTRIES, State};
use super::{Bitness, Code, Instruction, Register};

mod operands;
pub(crate) use operands::{FormTable, IntegerForm, VectorForm};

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
    data: &'a [u8],
    position: usize,
    start: usize,
    end: usize,
    ip: u64,
    bitness: Bitness,
    pub(super) state: State,
    offsets: ConstantOffsets,
    pub options: DecoderOptions,
}

pub(crate) struct Entry {
    pub code: Code,
    pub widths: u16,
    pub layout: u16,
    pub decode: fn(&mut Decoder<'_>, &Entry, &mut Instruction) -> Result<Code, DecodeError>,
    pub flags: u16,
}

pub(crate) struct Opcode {
    pub modrm: u8,
    pub forms: FormTable,
    pub index: u16,
    pub select: Option<fn(&Decoder<'_>, u16) -> u16>,
}

const LOCKED: u16 = 1;
const GATHER: u16 = 1 << 1;
const EVEX_MASK: u16 = 1 << 2;
const DISTINCT_REGISTERS: u16 = 1 << 3;
const DISTINCT_DESTINATION: u16 = 1 << 4;
const NO_RIP_RELATIVE: u16 = 1 << 5;
const MANDATORY_REP: u16 = 1 << 6;

impl<'a> Decoder<'a> {
    pub fn new(bitness: Bitness, data: &'a [u8], ip: u64) -> Self {
        Self {
            data,
            position: 0,
            start: 0,
            end: 0,
            ip,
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
        self.ip
    }

    pub const fn constant_offsets(&self) -> &ConstantOffsets {
        &self.offsets
    }

    pub fn decode(&mut self) -> Result<Instruction, DecodeError> {
        self.start = self.position;
        self.end = self.position + (self.data.len() - self.position).min(15);
        self.offsets = ConstantOffsets::default();
        self.state = State {
            mode: self.bitness as u8,
            smode: self.bitness as u8,
            scale: 1,
            ..State::default()
        };
        let result = self.instruction();
        self.ip = self.ip.wrapping_add((self.position - self.start) as u64);
        result
    }

    fn read<const N: usize>(&mut self) -> Result<[u8; N], DecodeError> {
        if N > self.end - self.position {
            self.position = self.end;
            return Err(if self.end - self.start == 15 {
                DecodeError::InvalidInstruction
            } else {
                DecodeError::NoMoreBytes
            });
        }
        let end = self.position + N;
        let value = self.data[self.position..end]
            .try_into()
            .expect("matching byte width");
        self.position = end;
        Ok(value)
    }

    #[inline]
    fn byte(&mut self) -> Result<u8, DecodeError> {
        Ok(self.read::<1>()?[0])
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

    fn prefixes(&mut self) -> Result<u8, DecodeError> {
        loop {
            let byte = self.byte()?;
            match byte {
                0x66 => {
                    self.state.osz = 1;
                    self.state.prefix66 = 1;
                }
                0x67 => self.state.asz = 1,
                0xf0 => self.state.lock = 1,
                0xf2 | 0xf3 => {
                    if !self.options.pentium || self.state.rep == 0 {
                        self.state.rep = byte & 3;
                    }
                }
                0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 => {
                    let segment = match byte {
                        0x2e => 1,
                        0x3e => 2,
                        0x26 => 3,
                        0x64 => 4,
                        0x65 => 5,
                        0x36 => 6,
                        _ => unreachable!(),
                    };
                    if self.bitness != Bitness::Bits64 || matches!(segment, 4 | 5) {
                        self.state.seg_ovd = segment;
                    }
                    if byte == 0x3e
                        && (self.bitness != Bitness::Bits64 || !matches!(self.state.seg_ovd, 4 | 5))
                    {
                        self.state.hint = 2;
                    } else if byte == 0x2e {
                        if self.bitness != Bitness::Bits64 || self.state.hint != 2 {
                            self.state.hint = 1;
                        }
                    } else if self.bitness != Bitness::Bits64 || matches!(segment, 4 | 5) {
                        self.state.hint = 0;
                    }
                }
                0x40..=0x4f if self.bitness == Bitness::Bits64 => {
                    self.state.rex = 1;
                    self.state.rexw = (byte >> 3) & 1;
                    self.state.rexr = (byte >> 2) & 1;
                    self.state.rexx = (byte >> 1) & 1;
                    self.state.rexb = byte & 1;
                    continue;
                }
                _ => return Ok(byte),
            }
            self.state.rex = 0;
            self.state.rexw = 0;
            self.state.rexr = 0;
            self.state.rexx = 0;
            self.state.rexb = 0;
        }
    }

    fn opcode(&mut self, first: u8) -> Result<u8, DecodeError> {
        let extended = match first {
            0xc4 | 0xc5 | 0x62 => {
                self.bitness == Bitness::Bits64
                    || self
                        .data
                        .get(self.position)
                        .is_some_and(|byte| byte & 0xc0 == 0xc0)
            }
            0x8f => self
                .data
                .get(self.position)
                .is_some_and(|byte| byte & 0x38 != 0),
            _ => false,
        };
        if extended {
            if self.state.rex != 0 || self.state.prefix66 != 0 || self.state.rep != 0 {
                return Err(DecodeError::InvalidInstruction);
            }
            let p0 = self.byte()?;
            if first == 0xc5 {
                self.state.vexvalid = 1;
                self.state.map = 1;
                self.state.rexr = (!p0 >> 7) & 1;
                self.state.vexdest210 = (p0 >> 3) & 7;
                self.state.vexdest3 = (p0 >> 6) & 1;
                self.state.vl = (p0 >> 2) & 1;
                self.state.vex_prefix = p0 & 3;
            } else {
                let p1 = self.byte()?;
                self.state.rexr = (!p0 >> 7) & 1;
                self.state.rexx = (!p0 >> 6) & 1;
                self.state.rexb = u8::from(self.bitness == Bitness::Bits64) & (!p0 >> 5);
                self.state.rexw = p1 >> 7;
                self.state.vexdest210 = (p1 >> 3) & 7;
                self.state.vexdest3 = (p1 >> 6) & 1;
                self.state.vex_prefix = p1 & 3;
                if first == 0x62 {
                    let p2 = self.byte()?;
                    self.state.vexvalid = 2;
                    self.state.map = p0 & if self.options.apx { 7 } else { 15 };
                    self.state.rexr4 = u8::from(self.bitness == Bitness::Bits64) & (!p0 >> 4);
                    self.state.rexb4 = u8::from(self.options.apx) & (p0 >> 3);
                    self.state.ubit = (p1 >> 2) & 1;
                    self.state.osz = u8::from(self.state.vex_prefix == 1);
                    self.state.zeroing = p2 >> 7;
                    self.state.llrc = (p2 >> 5) & 3;
                    self.state.vl = self.state.llrc;
                    self.state.bcrc = (p2 >> 4) & 1;
                    self.state.vexdest4 = (!p2 >> 3) & 1;
                    self.state.mask = p2 & 7;
                    self.state.nd = self.state.bcrc;
                    self.state.nf = (p2 >> 2) & 1;
                    if self.state.map == 4 {
                        self.state.scc = p2 & 15;
                    }
                    if (self.state.mask == 0 && self.state.zeroing != 0)
                        || (self.bitness != Bitness::Bits64 && self.state.vexdest4 != 0)
                    {
                        return Err(DecodeError::InvalidInstruction);
                    }
                } else {
                    self.state.vexvalid = if first == 0x8f { 3 } else { 1 };
                    self.state.map = p0 & 31;
                    self.state.vl = (p1 >> 2) & 1;
                }
            }
            self.state.vex_prefix = [0, 1, 3, 2][self.state.vex_prefix as usize];
            if !decode::valid_map(self.state.vexvalid, self.state.map) {
                return Err(DecodeError::InvalidInstruction);
            }
            return self.byte();
        }
        if first == 0xd5 && self.bitness == Bitness::Bits64 && self.options.apx {
            if self.state.rex != 0 {
                return Err(DecodeError::InvalidInstruction);
            }
            let payload = self.byte()?;
            self.state.rex2 = 1;
            self.state.map = payload >> 7;
            self.state.rexr4 = (payload >> 6) & 1;
            self.state.rexx4 = (payload >> 5) & 1;
            self.state.rexb4 = (payload >> 4) & 1;
            self.state.rexw = (payload >> 3) & 1;
            self.state.rexr = (payload >> 2) & 1;
            self.state.rexx = (payload >> 1) & 1;
            self.state.rexb = payload & 1;
            return self.byte();
        }
        if first != 0x0f {
            return Ok(first);
        }
        self.state.map = 1;
        let opcode = self.byte()?;
        match opcode {
            0x38 | 0x3a => {
                self.state.map = if opcode == 0x38 { 2 } else { 3 };
                self.byte()
            }
            0x0f => {
                self.state.map = 4;
                Ok(0)
            }
            _ => Ok(opcode),
        }
    }

    fn instruction(&mut self) -> Result<Instruction, DecodeError> {
        let first = self.prefixes()?;
        let mut opcode = self.opcode(first)?;
        self.state.srm = opcode & 7;
        self.osz_nonterm()?;
        self.asz_nonterm()?;
        let table = decode::table(self.state.vexvalid, self.state.map)
            .ok_or(DecodeError::InvalidInstruction)?;
        let head = &table[opcode as usize];
        let modrm = head.modrm;
        let mut sib = 0;
        if modrm != 0 && !(modrm == 3 && self.options.short_ud0) {
            let byte = self.byte()?;
            self.state.r#mod = byte >> 6;
            self.state.reg = (byte >> 3) & 7;
            self.state.rm = byte & 7;
            if modrm != 2 && self.state.r#mod != 3 && self.state.easz != 1 && self.state.rm == 4 {
                sib = self.byte()?;
                if matches!(head.forms, FormTable::General | FormTable::Mixed) {
                    self.state.sibscale = sib >> 6;
                    self.state.sibindex = (sib >> 3) & 7;
                    self.state.sibbase = sib & 7;
                }
            }
        }
        if self.state.vexvalid == 2 {
            if self.state.llrc == 3 && (self.state.r#mod != 3 || self.state.bcrc == 0) {
                return Err(DecodeError::InvalidInstruction);
            }
            if self.state.r#mod != 3 && self.options.apx {
                self.state.rexx4 = self.state.ubit ^ 1;
                self.state.ubit = 1;
            }
        }
        if self.state.vexvalid == 0 && self.state.map == 4 {
            if self.state.r#mod != 3 {
                self.modrm()?;
                self.displacement()?;
            }
            opcode = self.byte()?;
        }
        let opcode = &table[opcode as usize];
        let index = match opcode.select {
            Some(select) => select(self, opcode.index),
            None => opcode.index,
        };
        let index = match opcode.forms {
            FormTable::General => index,
            table => {
                let slot = index
                    .checked_sub(1)
                    .ok_or(DecodeError::InvalidInstruction)?;
                let (table, index) = if matches!(table, FormTable::Mixed) {
                    decode::MIXED_FORMS[usize::from(slot)]
                } else {
                    (table, index)
                };
                match table {
                    FormTable::Integer => {
                        return self.integer(&decode::INTEGER_FORMS[usize::from(index - 1)], sib);
                    }
                    FormTable::Vector => {
                        return self.vector(&decode::VECTOR_FORMS[usize::from(index - 1)], sib);
                    }
                    FormTable::General => index,
                    FormTable::Mixed => unreachable!(),
                }
            }
        };
        let entry = ENTRIES
            .get(index.wrapping_sub(1) as usize)
            .ok_or(DecodeError::InvalidInstruction)?;
        let mut instruction = Instruction::default();
        let code = (entry.decode)(self, entry, &mut instruction)?;
        self.state.finish(
            &mut instruction,
            code,
            &decode::LAYOUTS[usize::from(entry.layout)],
            self.next_ip(),
        );
        Ok(instruction)
    }

    pub(super) fn next_ip(&self) -> u64 {
        self.ip.wrapping_add((self.position - self.start) as u64)
    }

    pub(super) fn immediate<const EXPLICIT: bool>(&mut self) -> Result<(), DecodeError> {
        let width = self.state.imm_width;
        if width != 0 {
            let start = (self.position - self.start) as u8;
            let value = self.value(width)?;
            if EXPLICIT {
                self.offsets.immediate = start..(self.position - self.start) as u8;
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

    pub(super) fn second_immediate(&mut self) -> Result<(), DecodeError> {
        let start = (self.position - self.start) as u8;
        self.state.uimm1 = self.byte()?;
        self.offsets.immediate2 = start..start + 1;
        Ok(())
    }

    pub(super) fn code(&mut self, entry: &Entry) -> Result<Code, DecodeError> {
        if self.state.lock != 0 && entry.flags & LOCKED == 0 {
            return Err(DecodeError::InvalidInstruction);
        }
        if entry.flags & NO_RIP_RELATIVE != 0
            && self.state.mode == 2
            && self.state.r#mod == 0
            && self.state.rm == 5
        {
            return Err(DecodeError::InvalidInstruction);
        }
        if entry.flags & MANDATORY_REP != 0 {
            self.state.rep = 0;
        }
        let offset = decode::WIDTHS[usize::from(entry.widths)]
            [usize::from(self.state.mode) * 4 + usize::from(self.state.eosz)];
        if offset == 0 {
            return Err(DecodeError::InvalidInstruction);
        }
        Ok(Code(entry.code.0 + (offset - 1)))
    }

    pub(super) fn validate_registers(
        &self,
        flags: u16,
        registers: &[Register],
    ) -> Result<(), DecodeError> {
        let mut registers = registers.iter().copied();
        let first = registers.next();
        let second = registers.next();
        let third = registers.next();
        if flags & GATHER != 0 {
            let index = self.state.index.enclosing(self.bitness);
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

    pub(super) fn displacement(&mut self) -> Result<(), DecodeError> {
        let width = self.state.disp_width.max(self.state.brdisp_width);
        if width != 0 {
            let start = (self.position - self.start) as u8;
            self.state.disp = sign_extend(self.value(width)?, width);
            self.offsets.displacement = start..(self.position - self.start) as u8;
        }
        Ok(())
    }
}

impl Iterator for Decoder<'_> {
    type Item = Result<Instruction, DecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        (self.position < self.data.len()).then(|| self.decode())
    }
}

impl FusedIterator for Decoder<'_> {}

fn sign_extend(value: u64, width: u8) -> i64 {
    ((value << (64 - width)) as i64) >> (64 - width)
}

impl State {
    pub(crate) fn target(&self, ip: u64, size: u8) -> u64 {
        let target = ip.wrapping_add(self.disp as u64);
        match size {
            1 => target as u16 as u64,
            2 => target as u32 as u64,
            _ => target,
        }
    }

    pub(super) fn memory(&self, ip: u64) -> (Register, i64) {
        let mut displacement = self.disp;
        if self.disp_width == 8 && self.nelem != 0 {
            displacement *= (i64::from(self.nelem) * i64::from(self.element_size)) >> 3;
        }
        let mut base = self.base0;
        if base == Register::RIP || base == Register::EIP {
            displacement = ip.wrapping_add(displacement as u64) as i64;
            if self.easz == 2 {
                base = Register::EIP;
                displacement = i64::from(displacement as u32);
            }
        }
        (base, displacement)
    }
}
