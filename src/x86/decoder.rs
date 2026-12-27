use crate::x86::CodeMode;
use core::{fmt, hint, iter::FusedIterator, mem::MaybeUninit, ops::Range};

use super::generated::{evex, vex};
use super::{Bitness, Instruction, Register};

pub(crate) mod handler;
pub(crate) mod legacy;
mod operands;
mod record;

pub(crate) use record::requirements;
#[cfg(feature = "alloc")]
pub(crate) use record::{AddressField, AddressKind, AddressRange};
pub use record::{EditError, EncodingField, FieldKind, Record};

#[derive(Clone, Default)]
pub(crate) struct State {
    pub bitness: u8,
    pub easz: u8,
    pub osz: u8,
    pub rex: u8,
    pub rep: u8,
    pub hint: u8,
    pub vl: u8,
    pub vvvv: u8,
    modrm: u8,
    pub sib: u8,
    pub reg_ext: u8,
    pub base_ext: u8,
    pub index_ext: u8,
    pub vector_rm_ext: u8,
    pub ubit: u8,
    pub p2: u8,
}

impl State {
    pub(crate) fn mod_bits(&self) -> u8 {
        self.modrm >> 6
    }

    pub(crate) fn reg(&self) -> u8 {
        (self.modrm >> 3) & 7
    }

    pub(crate) fn rm(&self) -> u8 {
        self.modrm & 7
    }

    fn has_sib(&self) -> bool {
        self.mod_bits() != 3 && self.rm() == 4 && self.easz != 1
    }
}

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

impl core::error::Error for DecodeError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cet {
    None,
    ShadowStack,
    Ibt,
    Both,
}

impl Cet {
    pub const fn shadow_stack(self) -> bool {
        matches!(self, Self::ShadowStack | Self::Both)
    }
    pub const fn ibt(self) -> bool {
        matches!(self, Self::Ibt | Self::Both)
    }

    pub(super) const fn new(shadow_stack: bool, ibt: bool) -> Self {
        match (shadow_stack, ibt) {
            (false, false) => Self::None,
            (true, false) => Self::ShadowStack,
            (false, true) => Self::Ibt,
            (true, true) => Self::Both,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrefetchMode {
    Reserved,
    PrefetchWt1,
    /// Reserved 0F 0D memory forms alias PREFETCH; register forms are invalid (AMD APM Table A-7).
    Aliases,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DecoderOptions {
    pub pause: bool,
    pub lzcnt: bool,
    pub tzcnt: bool,
    pub mpx: bool,
    pub cet: Cet,
    pub cldemote: bool,
    pub prefetch: PrefetchMode,
    pub prefetchit: bool,
    pub prefetchrst: bool,
    pub wbnoinvd: bool,
    pub sev_es: bool,
    pub ibhf: bool,
    pub apx: bool,
    /// The first F2 or F3 wins when repeat prefixes are repeated.
    pub first_repeat: bool,
    /// F2 and F3 select the condition of the E0 and E1 loop opcodes.
    pub repeat_loop_condition: bool,
    pub short_ud0: bool,
}

impl DecoderOptions {
    /// Unknown capabilities leave the corresponding options unchanged.
    pub fn with_cpu(mut self, cpu: &(impl super::cpu::Target + ?Sized)) -> Self {
        super::generated::cpu::configure_target(&mut self, cpu);
        self
    }
}

impl Default for DecoderOptions {
    fn default() -> Self {
        Self {
            pause: true,
            lzcnt: true,
            tzcnt: true,
            mpx: true,
            cet: Cet::Both,
            cldemote: true,
            prefetch: PrefetchMode::PrefetchWt1,
            prefetchit: true,
            prefetchrst: true,
            wbnoinvd: true,
            sev_es: true,
            ibhf: true,
            apx: true,
            first_repeat: false,
            repeat_loop_condition: false,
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

#[derive(Clone)]
pub struct Decoder<'a> {
    primary_map: &'static [legacy::Entry; 256],
    data: &'a [u8],
    position: usize,
    window: &'a [u8],
    length: u8,
    start_ip: u64,
    mode: CodeMode,
    pub(super) state: State,
    offsets: ConstantOffsets,
    pub options: DecoderOptions,
}

impl<'a> Decoder<'a> {
    pub fn new(mode: impl Into<CodeMode>, data: &'a [u8], ip: u64) -> Self {
        let mode = mode.into();
        Self {
            primary_map: super::generated::legacy::PRIMARY[mode.bitness() as usize],
            data,
            position: 0,
            window: &[],
            length: 0,
            start_ip: ip,
            mode,
            state: State::default(),
            offsets: ConstantOffsets::default(),
            options: DecoderOptions::default(),
        }
    }

    pub const fn mode(&self) -> CodeMode {
        self.mode
    }

    pub const fn bitness(&self) -> Bitness {
        self.mode.bitness()
    }

    pub const fn position(&self) -> usize {
        self.position
    }

    /// Code-segment offset of the next instruction.
    pub const fn ip(&self) -> u64 {
        self.start_ip.wrapping_add(self.position as u64) & self.mode.ip_mask()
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
            bitness: self.bitness() as u8,
            easz: self.bitness() as u8 + 1,
            ..State::default()
        };
        Instruction::default()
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

    #[inline]
    pub(crate) fn apx(&self) -> bool {
        self.bitness() == Bitness::Bits64 && self.options.apx
    }

    fn vex_prefix(&mut self, first: u8, instruction: &mut Instruction) -> Result<(), DecodeError> {
        let (space, map, pp, vl, w) = if first == 0xc5 {
            let p0 = self.byte()?;
            self.state.reg_ext = (!p0 >> 4) & 8;
            self.state.vvvv = (!p0 >> 3) & 15;
            (1, 1, p0 & 3, (p0 >> 2) & 1, 0)
        } else {
            let [p0, p1] = self.read()?;
            let long = self.bitness() == Bitness::Bits64;
            self.state.reg_ext = (!p0 >> 4) & 8;
            self.state.index_ext = (!p0 >> 3) & 8;
            self.state.base_ext = if long { (!p0 >> 2) & 8 } else { 0 };
            self.state.vvvv = (!p1 >> 3) & 15;
            let space = if first == 0x8f {
                // AMD APM vol. 3, table 1-18: encoded R/X must be one outside 64-bit mode; B is ignored.
                if !long && p0 & 0xc0 != 0xc0 {
                    return Err(DecodeError::InvalidInstruction);
                }
                3
            } else {
                1
            };
            (space, p0 & 31, p1 & 3, (p1 >> 2) & 1, p1 >> 7)
        };
        self.state.vl = vl;
        let key = (pp << 2) | (vl << 1) | w;
        let page = vex::page(space, map, key).ok_or(DecodeError::InvalidInstruction)?;
        let op = self.byte()?;
        self.vex(vex::opcode(page, op), instruction)
    }

    fn evex(&mut self, instruction: &mut Instruction) -> Result<(), DecodeError> {
        let start = usize::from(self.length);
        let [p0, p1, p2, ref rest @ ..] = self.window[start..] else {
            return Err(self.truncated());
        };
        self.length += 3;
        let long = self.bitness() == Bitness::Bits64;
        let apx = self.apx();
        if p2 & 0x87 == 0x80 || (!long && p2 & 8 == 0) {
            return Err(DecodeError::InvalidInstruction);
        }
        let map = p0 & if apx { 7 } else { 15 };
        let key = ((p1 & 3) << 1) | (p1 >> 7);
        let page = evex::page(2, map, key).ok_or(DecodeError::InvalidInstruction)?;
        let [op, modrm, ..] = *rest else {
            return Err(self.truncated());
        };
        self.length += 2;
        let head = evex::opcode(page, op);
        self.state.reg_ext = ((!p0 >> 4) & 8) | if long { !p0 & 16 } else { 0 };
        self.state.index_ext = (!p0 >> 3) & 8;
        self.state.base_ext = if long {
            ((!p0 >> 2) & 8) | if apx { (p0 & 8) << 1 } else { 0 }
        } else {
            0
        };
        self.state.vector_rm_ext = (self.state.base_ext & 8) | (self.state.index_ext << 1);
        self.state.vvvv = ((!p1 >> 3) & 15) | ((!p2 & 8) << 1);
        self.state.ubit = (p1 >> 2) & 1;
        self.state.vl = (p2 >> 5) & 3;
        self.state.p2 = p2;
        self.modrm(modrm, true)?;
        let memory = self.state.mod_bits() != 3;
        if self.state.vl == 3 && (memory || p2 & 0x10 == 0) {
            return Err(DecodeError::InvalidInstruction);
        }
        if memory && apx {
            self.state.index_ext |= (self.state.ubit ^ 1) << 4;
            self.state.ubit = 1;
        }
        let (code, form) = head.identify(&self.state)?;
        // A truncated address or immediate takes precedence over invalid modifiers.
        if form.scales != 0 && (memory || !form.has_register()) {
            self.read_address(
                instruction,
                i64::from(form.scale((p2 >> 4) & 1)),
                form.index_bank(),
                form.tail.unsigned_abs(),
            )?;
        }
        instruction.values[0] = match form.tail {
            0 => 0,
            1 => u64::from(u8::from_le_bytes(self.legacy_immediate()?)),
            4 => u64::from(u32::from_le_bytes(self.legacy_immediate()?)),
            -1 => i8::from_le_bytes(self.legacy_immediate()?) as u64,
            -2 => i16::from_le_bytes(self.legacy_immediate()?) as u64,
            -4 => i32::from_le_bytes(self.legacy_immediate()?) as u64,
            _ => unreachable!(),
        };
        let mods = form.check(&self.state, apx, memory)?;
        evex::READERS[usize::from(form.shape)](form, self, (code, mods), instruction)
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
        self.state.modrm = byte;
        if addressing && self.state.has_sib() {
            self.state.sib = self.byte()?;
        }
        Ok(())
    }

    pub(super) fn next_ip(&self) -> u64 {
        // The transfer itself selects the target width, even across a stream wrap.
        self.ip().wrapping_add(u64::from(self.length))
    }
}

impl Decoder<'_> {
    pub fn records(mut self) -> impl core::iter::FusedIterator<Item = Result<Record, DecodeError>> {
        core::iter::from_fn(move || (self.position < self.data.len()).then(|| self.decode_record()))
            .fuse()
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
            hint::cold_path();
        }
        Some(result)
    }
}

impl FusedIterator for Decoder<'_> {}
