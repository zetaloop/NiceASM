use super::{DecodeError, Decoder, Instruction, Register};
use crate::x86::{
    Bitness, Code,
    generated::legacy::{HANDLERS, PREFIX_FLAGS, PRIMARY, SECONDARY, extended, raw},
};

#[inline]
pub(crate) fn prefix_flags(code: Code) -> u8 {
    let i = code.0 as usize;
    (PREFIX_FLAGS[i >> 1] >> ((i & 1) << 2)) & 15
}

pub(crate) type Handler = fn(&mut Decoder<'_>, u32, &mut Instruction) -> Result<(), DecodeError>;

#[derive(Clone, Copy)]
pub(crate) struct Entry(pub u32);

impl Entry {
    #[inline(always)]
    pub(crate) fn run(
        self,
        d: &mut Decoder<'_>,
        op: u8,
        context: u8,
        inst: &mut Instruction,
    ) -> Result<(), DecodeError> {
        d.read_modrm((self.0 >> 24) as u8)?;
        HANDLERS[usize::from(self.0 as u16)](
            d,
            (self.0 & 0x00ff_0000) | (u32::from(context) << 8) | u32::from(op),
            inst,
        )
    }
}

#[inline]
pub(crate) const fn repeat_allowed(kind: u8, rep: u8, lock: bool, memory: bool) -> bool {
    match kind {
        1 => true,
        2 => rep == 3,
        3 => rep == 2,
        4 => lock,
        5 => memory,
        6 => memory && rep == 3,
        _ => false,
    }
}

#[inline]
fn raw_opcode(
    d: &mut Decoder<'_>,
    op: u8,
    context: u8,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    raw(d.bitness() as usize, op).run(d, op, context, inst)
}

pub(crate) fn invalid(_: &mut Decoder<'_>, _: u32, _: &mut Instruction) -> Result<(), DecodeError> {
    Err(DecodeError::InvalidInstruction)
}

pub(crate) fn prefix(
    d: &mut Decoder<'_>,
    input: u32,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    let op = input as u8;
    let segment = (input >> 16) as u8;
    match op {
        0x66 => d.state.osz = 1,
        0x67 => {
            d.state.easz = if d.bitness() == Bitness::Bits32 { 1 } else { 2 };
            inst.set_address_size_bits(d.state.easz);
        }
        0xf2 | 0xf3 => {
            if !d.options.first_repeat || d.state.rep == 0 {
                d.state.rep = op & 3;
            }
            after_prefix(d, inst)?;
            let rep = d.state.rep;
            if rep != 0 {
                d.state.rep = 0;
                if repeat_allowed(
                    prefix_flags(inst.code()) & 7,
                    rep,
                    inst.has_lock(),
                    d.state.mod_bits() != 3,
                ) {
                    inst.set_repeat_prefix(rep);
                }
            }
            return Ok(());
        }
        _ => {
            if d.bitness() != Bitness::Bits64 || matches!(segment, 4 | 5) {
                inst.set_segment_index(segment);
            }
            if segment == 2
                && (d.bitness() != Bitness::Bits64 || !matches!(inst.segment_index(), 4 | 5))
            {
                d.state.hint = 2;
            } else if segment == 1 {
                if d.bitness() != Bitness::Bits64 || d.state.hint != 2 {
                    d.state.hint = 1;
                }
            } else if d.bitness() != Bitness::Bits64 || matches!(segment, 4 | 5) {
                d.state.hint = 0;
            }
        }
    }
    after_prefix(d, inst)
}

pub(crate) fn lock(d: &mut Decoder<'_>, _: u32, inst: &mut Instruction) -> Result<(), DecodeError> {
    inst.set_lock();
    after_prefix(d, inst)?;
    if d.state.mod_bits() == 3 || prefix_flags(inst.code()) & 8 == 0 {
        return Err(DecodeError::InvalidInstruction);
    }
    Ok(())
}

#[inline]
fn after_prefix(d: &mut Decoder<'_>, inst: &mut Instruction) -> Result<(), DecodeError> {
    d.state.rex = 0;
    d.state.reg_ext = 0;
    d.state.index_ext = 0;
    d.state.base_ext = 0;
    d.primary_prefixed(inst, d.state.osz)
}

pub(crate) fn escape(
    d: &mut Decoder<'_>,
    input: u32,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    let context = (input >> 8) as u8;
    let op = d.byte()?;
    let (entry, op) = match escape_map(op) {
        map @ (2 | 3) => {
            let op = d.byte()?;
            (extended(d.bitness() as usize, map, op), op)
        }
        4 => {
            d.read_modrm(1)?;
            if d.state.mod_bits() != 3 {
                d.read_address(inst, 1, Register::INVALID, 1)?;
            }
            let op = d.byte()?;
            (extended(d.bitness() as usize, 4, op), op)
        }
        _ => (SECONDARY[d.bitness() as usize][usize::from(op)], op),
    };
    entry.run(d, op, context, inst)
}

#[inline]
pub(super) const fn escape_map(op: u8) -> usize {
    match op {
        0x38 => 2,
        0x3a => 3,
        0x0f => 4,
        _ => 1,
    }
}

#[inline]
pub(super) fn is_vector(op: u8, next: Option<&u8>, bitness: Bitness) -> bool {
    if op == 0x8f {
        next.is_some_and(|b| b & 0x18 != 0)
    } else {
        bitness == Bitness::Bits64 || next.is_some_and(|b| b & 0xc0 == 0xc0)
    }
}

pub(crate) fn vector_prefix<const EVEX: bool>(
    d: &mut Decoder<'_>,
    input: u32,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    let op = input as u8;
    let next = d.window.get(usize::from(d.length));
    if !is_vector(op, next, d.bitness()) {
        return raw_opcode(d, op, (input >> 8) as u8, inst);
    }
    if d.state.rex != 0 || d.state.osz != 0 || d.state.rep != 0 {
        return Err(DecodeError::InvalidInstruction);
    }
    if EVEX {
        d.evex(inst)
    } else {
        d.vex_prefix(op, inst)
    }
}

#[inline(always)]
pub(crate) fn rex(
    d: &mut Decoder<'_>,
    input: u32,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    let rex = input as u8;
    let context = (input >> 8) as u8;
    let op = d.byte()?;
    let entry = PRIMARY[Bitness::Bits64 as usize][usize::from(op)];
    d.state.rex = 1;
    let rexw = (rex >> 3) & 1;
    d.state.reg_ext = (rex & 4) << 1;
    d.state.index_ext = (rex & 2) << 2;
    d.state.base_ext = (rex & 1) << 3;
    // A later REX replaces the earlier REX bits and retains the 66 prefix.
    entry.run(d, op, 2 + (context & 1) + 2 * rexw, inst)
}

pub(crate) fn rex2(
    d: &mut Decoder<'_>,
    input: u32,
    inst: &mut Instruction,
) -> Result<(), DecodeError> {
    let op = input as u8;
    let context = (input >> 8) as u8;
    if !d.apx() {
        return raw_opcode(d, op, context, inst);
    }
    if d.state.rex != 0 {
        return Err(DecodeError::InvalidInstruction);
    }
    let p = d.byte()?;
    let rexw = (p >> 3) & 1;
    d.state.reg_ext = ((p & 4) << 1) | ((p & 0x40) >> 2);
    d.state.index_ext = ((p & 2) << 2) | ((p & 0x20) >> 1);
    d.state.base_ext = ((p & 1) << 3) | (p & 0x10);
    let op = d.byte()?;
    let context = 6 + d.state.osz + 2 * rexw;
    if p >> 7 == 0 {
        raw_opcode(d, op, context, inst)
    } else {
        SECONDARY[d.bitness() as usize][usize::from(op)].run(d, op, context, inst)
    }
}

impl Decoder<'_> {
    #[inline(always)]
    pub(super) fn primary(&mut self, inst: &mut Instruction) -> Result<(), DecodeError> {
        self.primary_prefixed(inst, 0)
    }

    #[inline(always)]
    fn primary_prefixed(&mut self, inst: &mut Instruction, osz: u8) -> Result<(), DecodeError> {
        let op = self.byte()?;
        if self.bitness() == Bitness::Bits64 && op & 0xf0 == 0x40 {
            return rex(self, (u32::from(osz) << 8) | u32::from(op), inst);
        }
        self.primary_map[usize::from(op)].run(self, op, osz, inst)
    }

    #[inline]
    pub(crate) fn legacy_immediate<const N: usize>(&mut self) -> Result<[u8; N], DecodeError> {
        let start = self.length;
        let bytes = self.read()?;
        self.offsets.immediate = start..self.length;
        Ok(bytes)
    }

    #[inline]
    pub(crate) fn legacy_second(&mut self) -> Result<u8, DecodeError> {
        let start = self.length;
        let value = self.byte()?;
        self.offsets.immediate2 = start..start + 1;
        Ok(value)
    }
}
