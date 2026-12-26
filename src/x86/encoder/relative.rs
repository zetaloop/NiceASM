#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::num::NonZeroU8;

use crate::x86::{Bitness, Code, EncodeError, Instruction, Register, generated::legacy};
#[cfg(feature = "alloc")]
use legacy::HeadMask;

#[derive(Clone, Copy)]
#[cfg(feature = "alloc")]
pub(crate) enum BranchStep {
    Widen(Code),
    ShortLoop(Option<Code>),
    Terminal,
}

pub(crate) struct Branch {
    pub contexts: u32,
    pub first: u16,
    pub count: u8,
}

impl Branch {
    const fn heads(&self) -> &'static [Head] {
        let start = self.first as usize;
        legacy::HEADS
            .split_at(start)
            .1
            .split_at(self.count as usize)
            .0
    }

    pub(crate) fn target_widths(&self, bits: Bitness) -> [u8; 2] {
        let mask = 0x3f << (bits as u32 * 6);
        let mut heads = self.heads().iter().filter(|h| h.contexts & mask != 0);
        let first = heads.next().expect("recorded branch mode");
        // Canonical heads omit an inert 66; then both spellings wrap at the same width.
        let mut widths = [first.reach.ip_bits(); 2];
        for head in heads {
            widths[usize::from(head.osz)] = head.reach.ip_bits();
        }
        widths
    }
}

pub(crate) struct Head {
    pub contexts: u32,
    pub bytes: [u8; legacy::HEAD_BYTES],
    pub len: u8,
    pub opcode: u8,
    pub reach: Reach,
    pub osz: bool,
    pub repeat: u8,
    pub hints: u8,
}

#[derive(Clone, Copy)]
pub(crate) struct Plan {
    segment: Option<u8>,
    rep: u8,
    address: bool,
    head: &'static Head,
    pub(crate) reach: Reach,
    #[cfg(feature = "alloc")]
    bit: HeadMask,
    delta: u64,
}

impl Plan {
    #[inline]
    pub(crate) const fn len(&self) -> u8 {
        self.reach.len()
    }

    pub(crate) const fn write_into(&self, opcode: u8, out: &mut super::Buffer) -> usize {
        let mut n = 0;
        if let Some(seg) = self.segment {
            out[n] = seg;
            n += 1;
        }
        if self.rep != 0 {
            out[n] = 0xf0 | self.rep;
            n += 1;
        }
        if self.head.osz {
            out[n] = 0x66;
            n += 1;
        }
        if self.address {
            out[n] = 0x67;
            n += 1;
        }
        let mut bytes = self.head.bytes;
        bytes[self.head.opcode as usize] = opcode;
        super::put(out, n, &bytes);
        n += self.head.len as usize;
        super::put(out, n, &self.delta.to_le_bytes());
        self.len() as usize
    }

    #[cfg(feature = "alloc")]
    pub(crate) fn write(&self, opcode: u8, out: &mut Vec<u8>) {
        let mut buf = super::Buffer::default();
        let n = self.write_into(opcode, &mut buf);
        out.extend_from_slice(&buf[..n]);
    }
}

#[cfg(feature = "alloc")]
#[derive(Clone, Copy)]
pub(crate) struct Template {
    pub reach: Reach,
    bytes: [u8; 15],
    opcode: u8,
}

#[cfg(feature = "alloc")]
impl Template {
    const fn new(plan: Plan) -> Self {
        let mut buf = [0; 32];
        let len = plan.write_into(0, &mut buf);
        let mut bytes = [0; 15];
        bytes.copy_from_slice(buf.split_at(15).0);
        Self {
            reach: plan.reach,
            bytes,
            opcode: len as u8 - plan.reach.width() - plan.head.len + plan.head.opcode,
        }
    }

    const fn plain(form: &Branch, bits: Bitness) -> Option<Self> {
        let Ok(mut plans) = Spellings::new(form, bits, &Instruction::EMPTY) else {
            return None;
        };
        let Ok(Some(plan)) = plans.next() else {
            return None;
        };
        Some(Self::new(plan))
    }

    #[inline]
    pub(crate) fn get(code: Code, bits: Bitness) -> Option<&'static Self> {
        static PLAIN: [[Option<Template>; 3]; legacy::BRANCHES.len()] = {
            let mut rows = [[None; 3]; legacy::BRANCHES.len()];
            let mut i = 0;
            while i < rows.len() {
                let form = &legacy::BRANCHES[i];
                rows[i] = [
                    Template::plain(form, Bitness::Bits16),
                    Template::plain(form, Bitness::Bits32),
                    Template::plain(form, Bitness::Bits64),
                ];
                i += 1;
            }
            rows
        };
        let index = code.encoding_index()?.wrapping_sub(legacy::ENCODINGS.len());
        PLAIN.get(index)?[bits as usize].as_ref()
    }

    #[inline]
    pub(crate) fn write(&self, code: Code, out: &mut Vec<u8>) {
        let mut bytes = self.bytes;
        bytes[self.opcode as usize] = code.opcode().byte;
        out.extend_from_slice(&bytes[..self.reach.len() as usize]);
    }
}

const fn context_for(
    form: &Branch,
    bits: Bitness,
    inst: &Instruction,
) -> Result<(u32, bool, u8), EncodeError> {
    if inst.has_evex_modifiers() || inst.has_lock() || inst.notrack() {
        return Err(EncodeError::Modifiers);
    }
    // Each mode has two address sizes, each with the three repeat-prefix choices.
    let lane = bits as u32 * 6;
    let address = match inst.address_size() {
        Some(Bitness::Bits16) if matches!(bits, Bitness::Bits64) => {
            return Err(EncodeError::Address);
        }
        Some(Bitness::Bits64) if !matches!(bits, Bitness::Bits64) => {
            return Err(EncodeError::Address);
        }
        Some(size) => size as u8 != bits as u8,
        None => form.contexts >> lane & 7 == 0,
    };
    let lane = lane + 3 * address as u32;
    if form.contexts >> lane & 7 == 0 {
        return Err(EncodeError::Address);
    }
    let repeat = inst.repeat_prefix();
    let context = 1 << (lane + repeat.saturating_sub(1) as u32);
    if form.contexts & context == 0 {
        return Err(EncodeError::Modifiers);
    }
    Ok((context, address, repeat))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reach(NonZeroU8);

impl Reach {
    // A branch has a four-bit instruction length and two power-of-two widths in bytes.
    pub(crate) const fn new(len: u8, width: u8, ip_bits: u8) -> Self {
        let packed = len | (width.ilog2() as u8) << 4 | (ip_bits.ilog2() as u8 - 3) << 6;
        Self(NonZeroU8::new(packed).unwrap())
    }

    pub(crate) const fn len(self) -> u8 {
        self.0.get() & 15
    }
    pub(crate) const fn width(self) -> u8 {
        1 << (self.0.get() >> 4 & 3)
    }
    pub(crate) const fn ip_bits(self) -> u8 {
        8 << (self.0.get() >> 6)
    }

    const fn prefixed(self, n: u8) -> Result<Self, EncodeError> {
        if self.len() + n > 15 {
            Err(EncodeError::TooLong)
        } else {
            Ok(Self(self.0.checked_add(n).unwrap()))
        }
    }

    pub(crate) const fn delta(self, ip: u64, target: u64) -> Option<u64> {
        let next = ip.wrapping_add(self.len() as u64);
        let delta = target.wrapping_sub(next);
        let shift = 64 - self.width() as u32 * 8;
        let signed = ((delta << shift) as i64) >> shift;
        if next.wrapping_add_signed(signed) & (u64::MAX >> (64 - self.ip_bits())) == target {
            Some(delta)
        } else {
            None
        }
    }

    #[cfg(feature = "alloc")]
    pub(crate) fn apply(self, bytes: &mut [u8], ip: u64, target: u64) -> Result<(), EncodeError> {
        let delta = self.delta(ip, target).ok_or(EncodeError::Displacement)?;
        let n = self.width() as usize;
        bytes[usize::from(self.len()) - n..].copy_from_slice(&delta.to_le_bytes()[..n]);
        Ok(())
    }
}

struct Spellings {
    heads: &'static [Head],
    context: u32,
    address: bool,
    repeat: u8,
    segment: Register,
    bits: Bitness,
    #[cfg(feature = "alloc")]
    index: usize,
}

#[inline(always)]
const fn spellings(
    form: &Branch,
    bits: Bitness,
    code: Code,
    inst: &Instruction,
) -> Result<Spellings, EncodeError> {
    if !code.supports_bitness(bits) {
        return Err(EncodeError::Bitness);
    }
    Spellings::new(form, bits, inst)
}

impl Spellings {
    #[inline]
    const fn new(form: &Branch, bits: Bitness, inst: &Instruction) -> Result<Self, EncodeError> {
        let (context, address, repeat) = pass!(context_for(form, bits, inst));
        Ok(Self {
            heads: form.heads(),
            context,
            address,
            repeat,
            segment: inst.segment(),
            bits,
            #[cfg(feature = "alloc")]
            index: 0,
        })
    }

    #[inline]
    const fn next(&mut self) -> Result<Option<Plan>, EncodeError> {
        while let Some((head, rest)) = self.heads.split_first() {
            self.heads = rest;
            #[cfg(feature = "alloc")]
            let bit = {
                let bit = 1 << self.index;
                self.index += 1;
                bit
            };
            if head.contexts & self.context == 0 {
                continue;
            }
            let segment = pass!(super::segment_byte(self.segment, self.bits, head.hints));
            let rep = self.repeat | head.repeat;
            let reach = pass!(
                head.reach
                    .prefixed(segment.is_some() as u8 + (rep != 0) as u8 + self.address as u8)
            );
            return Ok(Some(Plan {
                segment,
                rep,
                address: self.address,
                head,
                reach,
                #[cfg(feature = "alloc")]
                bit,
                delta: 0,
            }));
        }
        Ok(None)
    }
}

#[cfg(feature = "alloc")]
pub(crate) const fn first(
    form: &Branch,
    bits: Bitness,
    code: Code,
    inst: &Instruction,
) -> Result<Plan, EncodeError> {
    let mut plans = pass!(spellings(form, bits, code, inst));
    Ok(need!(pass!(plans.next()), Displacement))
}

#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn choices(
    form: &Branch,
    bits: Bitness,
    code: Code,
    inst: &Instruction,
    accept: Option<impl FnMut(Plan) -> bool>,
) -> Result<(HeadMask, Template), EncodeError> {
    let Some(mut accept) = accept else {
        if inst.raw_flags() == 0
            && code.supports_bitness(bits)
            && let Some(&template) = Template::get(code, bits)
        {
            return Ok((HeadMask::MAX, template));
        }
        return Ok((HeadMask::MAX, Template::new(first(form, bits, code, inst)?)));
    };
    let mut plans = spellings(form, bits, code, inst)?;
    let mut p = plans.next()?.ok_or(EncodeError::Displacement)?;
    let mut shortest = p;
    let mut allowed = 0;
    loop {
        if accept(p) {
            if allowed == 0 {
                shortest = p;
            }
            allowed |= p.bit;
        }
        let Some(next) = plans.next()? else { break };
        p = next;
    }
    Ok((allowed, Template::new(shortest)))
}

#[cfg(feature = "alloc")]
pub(crate) fn reaches(
    form: &Branch,
    bits: Bitness,
    code: Code,
    inst: &Instruction,
    allowed: HeadMask,
    mut visit: impl FnMut(Reach),
) -> Result<(), EncodeError> {
    let mut plans = spellings(form, bits, code, inst)?;
    while let Some(plan) = plans.next()? {
        if allowed & plan.bit != 0 {
            visit(plan.reach);
        }
    }
    Ok(())
}

/// None means that a reachable spelling was rejected by the target.
#[cfg(feature = "alloc")]
pub(crate) fn plan_for(
    form: &Branch,
    bits: Bitness,
    code: Code,
    inst: &Instruction,
    ip: u64,
    mut target_at: impl FnMut(u8) -> Option<u64>,
    allowed: HeadMask,
) -> Result<Option<Plan>, EncodeError> {
    let mut rejected = false;
    let mut plans = spellings(form, bits, code, inst)?;
    while let Some(mut plan) = plans.next()? {
        let Some(target) = target_at(plan.len()) else {
            continue;
        };
        let Some(delta) = plan.reach.delta(ip, target) else {
            continue;
        };
        if allowed & plan.bit != 0 {
            plan.delta = delta;
            return Ok(Some(plan));
        }
        rejected = true;
    }
    if rejected {
        Ok(None)
    } else {
        Err(EncodeError::Displacement)
    }
}

pub(super) const fn encode(
    form: &Branch,
    bits: Bitness,
    inst: &Instruction,
    ip: u64,
    out: &mut super::Buffer,
) -> Result<usize, EncodeError> {
    let code = inst.code();
    let mut plans = pass!(spellings(form, bits, code, inst));
    while let Some(mut plan) = pass!(plans.next()) {
        if let Some(delta) = plan.reach.delta(ip, inst.values[0]) {
            plan.delta = delta;
            return Ok(plan.write_into(code.opcode().byte, out));
        }
    }
    Err(EncodeError::Displacement)
}
