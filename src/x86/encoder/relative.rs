use alloc::vec::Vec;

use crate::x86::{Bitness, Code, EncodeError, Instruction, generated::legacy};
use legacy::HeadMask;

#[derive(Clone, Copy)]
pub(crate) enum BranchStep {
    Widen(Code),
    ShortLoop,
    Terminal,
}

pub(crate) struct Branch {
    pub contexts: u32,
    pub first: u16,
    pub count: u8,
}

impl Branch {
    fn heads(&self) -> &'static [Head] {
        let start = usize::from(self.first);
        &legacy::HEADS[start..start + usize::from(self.count)]
    }

    pub(crate) fn target_widths(&self, bits: Bitness) -> [u8; 2] {
        let mode = 0x3f << (bits as u32 * 6);
        let mut heads = self.heads().iter().filter(|h| h.contexts & mode != 0);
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
    reach: Reach,
    bit: HeadMask,
    delta: u64,
}

impl Plan {
    #[inline]
    pub(crate) const fn len(&self) -> u8 {
        self.reach.len()
    }

    pub(crate) fn write_into(&self, opcode: u8, out: &mut super::Buffer) -> usize {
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
        bytes[usize::from(self.head.opcode)] = opcode;
        let head_len = usize::from(self.head.len);
        out[n..n + head_len].copy_from_slice(&bytes[..head_len]);
        n += head_len;
        let disp_len = usize::from(self.reach.width());
        out[n..n + disp_len].copy_from_slice(&self.delta.to_le_bytes()[..disp_len]);
        n + disp_len
    }

    pub(crate) fn write(&self, opcode: u8, out: &mut Vec<u8>) {
        let mut buf = super::Buffer::default();
        let n = self.write_into(opcode, &mut buf);
        out.extend_from_slice(&buf[..n]);
    }
}

fn context_for(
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
        Some(Bitness::Bits16) if bits == Bitness::Bits64 => return Err(EncodeError::Address),
        Some(Bitness::Bits64) if bits != Bitness::Bits64 => return Err(EncodeError::Address),
        Some(size) => size != bits,
        None => form.contexts >> lane & 7 == 0,
    };
    let lane = lane + 3 * u32::from(address);
    if form.contexts >> lane & 7 == 0 {
        return Err(EncodeError::Address);
    }
    let repeat = inst.repeat_prefix();
    let context = 1 << (lane + u32::from(repeat.saturating_sub(1)));
    if form.contexts & context == 0 {
        return Err(EncodeError::Modifiers);
    }
    Ok((context, address, repeat))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reach(u8);

impl Reach {
    // A branch has a four-bit instruction length and two power-of-two widths in bytes.
    pub(crate) const fn new(len: u8, width: u8, ip_bits: u8) -> Self {
        Self(len | (width.ilog2() as u8) << 4 | (ip_bits.ilog2() as u8 - 3) << 6)
    }

    pub(crate) const fn len(self) -> u8 {
        self.0 & 15
    }
    const fn width(self) -> u8 {
        1 << (self.0 >> 4 & 3)
    }
    const fn ip_bits(self) -> u8 {
        8 << (self.0 >> 6)
    }

    fn prefixed(self, n: u8) -> Result<Self, EncodeError> {
        if self.len() + n > 15 {
            Err(EncodeError::TooLong)
        } else {
            Ok(Self(self.0 + n))
        }
    }

    pub(crate) fn delta(self, ip: u64, target: u64) -> Option<u64> {
        let next = ip.wrapping_add(u64::from(self.len()));
        let delta = target.wrapping_sub(next);
        let shift = 64 - u32::from(self.width()) * 8;
        let signed = ((delta << shift) as i64) >> shift;
        (next.wrapping_add_signed(signed) & (u64::MAX >> (64 - self.ip_bits())) == target)
            .then_some(delta)
    }
}

fn spellings(
    form: &Branch,
    bits: Bitness,
    code: Code,
    inst: &Instruction,
) -> Result<impl Iterator<Item = Result<Plan, EncodeError>> + use<>, EncodeError> {
    if !code.supports_bitness(bits) {
        return Err(EncodeError::Bitness);
    }
    let (context, address, repeat) = context_for(form, bits, inst)?;
    let segment = inst.segment();
    Ok(form
        .heads()
        .iter()
        .enumerate()
        .filter(move |(_, head)| head.contexts & context != 0)
        .map(move |(i, head)| {
            let segment = super::segment_byte(segment, bits, head.hints)?;
            let rep = repeat | head.repeat;
            let reach = head
                .reach
                .prefixed(u8::from(segment.is_some()) + u8::from(rep != 0) + u8::from(address))?;
            Ok(Plan {
                segment,
                rep,
                address,
                head,
                reach,
                bit: 1 << i,
                delta: 0,
            })
        }))
}

pub(crate) fn choices(
    form: &Branch,
    bits: Bitness,
    code: Code,
    inst: &Instruction,
    accept: Option<impl FnMut(Plan) -> bool>,
) -> Result<(HeadMask, Reach), EncodeError> {
    let mut plans = spellings(form, bits, code, inst)?;
    let first = plans.next().ok_or(EncodeError::Displacement)??;
    let mut shortest = first.reach;
    let Some(mut accept) = accept else {
        return Ok((HeadMask::MAX, shortest));
    };
    let mut allowed = 0;
    for spelling in core::iter::once(Ok(first)).chain(plans) {
        let p = spelling?;
        if accept(p) {
            if allowed == 0 {
                shortest = p.reach;
            }
            allowed |= p.bit;
        }
    }
    Ok((allowed, shortest))
}

pub(crate) fn plan(
    form: &Branch,
    bits: Bitness,
    code: Code,
    inst: &Instruction,
    ip: u64,
    target_at: impl FnMut(u8) -> Option<u64>,
) -> Result<Plan, EncodeError> {
    plan_for(form, bits, code, inst, ip, target_at, HeadMask::MAX)?.ok_or(EncodeError::Displacement)
}

/// None means that a reachable spelling was rejected by the target.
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
    for spelling in spellings(form, bits, code, inst)? {
        let mut plan = spelling?;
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

pub(super) fn encode(
    form: &Branch,
    bits: Bitness,
    inst: &Instruction,
    ip: u64,
    out: &mut super::Buffer,
) -> Result<usize, EncodeError> {
    let code = inst.code();
    let chosen = plan(form, bits, code, inst, ip, |_| Some(inst.values[0]))?;
    Ok(chosen.write_into(code.opcode().byte, out))
}
