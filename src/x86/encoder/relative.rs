use crate::x86::{Bitness, Code, EncodeError, Instruction, generated::legacy};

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

pub(crate) struct Head {
    pub contexts: u32,
    pub bytes: [u8; legacy::HEAD_BYTES],
    pub len: u8,
    pub opcode: u8,
    pub width: u8,
    pub target: u8,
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
    len: u8,
    delta: u64,
}

impl Plan {
    #[inline]
    pub(crate) const fn len(&self) -> u8 {
        self.len
    }

    pub(crate) fn write(&self, opcode: u8, out: &mut Vec<u8>) {
        out.reserve(usize::from(self.len));
        if let Some(seg) = self.segment {
            out.push(seg);
        }
        if self.rep != 0 {
            out.push(0xf0 | self.rep);
        }
        if self.head.osz {
            out.push(0x66);
        }
        if self.address {
            out.push(0x67);
        }
        let mut bytes = self.head.bytes;
        bytes[usize::from(self.head.opcode)] = opcode;
        out.extend_from_slice(&bytes[..usize::from(self.head.len)]);
        out.extend_from_slice(&self.delta.to_le_bytes()[..usize::from(self.head.width)]);
    }
}

fn context_for(
    form: &Branch,
    bits: Bitness,
    inst: &Instruction,
) -> Result<(u32, bool, u8), EncodeError> {
    if inst.has_evex_modifiers() || inst.has_lock() {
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

pub(crate) fn min_len(
    form: &Branch,
    bits: Bitness,
    code: Code,
    inst: &Instruction,
) -> Result<u8, EncodeError> {
    if !code.supports_bitness(bits) {
        return Err(EncodeError::Bitness);
    }
    let (context, address, repeat) = context_for(form, bits, inst)?;
    let start = usize::from(form.first);
    for head in &legacy::HEADS[start..start + usize::from(form.count)] {
        if head.contexts & context == 0 {
            continue;
        }
        let segment = super::segment_byte(inst.segment(), bits, head.hints)?;
        let rep = repeat | head.repeat;
        let len = usize::from(segment.is_some())
            + usize::from(rep != 0)
            + usize::from(head.osz)
            + usize::from(address)
            + usize::from(head.len)
            + usize::from(head.width);
        if len > 15 {
            return Err(EncodeError::TooLong);
        }
        return Ok(len as u8);
    }
    Err(EncodeError::Displacement)
}

pub(crate) fn plan(
    form: &Branch,
    bits: Bitness,
    code: Code,
    inst: &Instruction,
    ip: u64,
    target: u64,
) -> Result<Plan, EncodeError> {
    if !code.supports_bitness(bits) {
        return Err(EncodeError::Bitness);
    }
    let (context, address, repeat) = context_for(form, bits, inst)?;
    let start = usize::from(form.first);
    for head in &legacy::HEADS[start..start + usize::from(form.count)] {
        if head.contexts & context == 0 {
            continue;
        }
        let segment = super::segment_byte(inst.segment(), bits, head.hints)?;
        let rep = repeat | head.repeat;
        let len = usize::from(segment.is_some())
            + usize::from(rep != 0)
            + usize::from(head.osz)
            + usize::from(address)
            + usize::from(head.len)
            + usize::from(head.width);
        if len > 15 {
            return Err(EncodeError::TooLong);
        }
        let next = ip.wrapping_add(len as u64);
        let delta = target.wrapping_sub(next);
        let shift = 64 - u32::from(head.width) * 8;
        let signed = ((delta << shift) as i64) >> shift;
        if next.wrapping_add_signed(signed) & (u64::MAX >> (64 - head.target)) != target {
            continue;
        }
        return Ok(Plan {
            segment,
            rep,
            address,
            head,
            len: len as u8,
            delta,
        });
    }
    Err(EncodeError::Displacement)
}

pub(super) fn encode(
    form: &Branch,
    bits: Bitness,
    inst: &Instruction,
    ip: u64,
    out: &mut Vec<u8>,
) -> Result<usize, EncodeError> {
    let code = inst.code();
    let chosen = plan(form, bits, code, inst, ip, inst.values[0])?;
    chosen.write(code.opcode().byte, out);
    Ok(usize::from(chosen.len()))
}
