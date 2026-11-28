use crate::x86::{Bitness, EncodeError, Instruction, Modifiers, generated::legacy};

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

pub(super) fn encode(
    form: &Branch,
    bits: Bitness,
    inst: &Instruction,
    ip: u64,
    out: &mut Vec<u8>,
) -> Result<usize, EncodeError> {
    let modifiers = inst.modifiers();
    if modifiers
        != (Modifiers {
            repeat: modifiers.repeat,
            ..Modifiers::default()
        })
    {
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
    let target = inst.values[0];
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
        out.reserve(len);
        if let Some(seg) = segment {
            out.push(seg);
        }
        if rep != 0 {
            out.push(0xf0 | rep);
        }
        if head.osz {
            out.push(0x66);
        }
        if address {
            out.push(0x67);
        }
        let mut bytes = head.bytes;
        bytes[usize::from(head.opcode)] = inst.code().opcode().byte;
        out.extend_from_slice(&bytes[..usize::from(head.len)]);
        out.extend_from_slice(&delta.to_le_bytes()[..usize::from(head.width)]);
        return Ok(len);
    }
    Err(EncodeError::Displacement)
}
