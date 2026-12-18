use super::{Bitness, Decoded, Decoder, EditError, FieldKind};
use crate::x86::{
    EncodeError, Encoding, Error, Instruction, Memory, Operand, Register,
    encoder::{Buffer, branch_form, disp8, encode_into},
    generated::{evex, legacy, vex},
    instruction::MEMORY_SLOT,
    metadata::Slot,
};

struct Image {
    bits: [u8; 15],
    used: [u8; 15],
    instruction: Instruction,
}

#[derive(Default)]
struct Prefixes {
    osz: bool,
    repeat: Option<usize>,
    extension: Option<usize>,
}

impl Decoded {
    /// Edits the instruction using the fields present in its original spelling.
    /// An error leaves both the bytes and the instruction unchanged.
    pub fn edit(
        &mut self,
        edit: impl FnOnce(&mut Instruction) -> Result<(), Error>,
    ) -> Result<(), EditError> {
        let mut wanted = self.instruction;
        edit(&mut wanted).map_err(EditError::Operand)?;
        if wanted == self.instruction {
            return Ok(());
        }
        let mut bytes = self.bytes;
        let mut shape = wanted;
        shape.values = self.instruction.values;
        if shape != self.instruction {
            let slots = self.prefix_slots();
            let after = self.image(wanted, &slots)?;
            let before = (wanted.code() == self.instruction.code())
                .then(|| self.image(self.instruction, &slots))
                .transpose()?;
            for (n, byte) in bytes.iter_mut().enumerate() {
                // A previously unused bit can acquire a meaning even if both canonical encodings agree.
                let changed = before
                    .as_ref()
                    .map_or(0xff, |old| (old.bits[n] ^ after.bits[n]) | !old.used[n]);
                let mask = changed & after.used[n];
                *byte = (*byte & !mask) | (after.bits[n] & mask);
            }
            wanted = after.instruction;
        }
        self.write_values(&mut wanted, &mut bytes)?;
        let mut result = self.reinterpret(&bytes)?;
        let prefix = |i: &Instruction| {
            let segment = if i.notrack() {
                Register::DS
            } else {
                i.segment()
            };
            crate::x86::encoder::segment_byte(segment, self.bitness, 3).map_err(EditError::Encode)
        };
        let new = prefix(&wanted)?;
        loop {
            let old = prefix(&result.instruction)?;
            if old == new {
                break;
            }
            let (at, value) = result
                .encoding()
                .filter(|f| f.kind == FieldKind::Prefix)
                .filter_map(|f| {
                    let &[value @ (0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65)] = f.bytes else {
                        return None;
                    };
                    (old.is_none_or(|b| b == value) && new != Some(value))
                        .then_some((f.offset, value))
                })
                .min_by_key(|&(at, value)| {
                    (
                        (new.unwrap_or(value) ^ value).count_ones(),
                        core::cmp::Reverse(at),
                    )
                })
                .ok_or(EditError::Layout)?;
            // ES and SS are inert in 64-bit mode, including on instructions with branch hints.
            bytes[at] = match new {
                Some(b) => b,
                None if self.bitness == super::Bitness::Bits64 => 0x26 | (value & 0x10),
                None => return Err(EditError::Layout),
            };
            result = self.reinterpret(&bytes)?;
        }
        if result.instruction != wanted {
            for (k, _) in wanted.code().literals().iter().enumerate() {
                if wanted.values[k] != result.instruction.values[k]
                    && result.instruction.code() == wanted.code()
                    && let Ok(expected) = wanted.encoded_literal(self.bitness, k)
                    && result.instruction.encoded_literal(self.bitness, k) == Ok(expected)
                {
                    wanted.values[k] = result.instruction.values[k];
                }
            }
            if result.instruction != wanted {
                return Err(EditError::Layout);
            }
        }
        *self = result;
        Ok(())
    }

    fn prefix_slots(&self) -> Prefixes {
        let mut p = Prefixes::default();
        for f in self.encoding().take_while(|f| f.kind == FieldKind::Prefix) {
            p.extension = None;
            match f.bytes {
                [0x66] => p.osz = true,
                [0xf2 | 0xf3] if !self.options.first_repeat || p.repeat.is_none() => {
                    p.repeat = Some(f.offset)
                }
                [0x40..=0x4f] | [_, _, ..] => p.extension = Some(f.offset),
                _ => {}
            }
        }
        p
    }

    fn field(&self, kind: FieldKind) -> &[u8] {
        self.range(kind).map_or(&[], |r| &self.bytes[r])
    }

    fn write_values(&self, inst: &mut Instruction, bytes: &mut [u8; 15]) -> Result<(), EditError> {
        use FieldKind::*;
        let far = inst.header.layout.slots[0] == Slot::FarBranch;
        for (kind, r) in self.ranges() {
            let width = r.len();
            let value = match kind {
                Displacement if far => u64::from(inst.values[0] as u32),
                Displacement if let Some(target) = inst.near_branch_target() => {
                    if branch_form(inst.code()).is_some() {
                        target.wrapping_sub(self.ip.wrapping_add(u64::from(self.len)))
                    } else {
                        target
                    }
                }
                Displacement if let Some(target) = inst.ip_relative_memory_address() => {
                    target.wrapping_sub(self.ip.wrapping_add(u64::from(self.len)))
                }
                Displacement => {
                    let v = inst.values[MEMORY_SLOT];
                    match (width, inst.address_size()) {
                        (1, _) => disp8(v as i64, i64::from(inst.disp8_scale()))
                            .ok_or(EditError::Encode(EncodeError::Displacement))?
                            as u64,
                        (2, Some(Bitness::Bits16)) if let Ok(n) = u16::try_from(v) => {
                            inst.values[MEMORY_SLOT] = n as i16 as u64;
                            v
                        }
                        (4, Some(Bitness::Bits32)) if let Ok(n) = u32::try_from(v) => {
                            inst.values[MEMORY_SLOT] = n as i32 as u64;
                            v
                        }
                        _ => v,
                    }
                }
                Immediate if far => inst.values[0] >> 32,
                Immediate | Immediate2 => {
                    let k = usize::from(kind == Immediate2);
                    let Some(literal) = inst.code().literals().get(k) else {
                        continue;
                    };
                    let v = inst
                        .encoded_literal(self.bitness, k)
                        .map_err(EditError::Encode)?;
                    if literal.field < 8 {
                        let mask = (1u8 << literal.field) - 1;
                        bytes[r.start] = (bytes[r.start] & !mask) | (v as u8 & mask);
                        continue;
                    }
                    v
                }
                _ => continue,
            };
            bytes[r].copy_from_slice(&value.to_le_bytes()[..width]);
        }
        Ok(())
    }

    fn image(&self, mut inst: Instruction, slots: &Prefixes) -> Result<Image, EditError> {
        use FieldKind::*;
        let mem = inst
            .operands()
            .position(|op| matches!(op, Operand::Memory(_)));
        let relative = inst
            .near_branch_target()
            .filter(|_| branch_form(inst.code()).is_some());
        let ip_memory = inst.ip_relative_memory_address();
        let disp_width = self.field(Displacement).len();
        if let Some(n) = mem {
            let mut m = inst.memory();
            if m.displacement_size != 0 && usize::from(m.displacement_size) != disp_width {
                return Err(EditError::Layout);
            }
            m.displacement_size = disp_width as u8;
            if ip_memory.is_some() {
                m.displacement = 0;
            }
            inst.set_operand(n, m.into()).map_err(EditError::Operand)?;
        }
        if relative.is_some() {
            inst.values[0] = 0;
        }
        if mem.is_none() && self.instruction.has_memory() && inst.code() == self.instruction.code()
        {
            // A register replacing r/m leaves the original addressing prefixes idle.
            if !self.instruction.notrack() && !inst.notrack() && inst.segment() == Register::INVALID
            {
                inst.set_segment(self.instruction.segment())
                    .map_err(EditError::Operand)?;
            }
            if inst.address_size().is_none() {
                inst.set_address_size(self.instruction.address_size());
            }
        }
        let mut buf = Buffer::default();
        let len = encode_into(self.bitness, &inst, 0, &mut buf).map_err(EditError::Encode)?;
        let mut d = Decoder::new(self.bitness, &buf[..len], 0);
        d.options = self.options;
        let canonical = d.decode_record().map_err(EditError::Decode)?;
        if d.position() != len || canonical.instruction.code() != inst.code() {
            return Err(EditError::Layout);
        }
        let mut expected = canonical.instruction;
        if let Some(target) = relative {
            expected.values[0] = target;
        }
        if let Some(target) = ip_memory {
            expected.values[MEMORY_SLOT] = target;
        }
        let mut image = Image {
            bits: self.bytes,
            used: [0; 15],
            instruction: expected,
        };
        let q = canonical.prefix_slots();
        if let (Some(dst), Some(src)) = (slots.repeat, q.repeat) {
            image.bits[dst] = canonical.bytes[src];
            image.used[dst] = 0xff;
        }
        if relative.is_some()
            && let Some(n) = slots.repeat
        {
            let desired = inst.repeat_prefix();
            let raw = self.bytes[n] & 3;
            let kind = super::legacy::prefix_flags(inst.code()) & 7;
            let projected = |rep| {
                if super::legacy::repeat_allowed(kind, rep, false, false) {
                    rep
                } else {
                    0
                }
            };
            let rep = [raw, 2, 3]
                .into_iter()
                .find(|&r| projected(r) == desired)
                .ok_or(EditError::Layout)?;
            image.bits[n] = 0xf0 | rep;
            image.used[n] = 0xff;
        }
        let encoding = inst.code().encoding();
        let m = mem.map(|_| inst.memory_fields());
        let map = inst.code().opcode().map;
        let mut mr = canonical.field(ModRm).first().copied();
        let mut sib = canonical.field(Sib).first().copied();
        if self.range(Sib).is_some()
            && sib.is_none()
            && let (Some(mr), Some(m)) = (&mut mr, m)
        {
            if m.address_size == Some(super::Bitness::Bits16)
                || matches!(m.base, Register::RIP | Register::EIP)
            {
                return Err(EditError::Layout);
            }
            // A base-only ModRM can use the existing SIB's base with its no-index selector.
            sib = Some(0x20 | (*mr & 7));
            *mr = (*mr & !7) | 4;
        }
        if mr.is_some() != self.range(ModRm).is_some() || sib.is_some() != self.range(Sib).is_some()
        {
            return Err(EditError::Layout);
        }
        let mut ignore_mr = 0;
        let mut ignore_rex = 0;
        let mut legacy_w = None;
        if encoding == Encoding::Legacy {
            let rex = slots.extension.map(|p| self.bytes[p]);
            let wide = rex == Some(0xd5);
            let (mut choices, ignored) = legacy::spelling(
                inst.code(),
                self.bitness,
                m.is_some(),
                wide,
                mr.unwrap_or(0),
                &self.options,
            );
            if mr.is_some() {
                ignore_mr = ignored;
            } else {
                ignore_rex = ignored;
            }
            if choices != 0 {
                let rep = slots.repeat.map_or(0, |p| self.bytes[p] & 3);
                let w = slots
                    .extension
                    .map_or(0, |p| (self.bytes[p + usize::from(wide)] >> 3) & 1);
                let mut best = None;
                while choices != 0 {
                    let v = choices.trailing_zeros() as u8;
                    choices &= choices - 1;
                    let r = (v >> 2) | inst.repeat_prefix();
                    let width = (v >> 1) & 1;
                    if (v & 1 != 0) != slots.osz
                        || (r != 0) != (rep != 0)
                        || width != 0 && rex.is_none()
                    {
                        continue;
                    }
                    if r != 0
                        && super::legacy::repeat_allowed(
                            super::legacy::prefix_flags(inst.code()) & 7,
                            r,
                            inst.has_lock(),
                            m.is_some(),
                        ) != (inst.repeat_prefix() != 0)
                    {
                        continue;
                    }
                    let key = ((r ^ rep).count_ones() + u32::from(w ^ width), width, r);
                    best = Some(best.map_or(key, |b| core::cmp::min(b, key)));
                }
                let (_, width, repeat) = best.ok_or(EditError::Layout)?;
                legacy_w = Some(width);
                if let Some(n) = slots.repeat {
                    image.bits[n] = 0xf0 | repeat;
                    image.used[n] = 0xff;
                }
            }
        }
        if let Some(dst) = slots.extension {
            let src = q.extension.map(|p| &canonical.bytes()[p..]);
            let raw = &self.bytes()[dst..];
            let (b, x) = match m {
                Some(Memory { base, index, .. }) => (
                    !matches!(base, Register::INVALID | Register::EIP | Register::RIP),
                    index != Register::INVALID || sib.is_some(),
                ),
                None => (true, encoding == Encoding::Evex),
            };
            match (encoding, raw[0]) {
                (Encoding::Legacy, 0x40..=0x4f | 0xd5) => {
                    let mut payload = match src {
                        Some([0xd5, p, ..]) => *p,
                        Some([r @ 0x40..=0x4f, ..]) => r & 15,
                        _ => 0,
                    };
                    if let Some(w) = legacy_w {
                        payload = (payload & !8) | (w << 3);
                    }
                    let rex2 = raw[0] == 0xd5;
                    let pos = dst + usize::from(rex2);
                    image.bits[pos] = if rex2 {
                        (map << 7) | (payload & 0x7f)
                    } else {
                        0x40 | (payload & 15)
                    };
                    image.used[pos] = (if rex2 { 0xcc } else { 0x0c })
                        | (if b { 0x11 } else { 0 })
                        | (if x { 0x22 } else { 0 });
                    image.used[pos] &= !ignore_rex;
                    if !rex2 {
                        image.used[pos] &= 15
                    }
                }
                (Encoding::Vex, 0xc4 | 0xc5) | (Encoding::Xop, 0x8f) => {
                    let (p0, p1) = match src {
                        Some([0xc5, p, ..]) => ((p & 0x80) | 0x61, p & 0x7f),
                        Some([0xc4 | 0x8f, a, b, ..]) => (*a, *b),
                        _ => return Err(EditError::Layout),
                    };
                    let (free, ignored) =
                        vex::ignored_bits(inst.code(), self.bitness as u8, u8::from(m.is_some()));
                    ignore_mr = ignored;
                    if raw[0] == 0xc5 {
                        image.bits[dst + 1] = (p0 & 0x80) | (p1 & 0x7f);
                        image.used[dst + 1] = !(free & 0x7f);
                    } else {
                        image.bits[dst + 1] = p0;
                        image.bits[dst + 2] = p1;
                        image.used[dst + 1] = 0x9f | (u8::from(b) << 5) | (u8::from(x) << 6);
                        image.used[dst + 2] = !free;
                    }
                }
                (Encoding::Evex, 0x62) => {
                    let Some([0x62, p0, p1, p2, ..]) = src else {
                        return Err(EditError::Layout);
                    };
                    image.bits[dst + 1..dst + 4].copy_from_slice(&[*p0, *p1, *p2]);
                    image.used[dst + 1] = 0x97 | (if b { 0x28 } else { 0 }) | (u8::from(x) << 6);
                    let (free, ignored) =
                        evex::ignored_bits(inst.code(), self.bitness as u8, u8::from(m.is_some()));
                    image.used[dst + 2] = !free;
                    if m.is_some()
                        && !x
                        && self.bitness == super::Bitness::Bits64
                        && self.options.apx
                    {
                        // In an APX memory form U is the high index bit.
                        image.used[dst + 2] &= !4;
                    }
                    ignore_mr = ignored;
                    let ctrl = inst.code().evex_form().expect("EVEX encoding").ctrl;
                    let vector = ctrl & 3 == 0;
                    let flexible_length = vector && (ctrl >> 2) & 3 == 3;
                    let b_selects_length = vector && m.is_none() && (ctrl >> 4) & 3 == 1;
                    let mods = inst.modifiers();
                    let mut use_ll = mods.rounding.is_some()
                        || !mods.suppress_exceptions && (!flexible_length || raw[3] & 0x60 == 0x60);
                    let b0_changes = (raw[3] ^ p2) & (if use_ll { 0x70 } else { 0x10 });
                    if b_selects_length && (raw[3] & 0x10 != 0 || b0_changes.count_ones() > 1) {
                        image.bits[dst + 3] |= 0x10;
                        use_ll = false;
                    }
                    image.used[dst + 3] = if use_ll { 0xff } else { 0x9f };
                }
                _ => return Err(EditError::Layout),
            }
        }
        for (kind, r) in self.ranges() {
            let width = r.len();
            let bytes = match kind {
                Prefix => continue,
                Escape => match map {
                    1 => &[0x0f][..],
                    2 => &[0x0f, 0x38],
                    3 => &[0x0f, 0x3a],
                    4 => &[0x0f, 0x0f],
                    _ => return Err(EditError::Layout),
                },
                ModRm => mr.as_slice(),
                Sib => sib.as_slice(),
                k => canonical.field(k),
            };
            if bytes.len() != width {
                return Err(EditError::Layout);
            }
            if matches!(kind, Displacement | Immediate2)
                || kind == Immediate && !matches!(encoding, Encoding::Vex | Encoding::Xop)
            {
                continue;
            }
            image.bits[r.clone()].copy_from_slice(bytes);
            image.used[r.clone()].fill(0xff);
            if kind == ModRm {
                image.used[r.start] &= !ignore_mr;
            }
            if kind == Sib && m.is_some_and(|m| m.index == Register::INVALID) {
                image.used[r.start] = 0x3f;
            }
            if kind == Immediate {
                image.used[r.clone()].fill(0);
                if inst
                    .code()
                    .literals()
                    .first()
                    .is_none_or(|lit| lit.field < 8)
                {
                    image.used[r.start] = 0xf0;
                }
            }
        }
        Ok(image)
    }
}
