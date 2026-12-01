use super::{Address, EncodeError, displacement, number, register_size, segment_byte};
use crate::x86::{
    Bitness, Broadcast, Instruction, Register,
    evex::{Field, Form},
    generated::evex,
    instruction::{
        BROADCAST, BROADCAST_KIND, DEFAULT_FLAGS, MASK, NO_FLAGS, ROUNDING, SAE, ZEROING,
    },
};

fn bank_count(bank: Register, gprs: u8) -> u8 {
    if matches!(bank, Register::K0 | Register::TMM0) {
        8
    } else {
        gprs
    }
}

#[inline]
pub(super) fn encode(
    form: &Form,
    bits: Bitness,
    inst: &Instruction,
    ip: u64,
    out: &mut [u8; 15],
) -> Result<usize, EncodeError> {
    if inst.has_legacy_modifiers() {
        return Err(EncodeError::Modifiers);
    }
    let bindings = evex::FIELDS[usize::from(form.shape)];
    let mut r = form.group >> 4;
    let mut n = 0u8;
    let mut b = 0u8;
    let mut x = 0u8;
    let mut mem = None;
    let mut addr_size = None;
    let mut imm = 0u64;
    let mut tail = 0u8;
    let gprs = if bits == Bitness::Bits64 { 32 } else { 8 };

    for (i, &field) in bindings.iter().enumerate() {
        let slot_bank = form.bank(i);
        match field {
            Field::Memory => mem = Some(inst.memory()),
            Field::VecRm | Field::GprRm | Field::MaskRm if inst.memory_operand(i) => {
                mem = Some(inst.memory());
            }
            Field::Fixed => {
                if inst.registers[i] != slot_bank {
                    return Err(EncodeError::Operands);
                }
            }
            Field::AddrR => {
                let reg = inst.registers[i];
                let (bank, count, size) = match register_size(reg) {
                    Some(Bitness::Bits32) => (Register::EAX, gprs, Bitness::Bits32),
                    Some(Bitness::Bits64) if bits == Bitness::Bits64 => {
                        (Register::RAX, 32, Bitness::Bits64)
                    }
                    _ => return Err(EncodeError::Operands),
                };
                addr_size = Some(size);
                r = number(reg, bank, count).ok_or(EncodeError::Operands)?;
            }
            Field::R => {
                let n_regs = bank_count(slot_bank, gprs);
                r = number(inst.registers[i], slot_bank, n_regs).ok_or(EncodeError::Operands)?;
            }
            Field::RCheck => {
                r = number(inst.registers[i], slot_bank, 8).ok_or(EncodeError::Operands)?;
            }
            Field::N => {
                let n_regs = bank_count(slot_bank, gprs);
                n = number(inst.registers[i], slot_bank, n_regs).ok_or(EncodeError::Operands)?;
            }
            Field::NNoRsp => {
                let v = number(inst.registers[i], slot_bank, gprs).ok_or(EncodeError::Operands)?;
                if v == 4 {
                    return Err(EncodeError::Operands);
                }
                n = v;
            }
            Field::VecB | Field::VecRm => {
                let v = number(inst.registers[i], slot_bank, gprs).ok_or(EncodeError::Operands)?;
                b = v & 15;
                x = (v >> 4) << 3;
            }
            Field::VecBCheck => {
                b = number(inst.registers[i], slot_bank, 8).ok_or(EncodeError::Operands)?;
            }
            Field::GprB | Field::GprRm => {
                b = number(inst.registers[i], slot_bank, gprs).ok_or(EncodeError::Operands)?;
            }
            Field::GprBNoRsp => {
                let v = number(inst.registers[i], slot_bank, gprs).ok_or(EncodeError::Operands)?;
                if v == 4 {
                    return Err(EncodeError::Operands);
                }
                b = v;
            }
            Field::MaskB | Field::MaskRm => {
                b = number(inst.registers[i], slot_bank, 8).ok_or(EncodeError::Operands)?;
            }
            Field::ImmOne => {
                if inst.values[0] != 1 {
                    return Err(EncodeError::Operands);
                }
            }
            Field::UImm8 => {
                imm = u64::from(u8::try_from(inst.values[0]).map_err(|_| EncodeError::Operands)?);
                tail = 1;
            }
            Field::UImm32 => {
                imm = u64::from(u32::try_from(inst.values[0]).map_err(|_| EncodeError::Operands)?);
                tail = 4;
            }
            Field::SImm8 => {
                let v = inst.values[0];
                if (v as i8 as i64 as u64) != v {
                    return Err(EncodeError::Operands);
                }
                imm = v;
                tail = 1;
            }
            Field::SImm16 => {
                let v = inst.values[0];
                if (v as i16 as i64 as u64) != v {
                    return Err(EncodeError::Operands);
                }
                imm = v;
                tail = 2;
            }
            Field::SImm32 => {
                let v = inst.values[0];
                if (v as i32 as i64 as u64) != v {
                    return Err(EncodeError::Operands);
                }
                imm = v;
                tail = 4;
            }
        }
    }

    if !form.distinct(inst, bits) || (form.flags & Form::R_EXT_ZERO != 0 && r >= 8) {
        return Err(EncodeError::Operands);
    }

    let ctrl = form.ctrl;
    let space = ctrl & 3;
    let vl = (ctrl >> 2) & 3;
    let b1 = (ctrl >> 4) & 3;
    let reg_ok = (ctrl >> 6) & 1 != 0;
    let nd = ctrl >> 7;
    let memory = mem.is_some();

    let raw = inst.raw_flags();
    let aaa = ((raw >> MASK) & 7) as u8;
    let z = ((raw >> ZEROING) & 1) as u8;
    let bcast = ((raw >> BROADCAST) & 1) as u8;
    let sae = ((raw >> SAE) & 1) as u8;
    let rnd = ((raw >> ROUNDING) & 7) as u8;
    let nf = ((raw >> NO_FLAGS) & 1) as u8;
    let dfv = ((raw >> DEFAULT_FLAGS) & 15) as u8;

    let (mut p2, p1_vvvv, disp_scale) = match space {
        0 => {
            if nf != 0 || dfv != 0 {
                return Err(EncodeError::Modifiers);
            }
            match form.flags & 7 {
                0 if aaa != 0 || z != 0 => return Err(EncodeError::Modifiers),
                1 if z != 0 => return Err(EncodeError::Modifiers),
                2 if z != 0 && (memory || aaa == 0) => return Err(EncodeError::Modifiers),
                3 if z != 0 && aaa == 0 => return Err(EncodeError::Modifiers),
                4 if aaa == 0 || z != 0 => return Err(EncodeError::Modifiers),
                _ => {}
            }
            let def_ll = if vl == 3 { 0 } else { vl };
            let (llrc, b_bit, scale) = if memory {
                if sae != 0 || rnd != 0 {
                    return Err(EncodeError::Modifiers);
                }
                let sc = form.scale(bcast);
                if sc == 0 {
                    return Err(if bcast == 0 && form.scale(1) == 0 {
                        EncodeError::Operands
                    } else {
                        EncodeError::Modifiers
                    });
                }
                if bcast != 0 {
                    let raw_kind = (raw >> BROADCAST_KIND) & 7;
                    if raw_kind != 0
                        && Broadcast::from_raw_kind(raw_kind).count() != Some(form.scale(0) / sc)
                    {
                        return Err(EncodeError::Modifiers);
                    }
                }
                (def_ll, bcast, i64::from(sc))
            } else {
                if !reg_ok {
                    return Err(EncodeError::Operands);
                }
                if bcast != 0 {
                    return Err(EncodeError::Modifiers);
                }
                if rnd != 0 {
                    if b1 != 3 {
                        return Err(EncodeError::Modifiers);
                    }
                    (rnd - 1, 1, 1)
                } else if sae != 0 {
                    if b1 != 2 {
                        return Err(EncodeError::Modifiers);
                    }
                    (0, 1, 1)
                } else {
                    (def_ll, 0, 1)
                }
            };
            (
                (z << 7) | (llrc << 5) | (b_bit << 4) | aaa,
                (!n & 15) << 3,
                scale,
            )
        }
        1 => {
            if bits != Bitness::Bits64
                || aaa != 0
                || z != 0
                || bcast != 0
                || sae != 0
                || rnd != 0
                || dfv != 0
            {
                return Err(EncodeError::Modifiers);
            }
            if (memory && form.scale(nd) == 0) || (!memory && !reg_ok) {
                return Err(EncodeError::Operands);
            }
            let nf_bit = match (b1, nf) {
                (0, 0) => 0,
                (1, 0) => 1,
                (2, 1) => 1,
                (3, v) => v,
                _ => return Err(EncodeError::Modifiers),
            };
            ((nd << 4) | (nf_bit << 2), (!n & 15) << 3, 1)
        }
        _ => {
            if bits != Bitness::Bits64
                || aaa != 0
                || z != 0
                || bcast != 0
                || sae != 0
                || rnd != 0
                || nf != 0
            {
                return Err(EncodeError::Modifiers);
            }
            if (memory && form.scale(nd) == 0) || (!memory && !reg_ok) {
                return Err(EncodeError::Operands);
            }
            ((nd << 4) | (form.group & 15), dfv << 3, 1)
        }
    };

    let requested = match (inst.address_size(), addr_size) {
        (Some(a), Some(b)) if a != b => return Err(EncodeError::Address),
        (a, b) => a
            .or(b)
            .or_else(|| mem.and_then(|m| register_size(m.base).or_else(|| register_size(m.index)))),
    };
    let size = match requested {
        Some(s) => s,
        None if bits == Bitness::Bits16 && form.flags & Form::NO_ADDR16 != 0 => Bitness::Bits32,
        None => bits,
    };
    if (form.flags & Form::NO_ADDR16 != 0 && size == Bitness::Bits16)
        || matches!(
            (bits, size),
            (Bitness::Bits64, Bitness::Bits16)
                | (Bitness::Bits16 | Bitness::Bits32, Bitness::Bits64)
        )
    {
        return Err(EncodeError::Address);
    }

    let address = mem
        .map(|m| {
            Address::new(
                bits,
                size,
                m,
                form.index_bank(),
                form.flags & Form::SIB != 0,
                32,
                disp_scale,
            )
        })
        .transpose()?;

    let (mr, ubit, v4) = if let Some(a) = &address {
        b = a.b << 3;
        x = (a.x & 1) << 3;
        if form.index != 0 {
            (a.mr, 1, a.x >> 1)
        } else {
            (a.mr, (a.x >> 1) ^ 1, n >> 4)
        }
    } else {
        (0xc0 | (b & 7), 1, n >> 4)
    };
    if space != 2 {
        p2 |= (!v4 & 1) << 3;
    }

    let opcode = inst.code().opcode();
    let p0 =
        (!r & 8) << 4 | (!x & 8) << 3 | (!b & 8) << 2 | (!r & 16) | ((b & 16) >> 1) | opcode.map;
    let p1 = (form.prefix & 0x83) | p1_vvvv | (ubit << 2);

    let segment = segment_byte(inst.segment(), bits, 0)?;
    let mut buf = [0u8; 32];
    let mut pos = 0;
    if let Some(seg) = segment {
        buf[pos] = seg;
        pos += 1;
    }
    if size != bits {
        buf[pos] = 0x67;
        pos += 1;
    }
    buf[pos..pos + 6].copy_from_slice(&[0x62, p0, p1, p2, opcode.byte, mr | ((r & 7) << 3)]);
    pos += 6;
    let disp_pos = pos + usize::from(address.as_ref().is_some_and(|a| a.sib.is_some()));
    if let Some(a) = &address {
        if let Some(sib) = a.sib {
            buf[pos] = sib;
            pos += 1;
        }
        buf[pos..pos + 8].copy_from_slice(&a.disp.to_le_bytes());
        pos += usize::from(a.width);
    }
    buf[pos..pos + 8].copy_from_slice(&imm.to_le_bytes());
    pos += usize::from(tail);
    if pos > 15 {
        return Err(EncodeError::TooLong);
    }
    if let Some(a) = &address
        && a.relative != Register::INVALID
    {
        let rel = displacement(a.relative, a.disp, ip.wrapping_add(pos as u64))? as u32;
        buf[disp_pos..disp_pos + 4].copy_from_slice(&rel.to_le_bytes());
    }
    out[..pos].copy_from_slice(&buf[..pos]);
    Ok(pos)
}
