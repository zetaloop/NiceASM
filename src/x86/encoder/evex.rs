use super::{Address, EncodeError, displacement, number, register_size, segment_byte};
use crate::x86::{
    Bitness, Instruction, Register,
    evex::{Field, Form},
    generated::evex,
    instruction::{BROADCAST, DEFAULT_FLAGS, MASK, NO_FLAGS, ROUNDING, SAE, ZEROING},
};

const fn bank_count(bank: Register, gprs: u8) -> u8 {
    if matches!(bank, Register::K0 | Register::TMM0) {
        8
    } else {
        gprs
    }
}

#[inline]
pub(super) const fn encode(
    form: &Form,
    bits: Bitness,
    inst: &Instruction,
    ip: u64,
    buf: &mut super::Buffer,
) -> Result<usize, EncodeError> {
    if inst.has_legacy_modifiers() {
        return Err(EncodeError::Modifiers);
    }
    let bindings = evex::FIELDS[form.shape as usize];
    let mut r = form.group >> 4;
    let mut n = 0u8;
    let mut b = 0u8;
    let mut x = 0u8;
    let memory = inst.has_memory();
    let mut addr_size = None;
    let mut imm = 0u64;
    let mut tail = 0u8;
    let gprs = if matches!(bits, Bitness::Bits64) {
        32
    } else {
        8
    };

    let mut i = 0;
    while i < bindings.len() {
        let field = bindings[i];
        let slot_bank = form.bank(i);
        match field {
            Field::Memory => {}
            Field::VecRm | Field::GprRm | Field::MaskRm if memory => {}
            Field::Fixed => {
                if inst.registers[i].0 != slot_bank.0 {
                    return Err(EncodeError::Operands);
                }
            }
            Field::AddrR => {
                let reg = inst.registers[i];
                let (bank, count, size) = match register_size(reg) {
                    Some(Bitness::Bits32) => (Register::EAX, gprs, Bitness::Bits32),
                    Some(Bitness::Bits64) if matches!(bits, Bitness::Bits64) => {
                        (Register::RAX, 32, Bitness::Bits64)
                    }
                    _ => return Err(EncodeError::Operands),
                };
                addr_size = Some(size);
                r = need!(number(reg, bank, count), Operands);
            }
            Field::R => {
                let n_regs = bank_count(slot_bank, gprs);
                r = need!(number(inst.registers[i], slot_bank, n_regs), Operands);
            }
            Field::RCheck => {
                r = need!(number(inst.registers[i], slot_bank, 8), Operands);
            }
            Field::N => {
                let n_regs = bank_count(slot_bank, gprs);
                n = need!(number(inst.registers[i], slot_bank, n_regs), Operands);
            }
            Field::NNoRsp => {
                let v = need!(number(inst.registers[i], slot_bank, gprs), Operands);
                if v == 4 {
                    return Err(EncodeError::Operands);
                }
                n = v;
            }
            Field::VecB | Field::VecRm => {
                let v = need!(number(inst.registers[i], slot_bank, gprs), Operands);
                b = v & 15;
                x = (v >> 4) << 3;
            }
            Field::VecBCheck => {
                b = need!(number(inst.registers[i], slot_bank, 8), Operands);
            }
            Field::GprB | Field::GprRm => {
                b = need!(number(inst.registers[i], slot_bank, gprs), Operands);
            }
            Field::GprBNoRsp => {
                let v = need!(number(inst.registers[i], slot_bank, gprs), Operands);
                if v == 4 {
                    return Err(EncodeError::Operands);
                }
                b = v;
            }
            Field::MaskB | Field::MaskRm => {
                b = need!(number(inst.registers[i], slot_bank, 8), Operands);
            }
            Field::ImmOne => {
                if inst.values[0] != 1 {
                    return Err(EncodeError::Operands);
                }
            }
            Field::Imm => {
                let literal = &inst.code().literals()[0];
                imm = pass!(literal.encode(inst.values[0], bits));
                tail = literal.field / 8;
            }
        }
        i += 1;
    }

    if !form.distinct(inst) || (form.flags & Form::R_EXT_ZERO != 0 && r >= 8) {
        return Err(EncodeError::Operands);
    }

    let ctrl = form.ctrl;
    let space = ctrl & 3;
    let vl = (ctrl >> 2) & 3;
    let b1 = (ctrl >> 4) & 3;
    let reg_ok = (ctrl >> 6) & 1 != 0;
    let nd = ctrl >> 7;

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
                (def_ll, bcast, sc as i64)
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
            if !matches!(bits, Bitness::Bits64)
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
            if !matches!(bits, Bitness::Bits64)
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

    let allowed = if form.flags & Form::NO_ADDR16 != 0 {
        0b110
    } else {
        0b111
    };
    let size = pass!(inst.encoding_size(bits, memory, addr_size, allowed));

    let address = if memory {
        Some(pass!(Address::new(
            bits,
            size,
            inst,
            form.index_bank(),
            form.flags & Form::SIB != 0,
            32,
            disp_scale,
        )))
    } else {
        None
    };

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

    let segment = pass!(segment_byte(inst.segment(), bits, 0));
    let mut pos = 0;
    if let Some(seg) = segment {
        buf[pos] = seg;
        pos += 1;
    }
    if size as u8 != bits as u8 {
        buf[pos] = 0x67;
        pos += 1;
    }
    super::put(
        buf,
        pos,
        &[0x62, p0, p1, p2, opcode.byte, mr | ((r & 7) << 3)],
    );
    pos += 6;
    let disp_pos = pos + matches!(&address, Some(a) if a.sib.is_some()) as usize;
    if let Some(a) = &address {
        if let Some(sib) = a.sib {
            buf[pos] = sib;
            pos += 1;
        }
        super::put(buf, pos, &a.disp.to_le_bytes());
        pos += a.width as usize;
    }
    super::put(buf, pos, &imm.to_le_bytes());
    pos += tail as usize;
    if pos > 15 {
        return Err(EncodeError::TooLong);
    }
    if let Some(a) = &address
        && a.relative.0 != Register::INVALID.0
    {
        let rel = pass!(displacement(
            a.relative,
            a.disp,
            ip.wrapping_add(pos as u64)
        )) as u32;
        super::put(buf, disp_pos, &rel.to_le_bytes());
    }
    Ok(pos)
}
