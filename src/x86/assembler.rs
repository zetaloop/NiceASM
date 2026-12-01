use alloc::vec::Vec;
use core::fmt;

use super::encoder::{EncodeError, encode_into};
use super::generated::{
    MNEMONIC_OFFSETS, MODES, OPERAND_SLOTS, REG_CLASS_IDS, REG_CLASS_MASKS, SELECT_FLAGS,
};
use super::instruction::Header;
use super::metadata::{OperandLayout, Slot};
use super::{
    Bitness, Broadcast, Code, Error, Instruction, Memory, Mnemonic, Modifiers, Operand, Register,
};

const _: () = assert!(OPERAND_SLOTS == 5);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssembleError {
    InvalidMnemonic,
    AmbiguousSize,
    Operand(Error),
    Encode(EncodeError),
}

impl fmt::Display for AssembleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMnemonic => f.write_str("invalid instruction mnemonic"),
            Self::AmbiguousSize => f.write_str("ambiguous memory or broadcast operand size"),
            Self::Operand(err) => fmt::Display::fmt(err, f),
            Self::Encode(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl core::error::Error for AssembleError {}

impl From<Error> for AssembleError {
    #[inline]
    fn from(err: Error) -> Self {
        Self::Operand(err)
    }
}

impl From<EncodeError> for AssembleError {
    #[inline]
    fn from(err: EncodeError) -> Self {
        Self::Encode(err)
    }
}

const fn error_rank(err: EncodeError) -> u8 {
    match err {
        EncodeError::Displacement => 5,
        EncodeError::TooLong => 4,
        EncodeError::Address => 3,
        EncodeError::Modifiers => 2,
        EncodeError::Operands => 1,
        EncodeError::Bitness | EncodeError::InvalidCode => 0,
    }
}

fn record_error(best: &mut Option<EncodeError>, err: EncodeError) {
    if best.is_none_or(|prev| error_rank(err) > error_rank(prev)) {
        *best = Some(err);
    }
}

#[inline]
fn classes_fit(raw_id: u16, reg_bits: &[u32; OPERAND_SLOTS]) -> bool {
    let masks = &REG_CLASS_MASKS[usize::from(REG_CLASS_IDS[raw_id as usize])];
    (reg_bits[0] & !masks[0])
        | (reg_bits[1] & !masks[1])
        | (reg_bits[2] & !masks[2])
        | (reg_bits[3] & !masks[3])
        | (reg_bits[4] & !masks[4])
        == 0
}

pub(crate) fn select_into(
    bitness: Bitness,
    mnemonic: Mnemonic,
    operands: &[Operand],
    modifiers: Modifiers,
    ip: Option<u64>,
    out: &mut [u8; 15],
) -> Result<(Instruction, usize), AssembleError> {
    let m_idx = mnemonic.0 as usize;
    let Some(&start) = MNEMONIC_OFFSETS.get(m_idx) else {
        return Err(AssembleError::InvalidMnemonic);
    };
    let Some(&end) = MNEMONIC_OFFSETS.get(m_idx + 1) else {
        return Err(AssembleError::InvalidMnemonic);
    };
    if start == end {
        return Err(AssembleError::InvalidMnemonic);
    }
    if operands.len() > OPERAND_SLOTS {
        return Err(AssembleError::Operand(Error::OperandCount));
    }

    let mut template = Instruction::default();
    template.set_modifiers(modifiers)?;
    let mut slots = [Slot::Register; OPERAND_SLOTS];
    let mut reg_bits = [0u32; OPERAND_SLOTS];
    let mut literals = 0u8;
    let mut mem_operand: Option<Memory> = None;
    let mut branch_target: Option<u64> = None;
    let mut count_checked = false;
    let mut invalid_kind = false;

    for (i, &operand) in operands.iter().enumerate() {
        match operand {
            Operand::Register(reg) => {
                slots[i] = Slot::Register;
                reg_bits[i] = 1u32 << u32::from(reg.class().0);
                if let Some(slot) = template.registers.get_mut(i) {
                    *slot = reg;
                } else {
                    invalid_kind = true;
                }
            }
            Operand::Memory(mem) => {
                if mem_operand.is_some() {
                    invalid_kind = true;
                } else {
                    mem_operand = Some(mem);
                    slots[i] = Slot::Memory;
                    template.set_memory(mem)?;
                }
            }
            Operand::Immediate(val) => {
                if literals == 0 {
                    slots[i] = Slot::Immediate;
                    template.values[0] = val;
                } else if literals == 1 {
                    slots[i] = Slot::Immediate2;
                    template.values[1] = val;
                } else {
                    invalid_kind = true;
                }
                literals += 1;
            }
            Operand::Branch(dest) => {
                if literals != 0 {
                    invalid_kind = true;
                } else {
                    slots[i] = Slot::Branch;
                    template.values[0] = dest;
                    branch_target = Some(dest);
                    literals = 1;
                }
            }
            Operand::FarBranch { segment, offset } => {
                if literals != 0 {
                    invalid_kind = true;
                } else {
                    slots[i] = Slot::FarBranch;
                    template.values[0] = u64::from(offset) | (u64::from(segment) << 32);
                    literals = 1;
                }
            }
        }
    }

    let mode_bit = 1u8 << (bitness as u8);
    if invalid_kind {
        if !(start..end).any(|id| MODES[id as usize] & mode_bit != 0) {
            return Err(AssembleError::Encode(EncodeError::Bitness));
        }
        if !(start..end).any(|id| {
            MODES[id as usize] & mode_bit != 0
                && usize::from(Code(id).forms()[0].count) == operands.len()
        }) {
            return Err(AssembleError::Operand(Error::OperandCount));
        }
        return Err(AssembleError::Operand(Error::OperandKind));
    }

    let input_layout = OperandLayout {
        slots,
        count: operands.len() as u8,
    };
    let eval_ip = match ip {
        Some(addr) => addr,
        None => branch_target
            .or_else(|| {
                mem_operand.and_then(|m| {
                    matches!(m.base, Register::RIP | Register::EIP).then_some(m.displacement as u64)
                })
            })
            .unwrap_or(0),
    };

    let has_evex_mods = template.has_evex_modifiers();
    let has_legacy_mods = template.has_legacy_modifiers();
    let need_size_check =
        mem_operand.is_some_and(|m| m.size == 0) || modifiers.broadcast == Some(Broadcast::Auto);

    let mut mode_matched = false;
    let mut layout_matched = false;
    let mut size_rejected = false;
    let mut best_err: Option<EncodeError> = None;
    let mut best_tier = u8::MAX;
    let mut best_score = (u8::MAX, usize::MAX);
    let mut best_code = Code::INVALID;
    let mut best_len = 0usize;
    let mut first_size_sig: Option<(u16, u8)> = None;
    let mut cand_buf = [0u8; 15];

    for raw_id in start..end {
        let flags = SELECT_FLAGS[raw_id as usize];
        if flags & 1 != 0 {
            continue;
        }
        let tier = flags >> 4;
        if tier > best_tier {
            break;
        }
        if MODES[raw_id as usize] & mode_bit == 0 {
            continue;
        }
        mode_matched = true;
        let code = Code(raw_id);
        let forms = code.forms();
        if usize::from(forms[0].count) == operands.len() {
            count_checked = true;
        } else {
            continue;
        }
        if forms[0] != input_layout && forms[1] != input_layout {
            continue;
        }
        layout_matched = true;

        if !classes_fit(raw_id, &reg_bits) {
            record_error(&mut best_err, EncodeError::Operands);
            continue;
        }
        if (has_evex_mods && tier != 3) || (has_legacy_mods && tier != 0) {
            record_error(&mut best_err, EncodeError::Modifiers);
            continue;
        }

        let mut size_sig = (0u16, 0u8);
        if let Some(mem) = mem_operand {
            let (unbroadcast, broadcast) = code.memory_sizes();
            let expected = if modifiers.broadcast.is_some() {
                if broadcast == 0 {
                    record_error(&mut best_err, EncodeError::Modifiers);
                    continue;
                }
                broadcast
            } else {
                unbroadcast
            };
            if mem.size != 0 && mem.size != expected {
                size_rejected = true;
                continue;
            }
            let ratio = if modifiers.broadcast.is_some() {
                (unbroadcast / broadcast) as u8
            } else {
                0
            };
            size_sig = (expected, ratio);
        }

        template.header = Header {
            code,
            layout: input_layout,
        };
        match encode_into(bitness, &template, eval_ip, &mut cand_buf) {
            Ok(len) => {
                if need_size_check {
                    if let Some(prev) = first_size_sig {
                        if prev != size_sig {
                            return Err(AssembleError::AmbiguousSize);
                        }
                    } else {
                        first_size_sig = Some(size_sig);
                    }
                }
                best_tier = tier;
                let penalty = (flags >> (1 + bitness as u8)) & 1;
                let score = (penalty, len);
                if score < best_score {
                    best_score = score;
                    best_code = code;
                    best_len = len;
                    out[..len].copy_from_slice(&cand_buf[..len]);
                }
            }
            Err(err) => record_error(&mut best_err, err),
        }
    }

    if best_code != Code::INVALID {
        template.header = Header {
            code: best_code,
            layout: input_layout,
        };
        template.clear_broadcast_kind();
        return Ok((template, best_len));
    }

    if !mode_matched {
        return Err(AssembleError::Encode(EncodeError::Bitness));
    }
    if !count_checked {
        return Err(AssembleError::Operand(Error::OperandCount));
    }
    if !layout_matched {
        return Err(AssembleError::Operand(Error::OperandKind));
    }
    if size_rejected {
        for raw_id in start..end {
            let flags = SELECT_FLAGS[raw_id as usize];
            if flags & 1 != 0 || MODES[raw_id as usize] & mode_bit == 0 {
                continue;
            }
            let code = Code(raw_id);
            let forms = code.forms();
            if (forms[0] != input_layout && forms[1] != input_layout)
                || !classes_fit(raw_id, &reg_bits)
            {
                continue;
            }
            template.header = Header {
                code,
                layout: input_layout,
            };
            if encode_into(bitness, &template, eval_ip, &mut cand_buf).is_ok() {
                return Err(AssembleError::Operand(Error::MemorySize));
            }
        }
    }
    Err(AssembleError::Encode(
        best_err.unwrap_or(EncodeError::Operands),
    ))
}

/// Selects and appends the shortest canonical encoding of `(mnemonic, operands)` at `ip`.
#[inline]
pub fn assemble(
    bitness: Bitness,
    mnemonic: Mnemonic,
    operands: &[Operand],
    ip: u64,
    output: &mut Vec<u8>,
) -> Result<usize, AssembleError> {
    assemble_with(
        bitness,
        mnemonic,
        operands,
        Modifiers::default(),
        ip,
        output,
    )
}

/// Selects and appends the shortest canonical encoding of `(mnemonic, operands, modifiers)` at `ip`.
pub fn assemble_with(
    bitness: Bitness,
    mnemonic: Mnemonic,
    operands: &[Operand],
    modifiers: Modifiers,
    ip: u64,
    output: &mut Vec<u8>,
) -> Result<usize, AssembleError> {
    let mut buf = [0u8; 15];
    let (_, len) = select_into(bitness, mnemonic, operands, modifiers, Some(ip), &mut buf)?;
    output.extend_from_slice(&buf[..len]);
    Ok(len)
}
