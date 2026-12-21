use alloc::vec::Vec;
use core::fmt;

use super::encoder::{Buffer, EncodeError, encode_into, encoding_requirements};
use super::generated::{
    MNEMONIC_OFFSETS, MODES, OPERAND_SLOTS, REG_CLASS_IDS, REG_CLASS_MASKS, SELECT_FLAGS,
    assembly_size,
};
use super::metadata::{OperandLayout, Slot};
use super::{
    Bitness, Broadcast, Code, Error, Feature, Instruction, Memory, Mnemonic, Modifiers, Operand,
    Register,
};

const _: () = assert!(OPERAND_SLOTS == 5);

/// A mnemonic with an optional stack operand width for encoding selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Assembly {
    pub mnemonic: Mnemonic,
    pub size: Option<Bitness>,
}

impl Assembly {
    #[doc(hidden)]
    pub fn resolve_address(self, operands: &mut [Operand]) {
        if self.mnemonic.takes_target()
            && let [Operand::Immediate(address)] = operands
        {
            operands[0] = Operand::Branch(*address);
        }
    }

    /// Looks up a mnemonic or a width-qualified spelling such as `pushw` or `retfq`.
    pub const fn from_name(name: &str) -> Option<Self> {
        if let Some(mnemonic) = Mnemonic::from_name(name) {
            return Some(Self {
                mnemonic,
                size: None,
            });
        }
        let size = match name.as_bytes().last() {
            Some(b'w' | b'W') => Bitness::Bits16,
            Some(b'd' | b'D') => Bitness::Bits32,
            Some(b'q' | b'Q') => Bitness::Bits64,
            _ => return None,
        };
        match Mnemonic::from_name(name.split_at(name.len() - 1).0) {
            Some(op) if op.accepts_size(size) => Some(op.with_size(size)),
            _ => None,
        }
    }
}

impl From<Mnemonic> for Assembly {
    fn from(mnemonic: Mnemonic) -> Self {
        Self {
            mnemonic,
            size: None,
        }
    }
}

impl Mnemonic {
    /// Selects the stack operand width independently of the immediate or displacement width.
    pub const fn with_size(self, size: Bitness) -> Assembly {
        Assembly {
            mnemonic: self,
            size: Some(size),
        }
    }
}

impl Code {
    /// Recovers the assembly request, including the stack width when the mnemonic has several.
    pub fn assembly(self, bits: Bitness) -> Assembly {
        Assembly {
            mnemonic: self.mnemonic(),
            size: assembly_size(self, bits),
        }
    }
}

/// The code width, optionally paired with a caller-supplied CPU feature query.
pub trait AssemblyTarget {
    fn bitness(&self) -> Bitness;
    fn cpu(&mut self) -> Option<&mut dyn FnMut(Feature) -> Option<bool>>;
}

impl AssemblyTarget for Bitness {
    fn bitness(&self) -> Bitness {
        *self
    }
    fn cpu(&mut self) -> Option<&mut dyn FnMut(Feature) -> Option<bool>> {
        None
    }
}

impl<F: FnMut(Feature) -> Option<bool>> AssemblyTarget for (Bitness, F) {
    fn bitness(&self) -> Bitness {
        self.0
    }
    fn cpu(&mut self) -> Option<&mut dyn FnMut(Feature) -> Option<bool>> {
        Some(&mut self.1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssembleError {
    InvalidMnemonic,
    AmbiguousSize,
    UnsupportedTarget,
    Operand(Error),
    Encode(EncodeError),
}

impl fmt::Display for AssembleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMnemonic => f.write_str("invalid instruction mnemonic"),
            Self::AmbiguousSize => f.write_str("ambiguous memory or broadcast operand size"),
            Self::UnsupportedTarget => {
                f.write_str("no encoding known to be supported by the target CPU")
            }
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

#[inline]
pub(crate) fn select_into(
    mut target: impl AssemblyTarget,
    mnemonic: Assembly,
    operands: &[Operand],
    modifiers: Modifiers,
    ip: Option<u64>,
    out: &mut [u8; 15],
) -> Result<(Instruction, usize), AssembleError> {
    let bits = target.bitness();
    let mut accept = target.cpu().map(|read| {
        move |code: Code, raw: &[u8]| {
            encoding_requirements(bits, code, raw).supported_by(&mut *read) == Some(true)
        }
    });
    select(
        bits,
        mnemonic,
        operands,
        modifiers,
        ip,
        out,
        accept.as_mut().map(|f| f as &mut Candidate<'_>),
    )
}

pub(crate) type Candidate<'a> = dyn FnMut(Code, &[u8]) -> bool + 'a;

pub(crate) fn select(
    bitness: Bitness,
    request: Assembly,
    operands: &[Operand],
    modifiers: Modifiers,
    ip: Option<u64>,
    out: &mut [u8; 15],
    mut accept: Option<&mut Candidate<'_>>,
) -> Result<(Instruction, usize), AssembleError> {
    let m_idx = request.mnemonic.0 as usize;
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
    template.header.layout = input_layout;
    template.apply_modifiers(modifiers, mem_operand.is_some())?;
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
        mem_operand.is_some_and(|m| m.size == 0 || m.broadcast == Some(Broadcast::Auto));

    let mut mode_matched = false;
    let mut layout_matched = false;
    let mut size_rejected = false;
    let mut target_rejected = false;
    let mut best_err: Option<EncodeError> = None;
    let mut best_tier = u8::MAX;
    let mut best_score = (u8::MAX, usize::MAX);
    let mut best_code = Code::INVALID;
    let mut best_len = 0usize;
    let mut first_size_sig = None;
    let mut cand_buf = Buffer::default();
    // A segment selector's own width says nothing about the size of its stack slot.
    let explicit = request.size.is_some()
        || mem_operand.is_some_and(|m| m.size != 0)
        || reg_bits[0] & !(1 << super::RegisterClass::SR.0) != 0;
    let eligible = if explicit { mode_bit } else { mode_bit << 3 };
    let fits_size = |code| {
        request
            .size
            .is_none_or(|size| assembly_size(code, bitness) == Some(size))
    };

    for raw_id in start..end {
        let flags = SELECT_FLAGS[raw_id as usize];
        if flags & 1 != 0 {
            continue;
        }
        let tier = flags >> 4;
        if tier > best_tier {
            break;
        }
        if MODES[raw_id as usize] & eligible == 0 {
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

        if !classes_fit(raw_id, &reg_bits) || !fits_size(code) {
            record_error(&mut best_err, EncodeError::Operands);
            continue;
        }
        if (has_evex_mods && tier != 3) || (has_legacy_mods && tier != 0) {
            record_error(&mut best_err, EncodeError::Modifiers);
            continue;
        }

        let size_sig = if let Some(mem) = mem_operand {
            match mem.shape(code) {
                Ok(shape) => shape,
                Err(Error::MemorySize) => {
                    size_rejected = true;
                    continue;
                }
                Err(_) => {
                    record_error(&mut best_err, EncodeError::Modifiers);
                    continue;
                }
            }
        } else {
            (0, None)
        };

        template.header.code = code;
        match encode_into(bitness, &template, eval_ip, &mut cand_buf) {
            Ok(len) => {
                if accept.as_mut().is_some_and(|f| !f(code, &cand_buf[..len])) {
                    target_rejected = true;
                    continue;
                }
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
        template.header.code = best_code;
        for (value, literal) in template.values.iter_mut().zip(best_code.literals()) {
            *value = literal.value(*value, bitness);
        }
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
    if target_rejected {
        return Err(AssembleError::UnsupportedTarget);
    }
    if size_rejected {
        for raw_id in start..end {
            let flags = SELECT_FLAGS[raw_id as usize];
            if flags & 1 != 0 || MODES[raw_id as usize] & eligible == 0 {
                continue;
            }
            let code = Code(raw_id);
            let forms = code.forms();
            if (forms[0] != input_layout && forms[1] != input_layout)
                || !fits_size(code)
                || !classes_fit(raw_id, &reg_bits)
                || !mem_operand.is_some_and(|m| m.shape(code) == Err(Error::MemorySize))
            {
                continue;
            }
            template.header.code = code;
            if let Ok(len) = encode_into(bitness, &template, eval_ip, &mut cand_buf)
                && accept.as_mut().is_none_or(|f| f(code, &cand_buf[..len]))
            {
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
    target: impl AssemblyTarget,
    mnemonic: impl Into<Assembly>,
    operands: &[Operand],
    ip: u64,
    output: &mut Vec<u8>,
) -> Result<usize, AssembleError> {
    assemble_with(target, mnemonic, operands, Modifiers::default(), ip, output)
}

/// Selects and appends the shortest canonical encoding of `(mnemonic, operands, modifiers)` at `ip`.
pub fn assemble_with(
    target: impl AssemblyTarget,
    mnemonic: impl Into<Assembly>,
    operands: &[Operand],
    modifiers: Modifiers,
    ip: u64,
    output: &mut Vec<u8>,
) -> Result<usize, AssembleError> {
    let mut buf = [0u8; 15];
    let (_, len) = select_into(
        target,
        mnemonic.into(),
        operands,
        modifiers,
        Some(ip),
        &mut buf,
    )?;
    output.extend_from_slice(&buf[..len]);
    Ok(len)
}
