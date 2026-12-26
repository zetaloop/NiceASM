use core::fmt;

use super::encoder::{Buffer, EncodeError, Encoded, encode_raw, encoding_requirements};
#[cfg(feature = "alloc")]
use super::encoder::{branch_form, relative};
use super::generated::{
    MNEMONIC_OFFSETS, MODES, OPERAND_SLOTS, SELECT_FLAGS, assembly_size, candidates, signature,
};
use super::metadata::{OperandLayout, Slot};
use super::{
    Bitness, Broadcast, Code, CodeMode, Error, Instruction, Memory, Mnemonic, Modifiers, Operand,
    cpu,
};

const _: () = assert!(OPERAND_SLOTS == 5);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Assembly {
    pub mnemonic: Mnemonic,
    pub size: Option<Bitness>,
    pub modifiers: Modifiers,
}

impl Assembly {
    #[doc(hidden)]
    pub const fn resolve_address(self, operands: &mut [Operand]) {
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
                modifiers: Modifiers::new(),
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
            modifiers: Modifiers::new(),
        }
    }
}

impl Assembly {
    pub const fn with_modifiers(mut self, modifiers: Modifiers) -> Self {
        self.modifiers = modifiers;
        self
    }
    pub const fn with_size(mut self, size: Bitness) -> Self {
        self.size = Some(size);
        self
    }
}
impl Mnemonic {
    pub const fn with_modifiers(self, modifiers: Modifiers) -> Assembly {
        Assembly {
            mnemonic: self,
            size: None,
            modifiers,
        }
    }
    /// Selects the stack operand width independently of the immediate or displacement width.
    pub const fn with_size(self, size: Bitness) -> Assembly {
        Assembly {
            mnemonic: self,
            size: Some(size),
            modifiers: Modifiers::new(),
        }
    }
}

impl Code {
    /// Recovers the assembly request, including the stack width when the mnemonic has several.
    pub const fn assembly(self, bits: Bitness) -> Assembly {
        Assembly {
            mnemonic: self.mnemonic(),
            size: assembly_size(self, bits),
            modifiers: Modifiers::new(),
        }
    }
}

crate::macros::assembly_target!(
    /// A code mode or bitness, optionally paired with a borrowed CPU target.
    AssemblyTarget,
    CodeMode,
    mode
);

impl AssemblyTarget for Bitness {
    type Cpu = cpu::Profile;
    fn mode(&self) -> CodeMode {
        (*self).into()
    }
    fn cpu(&self) -> Option<&Self::Cpu> {
        None
    }
}
impl<C: cpu::Target + ?Sized> AssemblyTarget for (Bitness, &C) {
    type Cpu = C;
    fn mode(&self) -> CodeMode {
        self.0.into()
    }
    fn cpu(&self) -> Option<&C> {
        Some(self.1)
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

const fn record_error(best: &mut Option<EncodeError>, err: EncodeError) {
    if !matches!(*best, Some(prev) if error_rank(err) <= error_rank(prev)) {
        *best = Some(err);
    }
}

#[inline]
pub(crate) fn select_into(
    target: impl AssemblyTarget,
    mnemonic: Assembly,
    operands: &[Operand],
    ip: Option<u64>,
    out: &mut [u8; 15],
) -> Result<(Instruction, usize), AssembleError> {
    let bits = target.mode().bitness();
    let mut accept = target.cpu().map(|read| {
        move |code: Code, raw: &[u8]| {
            encoding_requirements(bits, code, raw).supported_by(read) == Some(true)
        }
    });
    select(
        bits,
        mnemonic,
        operands,
        ip,
        false,
        out,
        accept.as_mut().map(|f| f as &mut Candidate<'_>),
    )
}

pub(crate) type Candidate<'a> = dyn FnMut(Code, &[u8]) -> bool + 'a;

enum InputError {
    Layout(OperandLayout),
    Invalid(AssembleError),
}

impl InputError {
    const fn at(&self, request: Assembly, bits: Bitness) -> AssembleError {
        match self {
            Self::Layout(layout) => layout_error(request, 1 << bits as u8, layout, true),
            Self::Invalid(error) => *error,
        }
    }
}

// Candidate signatures are independent of the block's code width.
#[derive(Clone, Copy)]
pub struct Request {
    instruction: Instruction,
    assembly: Assembly,
    choices: &'static [u8],
    memory: Option<Memory>,
    explicit: bool,
    ip: u64,
}

type Size = (u16, Option<Broadcast>);

struct Choice {
    len: usize,
    flags: u8,
    size: Option<Size>,
}

impl Request {
    #[inline(always)]
    const fn new(
        request: Assembly,
        operands: &[Operand],
        ip: Option<u64>,
        bound: bool,
    ) -> Result<Self, InputError> {
        let m_idx = request.mnemonic.0 as usize;
        if m_idx + 1 >= MNEMONIC_OFFSETS.len()
            || MNEMONIC_OFFSETS[m_idx] == MNEMONIC_OFFSETS[m_idx + 1]
        {
            return Err(InputError::Invalid(AssembleError::InvalidMnemonic));
        }
        if operands.len() > OPERAND_SLOTS {
            return Err(InputError::Invalid(AssembleError::Operand(
                Error::OperandCount,
            )));
        }
        let mut instruction = Instruction::EMPTY;
        let mut key = 1;
        let mut memory = None;
        let mut literals = 0;
        let mut invalid = false;
        let mut i = 0;
        let mut args = operands;
        while let Some((operand, rest)) = args.split_first() {
            args = rest;
            key = signature(key, operand);
            instruction.header.layout.slots[i] = match *operand {
                Operand::Register(r) if i < instruction.registers.len() => {
                    instruction.registers[i] = r;
                    Slot::Register
                }
                Operand::Memory(mut m) if memory.is_none() => {
                    if bound {
                        m.displacement = 0;
                    }
                    memory = Some(m);
                    if let Err(e) = instruction.set_memory(m) {
                        return Err(InputError::Invalid(AssembleError::Operand(e)));
                    }
                    Slot::Memory
                }
                Operand::Immediate(value) if literals < 2 => {
                    instruction.values[literals] = value;
                    literals += 1;
                    if literals == 1 {
                        Slot::Immediate
                    } else {
                        Slot::Immediate2
                    }
                }
                Operand::Branch(t) if literals == 0 => {
                    instruction.values[0] = if bound { 0 } else { t };
                    literals = 1;
                    Slot::Branch
                }
                Operand::FarBranch { segment, offset } if literals == 0 => {
                    instruction.values[0] = offset as u64 | ((segment as u64) << 32);
                    literals = 1;
                    Slot::FarBranch
                }
                _ => {
                    invalid = true;
                    Slot::Register
                }
            };
            i += 1;
        }
        instruction.header.layout.count = i as u8;
        if invalid {
            return Err(InputError::Layout(instruction.header.layout));
        }
        if let Err(e) = instruction.apply_modifiers(request.modifiers, memory.is_some()) {
            return Err(InputError::Invalid(AssembleError::Operand(e)));
        }
        let ip = match ip {
            Some(ip) => ip,
            None => match (
                instruction.near_branch_target(),
                instruction.ip_relative_memory_address(),
            ) {
                (Some(ip), _) | (_, Some(ip)) => ip,
                _ => 0,
            },
        };
        // A segment selector's own width says nothing about the size of its stack slot.
        let explicit = request.size.is_some()
            || matches!(memory, Some(m) if m.size != 0)
            || matches!(operands.first(), Some(Operand::Register(r)) if r.class().0 != super::RegisterClass::SR.0);
        Ok(Self {
            instruction,
            assembly: request,
            memory,
            ip,
            explicit,
            choices: candidates(m_idx, key),
        })
    }
}

struct Selection<'a> {
    input: &'a Request,
    bits: Bitness,
    eligible: u8,
    rest: &'static [u8],
    inst: Instruction,
    tier: u8,
    best: Code,
    score: u8,
    size: Option<Size>,
    error: Option<EncodeError>,
    size_rejected: bool,
    rejected: bool,
}

impl<'a> Selection<'a> {
    #[inline(always)]
    const fn new(input: &'a Request, bits: Bitness) -> Self {
        let mode = 1 << bits as u8;
        Self {
            input,
            bits,
            eligible: if input.explicit { mode } else { mode << 3 },
            rest: input.choices,
            inst: input.instruction,
            tier: u8::MAX,
            best: Code::INVALID,
            score: u8::MAX,
            size: None,
            error: None,
            size_rejected: false,
            rejected: false,
        }
    }

    #[inline(always)]
    const fn candidate(&mut self) -> Option<(Code, u8)> {
        let start = MNEMONIC_OFFSETS[self.input.assembly.mnemonic.0 as usize];
        while let Some((&delta, rest)) = self.rest.split_first() {
            self.rest = rest;
            let id = start + delta as u16;
            let flags = SELECT_FLAGS[id as usize];
            if flags & 1 != 0 {
                continue;
            }
            let tier = flags >> 4;
            if tier > self.tier {
                break;
            }
            if MODES[id as usize] & self.eligible == 0 {
                continue;
            }
            return Some((Code(id), flags));
        }
        None
    }

    #[inline(always)]
    const fn next(&mut self, buf: &mut Buffer) -> Option<Choice> {
        while let Some((code, flags)) = self.candidate() {
            if !fits_size(self.input.assembly, self.bits, code) {
                record_error(&mut self.error, EncodeError::Operands);
                continue;
            }
            let tier = flags >> 4;
            if self.inst.has_evex_modifiers() && tier != 3
                || self.inst.has_legacy_modifiers() && tier != 0
            {
                record_error(&mut self.error, EncodeError::Modifiers);
                continue;
            }
            let mut size = None;
            if let Some(m) = self.input.memory {
                match m.shape(code) {
                    Ok(pair) => {
                        if m.size == 0 || matches!(m.broadcast, Some(Broadcast::Auto)) {
                            size = Some(pair);
                        }
                    }
                    Err(Error::MemorySize) => {
                        self.size_rejected = true;
                        continue;
                    }
                    Err(_) => {
                        record_error(&mut self.error, EncodeError::Modifiers);
                        continue;
                    }
                }
            }
            self.inst.header.code = code;
            match encode_raw(self.bits, &self.inst, self.input.ip, buf) {
                Ok(len) => return Some(Choice { len, flags, size }),
                Err(e) => record_error(&mut self.error, e),
            }
        }
        None
    }

    #[inline(always)]
    const fn accept(
        &mut self,
        Choice { len, flags, size }: Choice,
        buf: &Buffer,
        out: &mut [u8; 15],
    ) -> Result<(), AssembleError> {
        if let Some(curr) = size {
            if let Some(prev) = self.size {
                if prev.0 != curr.0
                    || match (prev.1, curr.1) {
                        (Some(a), Some(b)) => a as u8 != b as u8,
                        (None, None) => false,
                        _ => true,
                    }
                {
                    return Err(AssembleError::AmbiguousSize);
                }
            } else {
                self.size = Some(curr);
            }
        }
        self.tier = flags >> 4;
        let penalty = flags >> (1 + self.bits as u8) & 1;
        // The mode preference outranks the four-bit encoded length.
        let score = penalty << 4 | len as u8;
        if score < self.score {
            self.score = score;
            self.best = self.inst.code();
            out.copy_from_slice(buf.split_at(15).0);
        }
        Ok(())
    }

    #[cold]
    const fn wrong_size(&mut self, buf: &mut Buffer) -> Option<usize> {
        let Some(m) = self.input.memory else {
            return None;
        };
        while let Some((code, _)) = self.candidate() {
            if fits_size(self.input.assembly, self.bits, code)
                && matches!(m.shape(code), Err(Error::MemorySize))
            {
                self.inst.header.code = code;
                if let Ok(n) = encode_raw(self.bits, &self.inst, self.input.ip, buf) {
                    return Some(n);
                }
            }
        }
        None
    }

    #[inline(always)]
    const fn finish(&mut self) -> Result<(Instruction, usize), AssembleError> {
        if self.best.0 != Code::INVALID.0 {
            self.inst.header.code = self.best;
            let literals = self.best.literals();
            let mut i = 0;
            while i < literals.len() {
                self.inst.values[i] = literals[i].value(self.inst.values[i], self.bits);
                i += 1;
            }
            return Ok((self.inst, (self.score & 15) as usize));
        }
        if self.rejected {
            return Err(AssembleError::UnsupportedTarget);
        }
        if let Some(e) = self.error {
            return Err(AssembleError::Encode(e));
        }
        if self.size_rejected {
            return Err(AssembleError::Encode(EncodeError::Operands));
        }
        Err(layout_error(
            self.input.assembly,
            self.eligible,
            &self.inst.header.layout,
            false,
        ))
    }

    #[cfg(feature = "alloc")]
    const fn unfiltered(
        mut self,
        out: &mut [u8; 15],
    ) -> Result<(Instruction, usize), AssembleError> {
        let mut buf: Buffer = [0; 32];
        while let Some(choice) = self.next(&mut buf) {
            pass!(self.accept(choice, &buf, out));
        }
        if self.best.0 == Code::INVALID.0 && self.size_rejected {
            self.rest = self.input.choices;
            if self.wrong_size(&mut buf).is_some() {
                return Err(AssembleError::Operand(Error::MemorySize));
            }
        }
        self.finish()
    }
}

pub(super) const fn fits_size(request: Assembly, bits: Bitness, code: Code) -> bool {
    match request.size {
        None => true,
        Some(size) => {
            matches!(assembly_size(code, bits), Some(actual) if actual as u8 == size as u8)
        }
    }
}

#[cold]
const fn layout_error(
    request: Assembly,
    mask: u8,
    layout: &OperandLayout,
    invalid: bool,
) -> AssembleError {
    let m = request.mnemonic.0 as usize;
    let mut id = MNEMONIC_OFFSETS[m];
    let mut error = AssembleError::Encode(EncodeError::Bitness);
    while id < MNEMONIC_OFFSETS[m + 1] {
        let code = Code(id);
        id += 1;
        if MODES[code.0 as usize] & mask == 0 || !invalid && SELECT_FLAGS[code.0 as usize] & 1 != 0
        {
            continue;
        }
        let forms = code.forms();
        if forms[0].count != layout.count {
            if matches!(error, AssembleError::Encode(_)) {
                error = AssembleError::Operand(Error::OperandCount);
            }
            continue;
        }
        error = AssembleError::Operand(Error::OperandKind);
        if invalid {
            break;
        }
        let mut n = 0;
        while n < forms.len() {
            let mut k = 0;
            while k < layout.count as usize && forms[n].slots[k] as u8 == layout.slots[k] as u8 {
                k += 1;
            }
            if k == layout.count as usize {
                return AssembleError::Encode(EncodeError::Operands);
            }
            n += 1;
        }
    }
    error
}

pub(crate) fn select(
    bitness: Bitness,
    request: Assembly,
    operands: &[Operand],
    ip: Option<u64>,
    bound: bool,
    out: &mut [u8; 15],
    accept: Option<&mut Candidate<'_>>,
) -> Result<(Instruction, usize), AssembleError> {
    let input = Request::new(request, operands, ip, bound).map_err(|e| e.at(request, bitness))?;
    input.select(bitness, out, accept)
}

impl Request {
    pub(super) fn select(
        &self,
        bitness: Bitness,
        out: &mut [u8; 15],
        mut accept: Option<&mut Candidate<'_>>,
    ) -> Result<(Instruction, usize), AssembleError> {
        let mut selection = Selection::new(self, bitness);
        let mut buf = Buffer::default();
        while let Some(choice) = selection.next(&mut buf) {
            if accept
                .as_mut()
                .is_none_or(|f| f(selection.inst.code(), &buf[..choice.len]))
            {
                selection.accept(choice, &buf, out)?;
            } else {
                selection.rejected = true;
            }
        }
        if selection.best == Code::INVALID && !selection.rejected && selection.size_rejected {
            selection.rest = self.choices;
            while let Some(n) = selection.wrong_size(&mut buf) {
                if accept
                    .as_mut()
                    .is_none_or(|f| f(selection.inst.code(), &buf[..n]))
                {
                    return Err(AssembleError::Operand(Error::MemorySize));
                }
            }
        }
        selection.finish()
    }

    #[cfg(feature = "alloc")]
    pub(super) fn bind(&mut self, memory: Memory) -> Result<(), AssembleError> {
        self.instruction.set_memory(memory)?;
        self.memory = Some(memory);
        self.ip = self.instruction.ip_relative_memory_address().unwrap_or(0);
        Ok(())
    }
}

#[cfg(feature = "alloc")]
type Prepared = (
    Result<(Instruction, usize), AssembleError>,
    [u8; 15],
    Option<relative::Reach>,
);
#[cfg(feature = "alloc")]
pub struct Template(pub(super) [Prepared; 3]);

#[cfg(feature = "alloc")]
pub(super) struct BranchTemplate {
    pub code: Code,
    pub reach: relative::Reach,
    pub bytes: [u8; 15],
}

#[cfg(feature = "alloc")]
impl Mnemonic {
    pub(super) const fn branch_templates(self) -> [Option<BranchTemplate>; 3] {
        let plans = self
            .with_modifiers(Modifiers::new())
            .template(&[Operand::Branch(0)]);
        let mut branches = [const { None }; 3];
        let mut i = 0;
        while i < branches.len() {
            if let (Ok((inst, len)), bytes, Some(reach)) = plans.0[i] {
                assert!(inst.raw_flags() == 0 && len == reach.len() as usize);
                branches[i] = Some(BranchTemplate {
                    code: inst.code(),
                    reach,
                    bytes,
                });
            }
            i += 1;
        }
        branches
    }
}

#[cfg(feature = "alloc")]
impl Assembly {
    #[doc(hidden)]
    pub const fn memory_request(self, operands: &[Option<Operand>]) -> Option<(usize, Request)> {
        if operands.len() > OPERAND_SLOTS {
            return None;
        }
        let mut args = [Operand::Immediate(0); OPERAND_SLOTS];
        let mut slot = None;
        let mut i = 0;
        while i < operands.len() {
            let Some(op) = operands[i] else {
                return None;
            };
            if matches!(op, Operand::Memory(_)) {
                slot = Some(i);
            }
            args[i] = op;
            i += 1;
        }
        let Some(slot) = slot else {
            return None;
        };
        match Request::new(self, args.split_at(i).0, None, false) {
            Ok(request) => Some((slot, request)),
            Err(_) => None,
        }
    }

    #[doc(hidden)]
    pub const fn template(self, operands: &[Operand]) -> Template {
        let input = Request::new(self, operands, None, false);
        let modes = [Bitness::Bits16, Bitness::Bits32, Bitness::Bits64];
        let mut plans = [(Err(AssembleError::InvalidMnemonic), [0; 15], None); 3];
        let mut i = 0;
        while i < modes.len() {
            let bits = modes[i];
            plans[i].0 = match &input {
                Ok(request) => Selection::new(request, bits).unfiltered(&mut plans[i].1),
                Err(error) => Err(error.at(self, bits)),
            };
            if let Ok((inst, _)) = plans[i].0
                && let Some(0) = inst.near_branch_target()
                && let Some(form) = branch_form(inst.code())
            {
                let Ok(plan) = relative::first(form, bits, inst.code(), &inst) else {
                    unreachable!()
                };
                plans[i].2 = Some(plan.reach);
            }
            i += 1;
        }
        Template(plans)
    }
}

/// Selects the shortest canonical encoding at `ip`.
#[inline]
pub fn assemble(
    target: impl AssemblyTarget,
    mnemonic: impl Into<Assembly>,
    operands: &[Operand],
    ip: u64,
) -> Result<Encoded, AssembleError> {
    let mut buf = [0u8; 15];
    let (_, len) = select_into(target, mnemonic.into(), operands, Some(ip), &mut buf)?;
    Ok(Encoded::from_bytes(&buf[..len]))
}
