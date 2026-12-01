use alloc::{vec, vec::Vec};
use core::{fmt, iter::StepBy, mem, ops::Range};

use super::assembler::{self, AssembleError};
use super::encoder::{
    self, EncodeError,
    relative::{self, BranchStep},
};
use super::generated::legacy;
use super::instruction::MEMORY_SLOT;
use super::{Bitness, Code, Condition, FlowControl, Instruction, Mnemonic, Modifiers, Operand};

const NOPS_16: [&[u8]; 6] = [
    &[0x90],
    &[0x66, 0x90],
    &[0x0f, 0x1f, 0x00],
    &[0x0f, 0x1f, 0x40, 0x00],
    &[0x0f, 0x1f, 0x80, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x80, 0x00, 0x00],
];

const NOPS_32: [&[u8]; 9] = [
    &[0x90],
    &[0x66, 0x90],
    &[0x0f, 0x1f, 0x00],
    &[0x0f, 0x1f, 0x40, 0x00],
    &[0x0f, 0x1f, 0x44, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
    &[0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00],
    &[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
];

fn write_nops(bitness: Bitness, mut count: usize, out: &mut Vec<u8>) {
    let table = if bitness == Bitness::Bits16 {
        &NOPS_16[..]
    } else {
        &NOPS_32[..]
    };
    out.reserve(count);
    while count > 0 {
        let chunk = count.min(table.len());
        out.extend_from_slice(table[chunk - 1]);
        count -= chunk;
    }
}

const fn ip_mask(bitness: Bitness, base_ip: u64) -> u64 {
    match bitness {
        Bitness::Bits16 if base_ip <= 0xffff => 0xffff,
        Bitness::Bits16 | Bitness::Bits32 => 0xffff_ffff,
        Bitness::Bits64 => u64::MAX,
    }
}

const fn unconditional_terminator(flow: FlowControl) -> bool {
    matches!(
        flow,
        FlowControl::UnconditionalBranch
            | FlowControl::IndirectBranch
            | FlowControl::Return
            | FlowControl::Exception
    )
}

const fn valid_call_return(code: Code, exact: bool, cur_ip: u64, len: u8, mask: u64) -> bool {
    exact
        || code.0 != Code::CALL_NEAR_RELBR16.0
        || (cur_ip.wrapping_add(len as u64) & mask) <= 0xffff
}

/// Strategy for 64-bit direct branches whose targets exceed the signed 32-bit displacement range.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum FarBranch {
    /// Rejects branches beyond `rel32` with [`EncodeError::Displacement`].
    #[default]
    None,
    /// Rewrites unreachable branches to indirect `[RIP + pool]` transfers sharing an 8-byte pointer table at the block tail.
    Pool,
    /// Uses APX `JMPABS` for unreachable jumps and `[RIP + pool]` for unreachable calls.
    JmpAbs,
}

/// A symbolic position marker within a [`Block`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(pub(crate) u32);

/// The destination of a branch or IP-relative memory reference in a [`Block`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    Label(Label),
    Address(u64),
}

impl From<Label> for Target {
    #[inline]
    fn from(label: Label) -> Self {
        Self::Label(label)
    }
}

impl From<u64> for Target {
    #[inline]
    fn from(address: u64) -> Self {
        Self::Address(address)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockErrorKind {
    Encode(EncodeError),
    Assemble(AssembleError),
    UnboundLabel(Label),
    DuplicateLabel(Label),
    AmbiguousTarget(u64),
    InvalidAlignment(u32),
}

impl BlockErrorKind {
    #[inline]
    const fn from_assemble(err: AssembleError) -> Self {
        match err {
            AssembleError::Encode(e) => Self::Encode(e),
            other => Self::Assemble(other),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockError {
    pub index: usize,
    pub target: Option<Target>,
    pub kind: BlockErrorKind,
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "block item {}: ", self.index)?;
        match self.kind {
            BlockErrorKind::Encode(err) => fmt::Display::fmt(&err, f),
            BlockErrorKind::Assemble(err) => fmt::Display::fmt(&err, f),
            BlockErrorKind::UnboundLabel(lbl) => write!(f, "unbound label {}", lbl.0),
            BlockErrorKind::DuplicateLabel(lbl) => write!(f, "duplicate label {}", lbl.0),
            BlockErrorKind::AmbiguousTarget(addr) => {
                write!(f, "ambiguous decoded branch target {addr:#x}")
            }
            BlockErrorKind::InvalidAlignment(align) => {
                write!(f, "alignment {align} is not a power of two")
            }
        }
    }
}

impl core::error::Error for BlockError {}

#[derive(Clone, Copy)]
enum EntryTarget {
    Unique(Label),
    Ambiguous,
}

/// Pre-allocated entry labels and original-IP index for splicing or instrumenting a decoded sequence.
pub struct DecodedMap {
    labels: Vec<Label>,
    entries: Vec<(u64, EntryTarget)>,
}

impl DecodedMap {
    #[inline]
    pub fn labels(&self) -> &[Label] {
        &self.labels
    }

    #[inline]
    pub fn label(&self, index: usize) -> Label {
        self.labels[index]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    #[inline]
    pub fn into_labels(self) -> Vec<Label> {
        self.labels
    }
}

/// Resolved layout metadata produced when encoding a [`Block`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockLayout {
    pub(crate) base_ip: u64,
    pub(crate) ip_mask: u64,
    pub(crate) code_len: usize,
    pub(crate) total_len: usize,
    pub(crate) labels: Vec<Option<usize>>,
}

impl BlockLayout {
    #[inline]
    pub const fn base_ip(&self) -> u64 {
        self.base_ip
    }

    #[inline]
    pub const fn code_len(&self) -> usize {
        self.code_len
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.total_len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    #[inline]
    pub fn label_offset(&self, label: Label) -> Option<usize> {
        self.labels.get(label.0 as usize).copied().flatten()
    }

    #[inline]
    pub fn label_ip(&self, label: Label) -> Option<u64> {
        self.label_offset(label)
            .map(|off| self.base_ip.wrapping_add(off as u64) & self.ip_mask)
    }

    /// Byte offsets within the encoded block of each 8-byte absolute target pointer in the tail pool.
    #[inline]
    pub fn pool_offsets(&self) -> StepBy<Range<usize>> {
        (self.code_len..self.total_len).step_by(8)
    }
}

pub(crate) enum Node {
    Fixed {
        start: u32,
        len: u32,
    },
    Align {
        align: u32,
    },
    RipMem {
        item: u32,
        inst: Instruction,
        target: Target,
        len: u8,
    },
    AbsBranch {
        item: u32,
        inst: Instruction,
        target: Target,
        len: u8,
    },
    Branch {
        item: u32,
        inst: Instruction,
        target: Target,
        exact: bool,
    },
    Error {
        item: u32,
        target: Option<Target>,
        kind: BlockErrorKind,
    },
}

#[derive(Clone, Copy)]
struct BranchSite<'a> {
    item: u32,
    inst: &'a Instruction,
    target: Target,
}

impl BranchSite<'_> {
    #[inline]
    fn err(self, err: EncodeError) -> BlockError {
        BlockError {
            index: self.item as usize,
            target: Some(self.target),
            kind: BlockErrorKind::Encode(err),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FarKind {
    PoolJmp {
        slot: u32,
        bnd: bool,
    },
    PoolCall {
        slot: u32,
        bnd: bool,
    },
    PoolJcc {
        cond: Condition,
        slot: u32,
        bnd: bool,
    },
    AbsJmp,
    AbsJcc {
        cond: Condition,
    },
}

impl FarKind {
    const fn len(self) -> u8 {
        match self {
            Self::PoolJmp { bnd, .. } | Self::PoolCall { bnd, .. } => 6 + bnd as u8,
            Self::PoolJcc { bnd, .. } => 8 + bnd as u8,
            Self::AbsJmp => 11,
            Self::AbsJcc { .. } => 13,
        }
    }

    fn write(
        self,
        item: u32,
        target: Target,
        cur_ip: u64,
        dest: u64,
        pool_ip: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), BlockError> {
        let write_pool = |opcode_modrm: u8,
                          slot: u32,
                          bnd: bool,
                          at_ip: u64,
                          buf: &mut Vec<u8>|
         -> Result<(), BlockError> {
            let inst_len = 6 + u64::from(bnd);
            let slot_va = pool_ip.wrapping_add(u64::from(slot) * 8);
            let delta = slot_va.wrapping_sub(at_ip.wrapping_add(inst_len)) as i64;
            let disp = i32::try_from(delta).map_err(|_| BlockError {
                index: item as usize,
                target: Some(target),
                kind: BlockErrorKind::Encode(EncodeError::Displacement),
            })?;
            if bnd {
                buf.push(0xf2);
            }
            buf.extend_from_slice(&[0xff, opcode_modrm]);
            buf.extend_from_slice(&disp.to_le_bytes());
            Ok(())
        };

        out.reserve(usize::from(self.len()));
        match self {
            Self::PoolJmp { slot, bnd } => write_pool(0x25, slot, bnd, cur_ip, out),
            Self::PoolCall { slot, bnd } => write_pool(0x15, slot, bnd, cur_ip, out),
            Self::PoolJcc { cond, slot, bnd } => {
                let inner_len = 6 + bnd as u8;
                out.extend_from_slice(&[0x70 | cond.invert().code(), inner_len]);
                write_pool(0x25, slot, bnd, cur_ip.wrapping_add(2), out)
            }
            Self::AbsJmp => {
                out.extend_from_slice(&[0xd5, 0x00, 0xa1]);
                out.extend_from_slice(&dest.to_le_bytes());
                Ok(())
            }
            Self::AbsJcc { cond } => {
                out.extend_from_slice(&[0x70 | cond.invert().code(), 11, 0xd5, 0x00, 0xa1]);
                out.extend_from_slice(&dest.to_le_bytes());
                Ok(())
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BranchWork {
    None,
    Direct {
        code: Code,
        len: u8,
    },
    Loop {
        short_len: u8,
        near_code: Code,
        near_len: u8,
    },
    LoopFar {
        short_len: u8,
        far: FarKind,
    },
    Far(FarKind),
}

/// An instruction sequence builder with symbolic labels, branch relaxation, and alignment.
pub struct Block {
    bitness: Bitness,
    pub far_branch: FarBranch,
    pub(crate) bytes: Vec<u8>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) labels: Vec<Option<(u32, u32)>>,
    pub(crate) items: u32,
    last_terminator_end: Option<(u32, u32)>,
}

impl Block {
    pub fn new(bitness: Bitness) -> Self {
        Self {
            bitness,
            far_branch: FarBranch::None,
            bytes: Vec::new(),
            nodes: Vec::new(),
            labels: Vec::new(),
            items: 0,
            last_terminator_end: None,
        }
    }

    /// Resets the block to empty while retaining its allocated buffers and [`Self::far_branch`] setting.
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.nodes.clear();
        self.labels.clear();
        self.items = 0;
        self.last_terminator_end = None;
    }

    /// Pre-allocates entry labels and indexes architectural entry addresses across `instructions` for custom editing or splicing.
    pub fn map_decoded(&mut self, instructions: &[(u64, Instruction)]) -> DecodedMap {
        if instructions.is_empty() {
            return DecodedMap {
                labels: Vec::new(),
                entries: Vec::new(),
            };
        }
        let mask = ip_mask(self.bitness, instructions[0].0);
        let base_lbl = self.labels.len();
        self.labels.resize(base_lbl + instructions.len(), None);
        let labels: Vec<Label> = (base_lbl..base_lbl + instructions.len())
            .map(|id| Label(id as u32))
            .collect();

        if instructions
            .windows(2)
            .all(|w| (w[0].0 & mask) < (w[1].0 & mask))
        {
            let entries = instructions
                .iter()
                .zip(&labels)
                .map(|(&(orig_ip, _), &lbl)| (orig_ip & mask, EntryTarget::Unique(lbl)))
                .collect();
            return DecodedMap { labels, entries };
        }

        let mut raw: Vec<(u64, Label)> = instructions
            .iter()
            .zip(&labels)
            .map(|(&(orig_ip, _), &lbl)| (orig_ip & mask, lbl))
            .collect();
        raw.sort_unstable_by_key(|&(ip, _)| ip);

        let mut entries = Vec::with_capacity(raw.len());
        let mut idx = 0;
        while idx < raw.len() {
            let ip = raw[idx].0;
            let mut end = idx + 1;
            while end < raw.len() && raw[end].0 == ip {
                end += 1;
            }
            let target = if end - idx == 1 {
                EntryTarget::Unique(raw[idx].1)
            } else {
                EntryTarget::Ambiguous
            };
            entries.push((ip, target));
            idx = end;
        }

        DecodedMap { labels, entries }
    }

    /// Appends `instruction`, binding its direct branch target through `map` when it matches a mapped entry address.
    pub fn push_mapped(&mut self, map: &DecodedMap, instruction: Instruction) -> &mut Self {
        if let Some(dest) = instruction.near_branch_target()
            && let Ok(pos) = map.entries.binary_search_by_key(&dest, |&(k, _)| k)
        {
            return match map.entries[pos].1 {
                EntryTarget::Unique(lbl) => self.push_target(instruction, lbl),
                EntryTarget::Ambiguous => {
                    let item = self.next_item();
                    self.last_terminator_end = None;
                    self.nodes.push(Node::Error {
                        item,
                        target: Some(Target::Address(dest)),
                        kind: BlockErrorKind::AmbiguousTarget(dest),
                    });
                    self
                }
            };
        }
        self.push(instruction)
    }

    /// Builds a [`Block`] from decoded `(ip, Instruction)` pairs, binding branches that target an unambiguous entry `ip` within the sequence.
    ///
    /// Returns the constructed block and one entry [`Label`] per input instruction.
    pub fn from_decoded(
        bitness: Bitness,
        instructions: impl IntoIterator<Item = (u64, Instruction)>,
    ) -> (Self, Vec<Label>) {
        let mut block = Self::new(bitness);
        let labels = block.extend_decoded(instructions);
        (block, labels)
    }

    /// Appends decoded `(ip, Instruction)` pairs, binding internal direct branches to their target instruction's [`Label`].
    pub fn extend_decoded(
        &mut self,
        instructions: impl IntoIterator<Item = (u64, Instruction)>,
    ) -> Vec<Label> {
        let list: Vec<(u64, Instruction)> = instructions.into_iter().collect();
        self.extend_decoded_slice(&list)
    }

    /// Appends a slice of decoded `(ip, Instruction)` pairs, binding internal direct branches to their target instruction's [`Label`].
    pub fn extend_decoded_slice(&mut self, list: &[(u64, Instruction)]) -> Vec<Label> {
        if list.is_empty() {
            return Vec::new();
        }
        let mask = ip_mask(self.bitness, list[0].0);
        if list.windows(2).all(|w| (w[0].0 & mask) < (w[1].0 & mask)) {
            let base_lbl = self.labels.len();
            self.labels.resize(base_lbl + list.len(), None);
            let labels: Vec<Label> = (base_lbl..base_lbl + list.len())
                .map(|id| Label(id as u32))
                .collect();
            for ((_, inst), &lbl) in list.iter().zip(&labels) {
                self.place(lbl);
                if let Some(dest) = inst.near_branch_target()
                    && let Ok(pos) = list.binary_search_by_key(&dest, |&(k, _)| k & mask)
                {
                    self.push_target(*inst, labels[pos]);
                    continue;
                }
                self.push(*inst);
            }
            return labels;
        }

        let map = self.map_decoded(list);
        for ((_, inst), &lbl) in list.iter().zip(map.labels()) {
            self.place(lbl);
            self.push_mapped(&map, *inst);
        }
        map.into_labels()
    }

    /// Appends decoded `(ip, Instruction)` pairs, allocating labels only for instructions targeted by internal branches.
    pub fn push_decoded(&mut self, list: &[(u64, Instruction)]) -> &mut Self {
        if list.is_empty() {
            return self;
        }
        let mask = ip_mask(self.bitness, list[0].0);
        if list.windows(2).all(|w| (w[0].0 & mask) < (w[1].0 & mask)) {
            let mut slot_labels: Vec<Option<Label>> = Vec::new();
            for (_, inst) in list {
                if let Some(dest) = inst.near_branch_target()
                    && let Ok(pos) = list.binary_search_by_key(&dest, |&(k, _)| k & mask)
                {
                    if slot_labels.is_empty() {
                        slot_labels.resize(list.len(), None);
                    }
                    if slot_labels[pos].is_none() {
                        slot_labels[pos] = Some(self.label());
                    }
                }
            }
            for (idx, (_, inst)) in list.iter().enumerate() {
                if let Some(&Some(lbl)) = slot_labels.get(idx) {
                    self.place(lbl);
                }
                if !slot_labels.is_empty()
                    && let Some(dest) = inst.near_branch_target()
                    && let Ok(pos) = list.binary_search_by_key(&dest, |&(k, _)| k & mask)
                {
                    self.push_target(*inst, slot_labels[pos].expect("allocated target label"));
                    continue;
                }
                self.push(*inst);
            }
            return self;
        }

        let _ = self.extend_decoded_slice(list);
        self
    }

    #[inline]
    pub const fn bitness(&self) -> Bitness {
        self.bitness
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Allocates a new unbound [`Label`].
    #[inline]
    pub fn label(&mut self) -> Label {
        let id = self.labels.len() as u32;
        self.labels.push(None);
        Label(id)
    }

    fn current_pos(&self) -> (u32, u32) {
        match self.nodes.last() {
            Some(&Node::Fixed { len, .. }) => ((self.nodes.len() - 1) as u32, len),
            _ => (self.nodes.len() as u32, 0),
        }
    }

    /// Binds `label` to the current position in the block.
    pub fn place(&mut self, label: Label) -> &mut Self {
        let idx = label.0 as usize;
        if idx >= self.labels.len() {
            self.nodes.push(Node::Error {
                item: self.items,
                target: Some(Target::Label(label)),
                kind: BlockErrorKind::UnboundLabel(label),
            });
            return self;
        }
        if self.labels[idx].is_some() {
            self.nodes.push(Node::Error {
                item: self.items,
                target: Some(Target::Label(label)),
                kind: BlockErrorKind::DuplicateLabel(label),
            });
            return self;
        }
        self.labels[idx] = Some(self.current_pos());
        self
    }

    /// Appends `instruction`, relaxing relative branches if needed.
    pub fn push(&mut self, instruction: Instruction) -> &mut Self {
        self.add_instruction(instruction, None, false)
    }

    /// Appends `instruction` with an explicit branch or IP-relative memory `target`, relaxing if needed.
    pub fn push_target(
        &mut self,
        instruction: Instruction,
        target: impl Into<Target>,
    ) -> &mut Self {
        self.add_instruction(instruction, Some(target.into()), false)
    }

    /// Appends `instruction` without changing its `Code` width on displacement overflow.
    pub fn push_exact(&mut self, instruction: Instruction) -> &mut Self {
        self.add_instruction(instruction, None, true)
    }

    /// Appends `instruction` bound to `target` without changing its `Code` width on displacement overflow.
    pub fn push_exact_target(
        &mut self,
        instruction: Instruction,
        target: impl Into<Target>,
    ) -> &mut Self {
        self.add_instruction(instruction, Some(target.into()), true)
    }

    /// Appends an instruction assembled from `(mnemonic, operands)`.
    #[inline]
    pub fn emit(&mut self, mnemonic: Mnemonic, operands: &[Operand]) -> &mut Self {
        self.add_assembled(mnemonic, operands, Modifiers::default(), None)
    }

    /// Appends an instruction assembled from `(mnemonic, operands, modifiers)`.
    #[inline]
    pub fn emit_with(
        &mut self,
        mnemonic: Mnemonic,
        operands: &[Operand],
        modifiers: Modifiers,
    ) -> &mut Self {
        self.add_assembled(mnemonic, operands, modifiers, None)
    }

    /// Appends an instruction assembled from `(mnemonic, operands)` bound to an explicit branch or IP-relative memory `target`.
    #[inline]
    pub fn emit_target(
        &mut self,
        mnemonic: Mnemonic,
        operands: &[Operand],
        target: impl Into<Target>,
    ) -> &mut Self {
        self.add_assembled(
            mnemonic,
            operands,
            Modifiers::default(),
            Some(target.into()),
        )
    }

    /// Appends an instruction assembled from `(mnemonic, operands, modifiers)` bound to an explicit branch or IP-relative memory `target`.
    #[inline]
    pub fn emit_with_target(
        &mut self,
        mnemonic: Mnemonic,
        operands: &[Operand],
        modifiers: Modifiers,
        target: impl Into<Target>,
    ) -> &mut Self {
        self.add_assembled(mnemonic, operands, modifiers, Some(target.into()))
    }

    /// Appends a direct branch or call mnemonic targeting `target`, starting from its shortest form.
    #[inline]
    pub fn branch(&mut self, mnemonic: Mnemonic, target: impl Into<Target>) -> &mut Self {
        self.branch_with(mnemonic, Modifiers::default(), target)
    }

    /// Appends a direct branch or call mnemonic with `modifiers` targeting `target`, starting from its shortest form.
    pub fn branch_with(
        &mut self,
        mnemonic: Mnemonic,
        modifiers: Modifiers,
        target: impl Into<Target>,
    ) -> &mut Self {
        let target = target.into();
        let probe_addr = match target {
            Target::Address(addr) => addr,
            Target::Label(_) => 0,
        };
        self.add_assembled(
            mnemonic,
            &[Operand::Branch(probe_addr)],
            modifiers,
            Some(target),
        )
    }

    /// Appends a symbolic unconditional jump starting from the shortest form.
    pub fn jmp(&mut self, target: impl Into<Target>) -> &mut Self {
        let item = self.next_item();
        self.nodes.push(Node::Branch {
            item,
            inst: Instruction::branch(Code::JMP_RELBRB),
            target: target.into(),
            exact: false,
        });
        self.last_terminator_end = Some(self.current_pos());
        self
    }

    /// Appends a symbolic conditional jump starting from the shortest form.
    pub fn jcc(&mut self, condition: Condition, target: impl Into<Target>) -> &mut Self {
        let item = self.next_item();
        self.last_terminator_end = None;
        self.nodes.push(Node::Branch {
            item,
            inst: Instruction::branch(legacy::JCC_SHORT[condition as usize]),
            target: target.into(),
            exact: false,
        });
        self
    }

    /// Appends a direct near call.
    pub fn call(&mut self, target: impl Into<Target>) -> &mut Self {
        let item = self.next_item();
        self.last_terminator_end = None;
        self.nodes.push(Node::Branch {
            item,
            inst: Instruction::branch(legacy::CALL_NEAR[self.bitness as usize]),
            target: target.into(),
            exact: false,
        });
        self
    }

    /// Appends verbatim bytes into the block.
    pub fn bytes(&mut self, data: &[u8]) -> &mut Self {
        let _ = self.next_item();
        if !data.is_empty() {
            self.last_terminator_end = None;
            let start = self.bytes.len() as u32;
            self.bytes.extend_from_slice(data);
            self.append_fixed(start, data.len() as u32);
        }
        self
    }

    /// Pads the current position to a power-of-two byte boundary with architectural NOPs.
    pub fn align(&mut self, alignment: u32) -> &mut Self {
        let item = self.next_item();
        if !alignment.is_power_of_two() {
            self.nodes.push(Node::Error {
                item,
                target: None,
                kind: BlockErrorKind::InvalidAlignment(alignment),
            });
        } else if alignment > 1 {
            self.nodes.push(Node::Align { align: alignment });
        }
        self
    }

    fn next_item(&mut self) -> u32 {
        let id = self.items;
        self.items += 1;
        id
    }

    fn append_fixed(&mut self, start: u32, len: u32) {
        if let Some(Node::Fixed { len: prev, .. }) = self.nodes.last_mut() {
            *prev += len;
        } else {
            self.nodes.push(Node::Fixed { start, len });
        }
    }

    fn finish_instruction(&mut self, instruction: &Instruction) -> &mut Self {
        self.last_terminator_end =
            unconditional_terminator(instruction.code().flow_control()).then(|| self.current_pos());
        self
    }

    fn add_assembled(
        &mut self,
        mnemonic: Mnemonic,
        operands: &[Operand],
        modifiers: Modifiers,
        explicit_target: Option<Target>,
    ) -> &mut Self {
        let item = self.next_item();
        let mut buf = [0u8; 15];
        let (instruction, len) = match assembler::select_into(
            self.bitness,
            mnemonic,
            operands,
            modifiers,
            None,
            &mut buf,
        ) {
            Ok(res) => res,
            Err(err) => {
                self.last_terminator_end = None;
                self.nodes.push(Node::Error {
                    item,
                    target: explicit_target,
                    kind: BlockErrorKind::from_assemble(err),
                });
                return self;
            }
        };

        if let Some(dest) = instruction.near_branch_target() {
            let target = explicit_target.unwrap_or(Target::Address(dest));
            if encoder::branch_form(instruction.code()).is_some() {
                self.nodes.push(Node::Branch {
                    item,
                    inst: instruction,
                    target,
                    exact: false,
                });
            } else {
                self.nodes.push(Node::AbsBranch {
                    item,
                    inst: instruction,
                    target,
                    len: len as u8,
                });
            }
            return self.finish_instruction(&instruction);
        }

        if let Some(dest) = instruction.ip_relative_memory_address() {
            let target = explicit_target.unwrap_or(Target::Address(dest));
            self.nodes.push(Node::RipMem {
                item,
                inst: instruction,
                target,
                len: len as u8,
            });
            return self.finish_instruction(&instruction);
        }

        if let Some(target) = explicit_target {
            self.nodes.push(Node::Error {
                item,
                target: Some(target),
                kind: BlockErrorKind::Encode(EncodeError::Operands),
            });
            self.last_terminator_end = None;
            return self;
        }

        let start = self.bytes.len() as u32;
        self.bytes.extend_from_slice(&buf[..len]);
        self.append_fixed(start, len as u32);
        self.finish_instruction(&instruction)
    }

    fn add_instruction(
        &mut self,
        instruction: Instruction,
        explicit_target: Option<Target>,
        exact: bool,
    ) -> &mut Self {
        let item = self.next_item();
        if let Some(dest) = instruction.near_branch_target() {
            let target = explicit_target.unwrap_or(Target::Address(dest));
            if encoder::branch_form(instruction.code()).is_some() {
                self.nodes.push(Node::Branch {
                    item,
                    inst: instruction,
                    target,
                    exact,
                });
            } else {
                let mut probe = instruction;
                probe.values[0] = 0;
                let mut buf = [0u8; 15];
                match encoder::encode_into(self.bitness, &probe, 0, &mut buf) {
                    Ok(len) => self.nodes.push(Node::AbsBranch {
                        item,
                        inst: instruction,
                        target,
                        len: len as u8,
                    }),
                    Err(e) => self.nodes.push(Node::Error {
                        item,
                        target: Some(target),
                        kind: BlockErrorKind::Encode(e),
                    }),
                }
            }
            return self.finish_instruction(&instruction);
        }
        if let Some(dest) = instruction.ip_relative_memory_address() {
            let target = explicit_target.unwrap_or(Target::Address(dest));
            let mut probe = instruction;
            probe.values[MEMORY_SLOT] = 0;
            let mut buf = [0u8; 15];
            match encoder::encode_into(self.bitness, &probe, 0, &mut buf) {
                Ok(len) => self.nodes.push(Node::RipMem {
                    item,
                    inst: instruction,
                    target,
                    len: len as u8,
                }),
                Err(e) => self.nodes.push(Node::Error {
                    item,
                    target: Some(target),
                    kind: BlockErrorKind::Encode(e),
                }),
            }
            return self.finish_instruction(&instruction);
        }
        if let Some(target) = explicit_target {
            self.nodes.push(Node::Error {
                item,
                target: Some(target),
                kind: BlockErrorKind::Encode(EncodeError::Operands),
            });
            self.last_terminator_end = None;
            return self;
        }
        let start = self.bytes.len() as u32;
        match encoder::encode(self.bitness, &instruction, 0, &mut self.bytes) {
            Ok(len) => self.append_fixed(start, len as u32),
            Err(e) => self.nodes.push(Node::Error {
                item,
                target: None,
                kind: BlockErrorKind::Encode(e),
            }),
        }
        self.finish_instruction(&instruction)
    }

    fn check_label(&self, item: u32, target: Target) -> Result<(), BlockError> {
        if let Target::Label(lbl) = target
            && self.labels.get(lbl.0 as usize).copied().flatten().is_none()
        {
            return Err(BlockError {
                index: item as usize,
                target: Some(target),
                kind: BlockErrorKind::UnboundLabel(lbl),
            });
        }
        Ok(())
    }

    fn estimate_target(
        &self,
        cursor: (usize, u64),
        target: Target,
        space: (u64, u64),
        offsets: &[u64],
        next_offsets: &[u64],
    ) -> u64 {
        let (i, after_i) = cursor;
        let (ip, mask) = space;
        match target {
            Target::Address(addr) => addr,
            Target::Label(lbl) => {
                let (t_node, t_inner) = self.labels[lbl.0 as usize].expect("checked label");
                let t_idx = t_node as usize;
                let base = if t_idx <= i {
                    next_offsets[t_idx]
                } else {
                    let mut shift = after_i as i64 - offsets[i + 1] as i64;
                    for k in i + 1..t_idx {
                        if shift == 0 {
                            break;
                        }
                        if let Node::Align { align } = self.nodes[k] {
                            let new_s = (offsets[k] as i64 + shift) as u64;
                            let pad = (ip.wrapping_add(new_s) & mask).wrapping_neg()
                                & (u64::from(align) - 1);
                            shift = (new_s + pad) as i64 - offsets[k + 1] as i64;
                        }
                    }
                    (offsets[t_idx] as i64 + shift) as u64
                };
                ip.wrapping_add(base).wrapping_add(u64::from(t_inner)) & mask
            }
        }
    }

    fn promote_far(
        &self,
        code: Code,
        site: BranchSite<'_>,
        pool: &mut Vec<Target>,
    ) -> Option<FarKind> {
        if self.bitness != Bitness::Bits64
            || self.far_branch == FarBranch::None
            || site.inst.address_size() == Some(Bitness::Bits32)
        {
            return None;
        }
        let bnd = site.inst.repeat_prefix() == 2;
        let mut alloc_slot = || {
            if let Some(pos) = pool.iter().position(|&t| t == site.target) {
                pos as u32
            } else {
                let s = pool.len() as u32;
                pool.push(site.target);
                s
            }
        };
        match (code.flow_control(), self.far_branch) {
            (FlowControl::UnconditionalBranch, FarBranch::Pool) => Some(FarKind::PoolJmp {
                slot: alloc_slot(),
                bnd,
            }),
            (FlowControl::UnconditionalBranch, FarBranch::JmpAbs) if !bnd => Some(FarKind::AbsJmp),
            (FlowControl::ConditionalBranch, FarBranch::Pool) => Some(FarKind::PoolJcc {
                cond: Condition::ALL[usize::from(code.opcode().byte & 15)],
                slot: alloc_slot(),
                bnd,
            }),
            (FlowControl::ConditionalBranch, FarBranch::JmpAbs) if !bnd => Some(FarKind::AbsJcc {
                cond: Condition::ALL[usize::from(code.opcode().byte & 15)],
            }),
            (FlowControl::Call, FarBranch::Pool | FarBranch::JmpAbs) => Some(FarKind::PoolCall {
                slot: alloc_slot(),
                bnd,
            }),
            _ => None,
        }
    }

    fn short_loop_head_len(
        &self,
        site: BranchSite<'_>,
        cur_ip: u64,
        mask: u64,
    ) -> Result<u8, BlockError> {
        let code = site.inst.code();
        let orig_form = encoder::branch_form(code).expect("valid short loop");
        let base_s =
            relative::min_len(orig_form, self.bitness, code, site.inst).map_err(|e| site.err(e))?;
        if relative::plan(
            orig_form,
            self.bitness,
            code,
            site.inst,
            cur_ip,
            cur_ip.wrapping_add(u64::from(base_s) + 2) & mask,
        )
        .is_ok()
        {
            Ok(base_s)
        } else {
            let alt = base_s + 1;
            relative::plan(
                orig_form,
                self.bitness,
                code,
                site.inst,
                cur_ip,
                cur_ip.wrapping_add(u64::from(alt) + 2) & mask,
            )
            .map_err(|e| site.err(e))
            .map(|p| p.len())
        }
    }

    fn plan_loop(
        &self,
        site: BranchSite<'_>,
        cur_ip: u64,
        dest: u64,
        mask: u64,
        mut near_code: Code,
        pool: &mut Vec<Target>,
    ) -> Result<BranchWork, BlockError> {
        let s_len = self.short_loop_head_len(site, cur_ip, mask)?;
        let near_ip = cur_ip.wrapping_add(u64::from(s_len) + 2) & mask;
        let jmp_inst = Instruction::branch(near_code);
        loop {
            let near_form = encoder::branch_form(near_code).expect("valid near jmp");
            match relative::plan(near_form, self.bitness, near_code, &jmp_inst, near_ip, dest) {
                Ok(p) => {
                    return Ok(BranchWork::Loop {
                        short_len: s_len,
                        near_code,
                        near_len: p.len(),
                    });
                }
                Err(EncodeError::Displacement) => {
                    match legacy::branch_step(near_code, self.bitness) {
                        BranchStep::Widen(wider) => near_code = wider,
                        _ => {
                            let near_site = BranchSite {
                                item: site.item,
                                inst: &jmp_inst,
                                target: site.target,
                            };
                            if let Some(far) = self.promote_far(near_code, near_site, pool) {
                                return Ok(BranchWork::LoopFar {
                                    short_len: s_len,
                                    far,
                                });
                            }
                            return Err(site.err(EncodeError::Displacement));
                        }
                    }
                }
                Err(e) => return Err(site.err(e)),
            }
        }
    }

    /// Encodes the block at `ip`, returning the byte buffer and its [`BlockLayout`].
    pub fn encode(&self, ip: u64) -> Result<(Vec<u8>, BlockLayout), BlockError> {
        let mut out = Vec::with_capacity(self.bytes.len() + self.nodes.len() * 6);
        let layout = self.encode_into(ip, &mut out)?;
        Ok((out, layout))
    }

    /// Appends the encoded block at `ip` to `output`. An error leaves `output` unchanged.
    pub fn encode_into(&self, ip: u64, output: &mut Vec<u8>) -> Result<BlockLayout, BlockError> {
        let mask = ip_mask(self.bitness, ip);
        let n = self.nodes.len();
        let mut works = vec![BranchWork::None; n];
        let mut pool: Vec<Target> = Vec::new();
        let mut offsets = Vec::with_capacity(n + 1);
        let mut cur = 0u64;
        offsets.push(0);

        for (i, node) in self.nodes.iter().enumerate() {
            match node {
                Node::Error { item, target, kind } => {
                    return Err(BlockError {
                        index: *item as usize,
                        target: *target,
                        kind: *kind,
                    });
                }
                Node::Fixed { len, .. } => cur += u64::from(*len),
                Node::Align { align } => {
                    cur += (ip.wrapping_add(cur) & mask).wrapping_neg() & (u64::from(*align) - 1);
                }
                Node::RipMem {
                    item, target, len, ..
                }
                | Node::AbsBranch {
                    item, target, len, ..
                } => {
                    self.check_label(*item, *target)?;
                    cur += u64::from(*len);
                }
                Node::Branch {
                    item, inst, target, ..
                } => {
                    self.check_label(*item, *target)?;
                    let code = inst.code();
                    let form = encoder::branch_form(code).expect("branch node has branch form");
                    let len = relative::min_len(form, self.bitness, code, inst).map_err(|e| {
                        BlockError {
                            index: *item as usize,
                            target: Some(*target),
                            kind: BlockErrorKind::Encode(e),
                        }
                    })?;
                    works[i] = BranchWork::Direct { code, len };
                    cur += u64::from(len);
                }
            }
            offsets.push(cur);
        }

        let mut next_offsets = vec![0u64; n + 1];
        loop {
            let mut changed = false;
            let mut cur = 0u64;
            next_offsets[0] = 0;

            for (i, node) in self.nodes.iter().enumerate() {
                let cur_ip = ip.wrapping_add(cur) & mask;
                match node {
                    Node::Fixed { len, .. } => cur += u64::from(*len),
                    Node::Align { align } => {
                        cur += cur_ip.wrapping_neg() & (u64::from(*align) - 1);
                    }
                    Node::RipMem { len, .. } | Node::AbsBranch { len, .. } => {
                        cur += u64::from(*len);
                    }
                    Node::Branch {
                        item,
                        inst,
                        target,
                        exact,
                    } => {
                        let site = BranchSite {
                            item: *item,
                            inst,
                            target: *target,
                        };
                        match works[i] {
                            BranchWork::Direct {
                                mut code,
                                len: prev_len,
                            } => loop {
                                let form = encoder::branch_form(code).expect("valid branch code");
                                let cand_len = relative::min_len(form, self.bitness, code, inst)
                                    .map_err(|e| site.err(e))?;
                                let dest = self.estimate_target(
                                    (i, cur + u64::from(cand_len)),
                                    *target,
                                    (ip, mask),
                                    &offsets,
                                    &next_offsets,
                                );
                                match relative::plan(form, self.bitness, code, inst, cur_ip, dest) {
                                    Ok(p)
                                        if valid_call_return(
                                            code,
                                            *exact,
                                            cur_ip,
                                            p.len(),
                                            mask,
                                        ) =>
                                    {
                                        let len = p.len();
                                        if len != prev_len {
                                            changed = true;
                                        }
                                        works[i] = BranchWork::Direct { code, len };
                                        cur += u64::from(len);
                                        break;
                                    }
                                    Ok(_) | Err(EncodeError::Displacement) if *exact => {
                                        cur += u64::from(prev_len);
                                        break;
                                    }
                                    Ok(_) | Err(EncodeError::Displacement) => {
                                        match legacy::branch_step(code, self.bitness) {
                                            BranchStep::Widen(wider) => {
                                                code = wider;
                                                changed = true;
                                            }
                                            BranchStep::ShortLoop => {
                                                let next_work = self.plan_loop(
                                                    site,
                                                    cur_ip,
                                                    dest,
                                                    mask,
                                                    legacy::JMP_NEAR[self.bitness as usize],
                                                    &mut pool,
                                                )?;
                                                let step_len = match next_work {
                                                    BranchWork::Loop {
                                                        short_len,
                                                        near_len,
                                                        ..
                                                    } => {
                                                        u64::from(short_len)
                                                            + 2
                                                            + u64::from(near_len)
                                                    }
                                                    BranchWork::LoopFar { short_len, far } => {
                                                        u64::from(short_len)
                                                            + 2
                                                            + u64::from(far.len())
                                                    }
                                                    _ => unreachable!(),
                                                };
                                                works[i] = next_work;
                                                changed = true;
                                                cur += step_len;
                                                break;
                                            }
                                            BranchStep::Terminal => {
                                                if let Some(far) =
                                                    self.promote_far(code, site, &mut pool)
                                                {
                                                    works[i] = BranchWork::Far(far);
                                                    changed = true;
                                                    cur += u64::from(far.len());
                                                    break;
                                                }
                                                return Err(site.err(EncodeError::Displacement));
                                            }
                                        }
                                    }
                                    Err(e) => return Err(site.err(e)),
                                }
                            },
                            BranchWork::Loop {
                                short_len,
                                near_code,
                                near_len,
                            } => {
                                let prev_total = u64::from(short_len) + 2 + u64::from(near_len);
                                let dest = self.estimate_target(
                                    (i, cur + prev_total),
                                    *target,
                                    (ip, mask),
                                    &offsets,
                                    &next_offsets,
                                );
                                let next_work =
                                    self.plan_loop(site, cur_ip, dest, mask, near_code, &mut pool)?;
                                if next_work != works[i] {
                                    changed = true;
                                    works[i] = next_work;
                                }
                                cur += match next_work {
                                    BranchWork::Loop {
                                        short_len: s,
                                        near_len: nl,
                                        ..
                                    } => u64::from(s) + 2 + u64::from(nl),
                                    BranchWork::LoopFar {
                                        short_len: s, far, ..
                                    } => u64::from(s) + 2 + u64::from(far.len()),
                                    _ => unreachable!(),
                                };
                            }
                            BranchWork::LoopFar { short_len, far } => {
                                let s_len = self.short_loop_head_len(site, cur_ip, mask)?;
                                if s_len != short_len {
                                    changed = true;
                                    works[i] = BranchWork::LoopFar {
                                        short_len: s_len,
                                        far,
                                    };
                                }
                                cur += u64::from(s_len) + 2 + u64::from(far.len());
                            }
                            BranchWork::Far(far) => {
                                cur += u64::from(far.len());
                            }
                            BranchWork::None => unreachable!(),
                        }
                    }
                    Node::Error { .. } => unreachable!(),
                }
                next_offsets[i + 1] = cur;
                if cur != offsets[i + 1] {
                    changed = true;
                }
            }

            mem::swap(&mut offsets, &mut next_offsets);
            if !changed {
                break;
            }
        }

        let skip_pool = !pool.is_empty()
            && match self.last_terminator_end {
                None => true,
                Some(term_pos) => self.nodes.iter().any(|node| match node {
                    Node::Branch {
                        target: Target::Label(l),
                        ..
                    }
                    | Node::AbsBranch {
                        target: Target::Label(l),
                        ..
                    } => self.labels[l.0 as usize].is_some_and(|pos| pos >= term_pos),
                    _ => false,
                }),
            };
        let pool_bytes = pool.len() * 8;
        let skip_len = if !skip_pool {
            0
        } else if pool_bytes <= 127 {
            2
        } else {
            5
        };

        let body_len = offsets[n] as usize;
        let code_len = body_len + skip_len;
        let total_len = code_len + pool_bytes;
        let pool_ip = ip.wrapping_add(code_len as u64) & mask;
        let saved_len = output.len();
        output.reserve(total_len);

        let resolve = |target: Target| match target {
            Target::Address(addr) => addr,
            Target::Label(lbl) => {
                let (t_node, t_inner) = self.labels[lbl.0 as usize].expect("checked label");
                ip.wrapping_add(offsets[t_node as usize])
                    .wrapping_add(u64::from(t_inner))
                    & mask
            }
        };

        let emit_res: Result<(), BlockError> = (|| {
            for (i, node) in self.nodes.iter().enumerate() {
                let cur_ip = ip.wrapping_add(offsets[i]) & mask;
                match node {
                    Node::Fixed { start, len } => {
                        let s = *start as usize;
                        output.extend_from_slice(&self.bytes[s..s + *len as usize]);
                    }
                    Node::Align { .. } => {
                        let pad = (offsets[i + 1] - offsets[i]) as usize;
                        write_nops(self.bitness, pad, output);
                    }
                    Node::RipMem {
                        item,
                        inst,
                        target,
                        len,
                    } => {
                        let mut patched = *inst;
                        patched.values[MEMORY_SLOT] = resolve(*target);
                        let written = encoder::encode(self.bitness, &patched, cur_ip, output)
                            .map_err(|e| BlockError {
                                index: *item as usize,
                                target: Some(*target),
                                kind: BlockErrorKind::Encode(e),
                            })?;
                        debug_assert_eq!(written, usize::from(*len));
                    }
                    Node::AbsBranch {
                        item,
                        inst,
                        target,
                        len,
                    } => {
                        let mut patched = *inst;
                        patched.values[0] = resolve(*target);
                        let written = encoder::encode(self.bitness, &patched, cur_ip, output)
                            .map_err(|e| BlockError {
                                index: *item as usize,
                                target: Some(*target),
                                kind: BlockErrorKind::Encode(e),
                            })?;
                        debug_assert_eq!(written, usize::from(*len));
                    }
                    Node::Branch {
                        item,
                        inst,
                        target,
                        exact,
                    } => {
                        let site = BranchSite {
                            item: *item,
                            inst,
                            target: *target,
                        };
                        let dest = resolve(*target);
                        match works[i] {
                            BranchWork::Direct { code, len } => {
                                let form = encoder::branch_form(code).expect("valid branch code");
                                let p =
                                    relative::plan(form, self.bitness, code, inst, cur_ip, dest)
                                        .map_err(|e| site.err(e))?;
                                if !valid_call_return(code, *exact, cur_ip, p.len(), mask) {
                                    return Err(site.err(EncodeError::Displacement));
                                }
                                debug_assert_eq!(p.len(), len);
                                p.write(code.opcode().byte, output);
                            }
                            BranchWork::Loop {
                                short_len,
                                near_code,
                                near_len,
                            } => {
                                let near_ip = cur_ip.wrapping_add(u64::from(short_len) + 2) & mask;
                                let orig_form =
                                    encoder::branch_form(inst.code()).expect("valid short loop");
                                let sp = relative::plan(
                                    orig_form,
                                    self.bitness,
                                    inst.code(),
                                    inst,
                                    cur_ip,
                                    near_ip,
                                )
                                .expect("converged loop short plan");
                                debug_assert_eq!(sp.len(), short_len);
                                sp.write(inst.code().opcode().byte, output);
                                output.extend_from_slice(&[0xeb, near_len]);
                                let jmp_inst = Instruction::branch(near_code);
                                let near_form =
                                    encoder::branch_form(near_code).expect("valid near jmp");
                                let np = relative::plan(
                                    near_form,
                                    self.bitness,
                                    near_code,
                                    &jmp_inst,
                                    near_ip,
                                    dest,
                                )
                                .expect("converged loop near plan");
                                debug_assert_eq!(np.len(), near_len);
                                np.write(near_code.opcode().byte, output);
                            }
                            BranchWork::LoopFar { short_len, far } => {
                                let near_ip = cur_ip.wrapping_add(u64::from(short_len) + 2) & mask;
                                let orig_form =
                                    encoder::branch_form(inst.code()).expect("valid short loop");
                                let sp = relative::plan(
                                    orig_form,
                                    self.bitness,
                                    inst.code(),
                                    inst,
                                    cur_ip,
                                    near_ip,
                                )
                                .expect("converged loop short plan");
                                debug_assert_eq!(sp.len(), short_len);
                                sp.write(inst.code().opcode().byte, output);
                                output.extend_from_slice(&[0xeb, far.len()]);
                                far.write(*item, *target, near_ip, dest, pool_ip, output)?;
                            }
                            BranchWork::Far(far) => {
                                far.write(*item, *target, cur_ip, dest, pool_ip, output)?;
                            }
                            BranchWork::None => unreachable!(),
                        }
                    }
                    Node::Error { .. } => unreachable!(),
                }
            }

            if skip_len == 2 {
                output.extend_from_slice(&[0xeb, pool_bytes as u8]);
            } else if skip_len == 5 {
                let disp = i32::try_from(pool_bytes).map_err(|_| BlockError {
                    index: self.items as usize,
                    target: None,
                    kind: BlockErrorKind::Encode(EncodeError::Displacement),
                })?;
                output.push(0xe9);
                output.extend_from_slice(&disp.to_le_bytes());
            }

            for &target in &pool {
                output.extend_from_slice(&resolve(target).to_le_bytes());
            }
            Ok(())
        })();

        if let Err(err) = emit_res {
            output.truncate(saved_len);
            return Err(err);
        }

        let resolved_labels = self
            .labels
            .iter()
            .map(|slot| {
                slot.map(|(n_idx, inner)| offsets[n_idx as usize] as usize + inner as usize)
            })
            .collect();

        Ok(BlockLayout {
            base_ip: ip,
            ip_mask: mask,
            code_len,
            total_len,
            labels: resolved_labels,
        })
    }
}

/// Relocates a decoded `(ip, Instruction)` sequence to `new_ip`.
pub fn relocate(
    bitness: Bitness,
    instructions: &[(u64, Instruction)],
    new_ip: u64,
    far_branch: FarBranch,
) -> Result<(Vec<u8>, BlockLayout), BlockError> {
    let mut block = Block::new(bitness);
    block.far_branch = far_branch;
    block.push_decoded(instructions);
    block.encode(new_ip)
}

/// Relocates a decoded `(ip, Instruction)` sequence to `new_ip`, appending into `output`.
pub fn relocate_into(
    bitness: Bitness,
    instructions: &[(u64, Instruction)],
    new_ip: u64,
    far_branch: FarBranch,
    output: &mut Vec<u8>,
) -> Result<BlockLayout, BlockError> {
    let mut block = Block::new(bitness);
    block.far_branch = far_branch;
    block.push_decoded(instructions);
    block.encode_into(new_ip, output)
}
