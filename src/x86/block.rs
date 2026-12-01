use std::fmt;

use super::encoder::{
    self, EncodeError,
    relative::{self, BranchStep},
};
use super::generated::legacy;
use super::instruction::MEMORY_SLOT;
use super::{Bitness, Code, Condition, Instruction};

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
    UnboundLabel(Label),
    DuplicateLabel(Label),
    InvalidAlignment(u32),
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
            BlockErrorKind::UnboundLabel(lbl) => write!(f, "unbound label {}", lbl.0),
            BlockErrorKind::DuplicateLabel(lbl) => write!(f, "duplicate label {}", lbl.0),
            BlockErrorKind::InvalidAlignment(align) => {
                write!(f, "alignment {align} is not a power of two")
            }
        }
    }
}

impl std::error::Error for BlockError {}

/// Resolved layout metadata produced when encoding a [`Block`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockLayout {
    pub(crate) base_ip: u64,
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
            .map(|off| self.base_ip.wrapping_add(off as u64))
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
}

/// An instruction sequence builder with symbolic labels, branch relaxation, and alignment.
pub struct Block {
    bitness: Bitness,
    pub(crate) bytes: Vec<u8>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) labels: Vec<Option<(u32, u32)>>,
    pub(crate) items: u32,
}

impl Block {
    pub fn new(bitness: Bitness) -> Self {
        Self {
            bitness,
            bytes: Vec::new(),
            nodes: Vec::new(),
            labels: Vec::new(),
            items: 0,
        }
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
        let pos = match self.nodes.last() {
            Some(&Node::Fixed { len, .. }) => ((self.nodes.len() - 1) as u32, len),
            _ => (self.nodes.len() as u32, 0),
        };
        self.labels[idx] = Some(pos);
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

    /// Appends a symbolic unconditional jump starting from the shortest form.
    pub fn jmp(&mut self, target: impl Into<Target>) -> &mut Self {
        let item = self.next_item();
        self.nodes.push(Node::Branch {
            item,
            inst: Instruction::branch(Code::JMP_RELBRB),
            target: target.into(),
            exact: false,
        });
        self
    }

    /// Appends a symbolic conditional jump starting from the shortest form.
    pub fn jcc(&mut self, condition: Condition, target: impl Into<Target>) -> &mut Self {
        let item = self.next_item();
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
                let mut scratch = Vec::with_capacity(15);
                match encoder::encode(self.bitness, &probe, 0, &mut scratch) {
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
            return self;
        }
        if let Some(dest) = instruction.ip_relative_memory_address() {
            let target = explicit_target.unwrap_or(Target::Address(dest));
            let mut probe = instruction;
            probe.values[MEMORY_SLOT] = 0;
            let mut scratch = Vec::with_capacity(15);
            match encoder::encode(self.bitness, &probe, 0, &mut scratch) {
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
            return self;
        }
        if let Some(target) = explicit_target {
            self.nodes.push(Node::Error {
                item,
                target: Some(target),
                kind: BlockErrorKind::Encode(EncodeError::Operands),
            });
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
        self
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

    fn plan_loop(
        &self,
        item: u32,
        inst: &Instruction,
        target: Target,
        cur_ip: u64,
        dest: u64,
        mut near_code: Code,
    ) -> Result<(u8, Code, u8), BlockError> {
        let orig_form = encoder::branch_form(inst.code()).expect("valid short loop");
        let base_s =
            relative::min_len(orig_form, self.bitness, inst.code(), inst).map_err(|e| {
                BlockError {
                    index: item as usize,
                    target: Some(target),
                    kind: BlockErrorKind::Encode(e),
                }
            })?;
        let s_len = if relative::plan(
            orig_form,
            self.bitness,
            inst.code(),
            inst,
            cur_ip,
            cur_ip.wrapping_add(u64::from(base_s) + 2),
        )
        .is_ok()
        {
            base_s
        } else {
            let alt = base_s + 1;
            relative::plan(
                orig_form,
                self.bitness,
                inst.code(),
                inst,
                cur_ip,
                cur_ip.wrapping_add(u64::from(alt) + 2),
            )
            .map_err(|e| BlockError {
                index: item as usize,
                target: Some(target),
                kind: BlockErrorKind::Encode(e),
            })?
            .len()
        };
        let near_ip = cur_ip.wrapping_add(u64::from(s_len) + 2);
        let jmp_inst = Instruction::branch(near_code);
        loop {
            let near_form = encoder::branch_form(near_code).expect("valid near jmp");
            match relative::plan(near_form, self.bitness, near_code, &jmp_inst, near_ip, dest) {
                Ok(p) => return Ok((s_len, near_code, p.len())),
                Err(EncodeError::Displacement) => {
                    match legacy::branch_step(near_code, self.bitness) {
                        BranchStep::Widen(wider) => near_code = wider,
                        _ => {
                            return Err(BlockError {
                                index: item as usize,
                                target: Some(target),
                                kind: BlockErrorKind::Encode(EncodeError::Displacement),
                            });
                        }
                    }
                }
                Err(e) => {
                    return Err(BlockError {
                        index: item as usize,
                        target: Some(target),
                        kind: BlockErrorKind::Encode(e),
                    });
                }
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
        let n = self.nodes.len();
        let mut works = vec![BranchWork::None; n];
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
                    cur += ip.wrapping_add(cur).wrapping_neg() & (u64::from(*align) - 1);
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
                let cur_ip = ip.wrapping_add(cur);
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
                        let dest = match *target {
                            Target::Address(addr) => addr,
                            Target::Label(lbl) => {
                                let (t_node, t_inner) =
                                    self.labels[lbl.0 as usize].expect("checked label");
                                let t_idx = t_node as usize;
                                let base = if t_idx <= i {
                                    next_offsets[t_idx]
                                } else {
                                    offsets[t_idx].wrapping_add(cur).wrapping_sub(offsets[i])
                                };
                                ip.wrapping_add(base).wrapping_add(u64::from(t_inner))
                            }
                        };
                        match works[i] {
                            BranchWork::Direct {
                                mut code,
                                len: prev_len,
                            } => loop {
                                let form = encoder::branch_form(code).expect("valid branch code");
                                match relative::plan(form, self.bitness, code, inst, cur_ip, dest) {
                                    Ok(p) => {
                                        let len = p.len();
                                        if len != prev_len {
                                            changed = true;
                                        }
                                        works[i] = BranchWork::Direct { code, len };
                                        cur += u64::from(len);
                                        break;
                                    }
                                    Err(EncodeError::Displacement) if !*exact => {
                                        match legacy::branch_step(code, self.bitness) {
                                            BranchStep::Widen(wider) => {
                                                code = wider;
                                                changed = true;
                                            }
                                            BranchStep::ShortLoop => {
                                                let (s_len, n_code, n_len) = self.plan_loop(
                                                    *item,
                                                    inst,
                                                    *target,
                                                    cur_ip,
                                                    dest,
                                                    legacy::JMP_NEAR[self.bitness as usize],
                                                )?;
                                                works[i] = BranchWork::Loop {
                                                    short_len: s_len,
                                                    near_code: n_code,
                                                    near_len: n_len,
                                                };
                                                changed = true;
                                                cur += u64::from(s_len) + 2 + u64::from(n_len);
                                                break;
                                            }
                                            BranchStep::Terminal => {
                                                return Err(BlockError {
                                                    index: *item as usize,
                                                    target: Some(*target),
                                                    kind: BlockErrorKind::Encode(
                                                        EncodeError::Displacement,
                                                    ),
                                                });
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        return Err(BlockError {
                                            index: *item as usize,
                                            target: Some(*target),
                                            kind: BlockErrorKind::Encode(e),
                                        });
                                    }
                                }
                            },
                            BranchWork::Loop {
                                short_len: prev_s,
                                near_code,
                                near_len: prev_n,
                            } => {
                                let (s_len, n_code, n_len) =
                                    self.plan_loop(*item, inst, *target, cur_ip, dest, near_code)?;
                                if (s_len, n_code, n_len) != (prev_s, near_code, prev_n) {
                                    changed = true;
                                    works[i] = BranchWork::Loop {
                                        short_len: s_len,
                                        near_code: n_code,
                                        near_len: n_len,
                                    };
                                }
                                cur += u64::from(s_len) + 2 + u64::from(n_len);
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

            std::mem::swap(&mut offsets, &mut next_offsets);
            if !changed {
                break;
            }
        }

        let code_len = offsets[n] as usize;
        let saved_len = output.len();
        output.reserve(code_len);

        let resolve = |target: Target| match target {
            Target::Address(addr) => addr,
            Target::Label(lbl) => {
                let (t_node, t_inner) = self.labels[lbl.0 as usize].expect("checked label");
                ip.wrapping_add(offsets[t_node as usize])
                    .wrapping_add(u64::from(t_inner))
            }
        };

        let emit_res: Result<(), BlockError> = (|| {
            for (i, node) in self.nodes.iter().enumerate() {
                let cur_ip = ip.wrapping_add(offsets[i]);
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
                    Node::Branch { inst, target, .. } => {
                        let dest = resolve(*target);
                        match works[i] {
                            BranchWork::Direct { code, len } => {
                                let form = encoder::branch_form(code).expect("valid branch code");
                                let p =
                                    relative::plan(form, self.bitness, code, inst, cur_ip, dest)
                                        .expect("converged branch plan");
                                debug_assert_eq!(p.len(), len);
                                p.write(code.opcode().byte, output);
                            }
                            BranchWork::Loop {
                                short_len,
                                near_code,
                                near_len,
                            } => {
                                let near_ip = cur_ip.wrapping_add(u64::from(short_len) + 2);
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
                            BranchWork::None => unreachable!(),
                        }
                    }
                    Node::Error { .. } => unreachable!(),
                }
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
            code_len,
            total_len: code_len,
            labels: resolved_labels,
        })
    }
}
