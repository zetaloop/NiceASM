use alloc::{vec, vec::Vec};
use core::{fmt, iter::StepBy, mem, ops::Range};

pub use crate::label::EntryMap;
pub type Label = crate::label::Label<u64>;
pub type Target = crate::label::Target<u64>;

use super::assembler::{self, AssembleError, Assembly, AssemblyTarget};
use super::cpu::Captured;
use super::decoder::{AddressField, AddressKind};
use super::encoder::{
    self, EncodeError,
    relative::{self, BranchStep},
};
use super::generated::legacy::{self, HeadMask};
use super::instruction::MEMORY_SLOT;
use super::{Bitness, Code, Condition, FlowControl, Instruction, Operand, Record, Register};

#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum Binding {
    Operand,
    Target(Target),
    Displacement(i64),
    FromStart(i64),
}

impl Instruction {
    fn absolute_field(&self, bits: Bitness) -> Option<(AddressKind, u8)> {
        if self.base != Register::INVALID || !self.has_memory() {
            return None;
        }
        let size = self.address_form(bits).1;
        if size == Bitness::Bits16 && self.index != Register::INVALID {
            return None;
        }
        if size == Bitness::Bits64
            && !self
                .code()
                .encoding_index()
                .and_then(|id| legacy::ENCODINGS.get(id))
                .is_some_and(|form| form.moffs())
        {
            Some((AddressKind::SignExtended, 4))
        } else {
            Some((AddressKind::Absolute, size.bits() / 8))
        }
    }

    fn widened(&self, code: Code) -> Self {
        let mut inst = *self;
        inst.header.code = code;
        inst.set_memory(inst.memory_fields().with_displacement_size(0))
            .expect("valid memory");
        inst
    }
}

impl Binding {
    /// A numeric RIP/EIP expression in assembly denotes a displacement, not a target.
    pub const fn memory(&mut self, mut memory: super::Memory) -> Operand {
        if matches!(memory.base, Register::RIP | Register::EIP) && matches!(self, Self::Operand) {
            *self = Self::Displacement(memory.displacement);
            memory.displacement = 0;
        }
        Operand::Memory(memory)
    }
}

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

fn write_nops(
    block: &Block,
    item: u32,
    mut count: usize,
    out: &mut Vec<u8>,
) -> Result<(), BlockError> {
    let bitness = block.bitness;
    let table = if bitness == Bitness::Bits16 {
        &NOPS_16[..]
    } else {
        &NOPS_32[..]
    };
    let mut allowed = (1u16 << (table.len() + 1)) - 2;
    if block.features.active() && count != 0 {
        for (i, &bytes) in table.iter().enumerate().take(count) {
            let code = if bytes.ends_with(&[0x90]) {
                Code::NOP_90
            } else if (bitness == Bitness::Bits16) != (bytes[0] == 0x66) {
                Code::NOP_RM16_0F1F
            } else {
                Code::NOP_RM32_0F1F
            };
            if !block.supports(code, bytes) {
                allowed &= !(1 << (i + 1));
            }
        }
    }
    let minimum = allowed.trailing_zeros() as usize;
    out.reserve(count);
    while count > 0 {
        let limit = count.min(table.len());
        let chunk = if allowed & (1 << limit) != 0 && (count == limit || count - limit >= minimum) {
            limit
        } else {
            (1..=limit)
                .rev()
                .find(|&n| allowed & (1 << n) != 0 && (count == n || count - n >= minimum))
                .ok_or_else(|| unsupported(item, None))?
        };
        out.extend_from_slice(table[chunk - 1]);
        count -= chunk;
    }
    Ok(())
}

fn unsupported(item: u32, target: Option<Target>) -> BlockError {
    BlockError::new(
        item,
        target,
        BlockErrorKind::Assemble(AssembleError::UnsupportedTarget),
    )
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
    /// Index of the source block, or zero for a single block.
    pub block: usize,
    pub item: usize,
    pub target: Option<Target>,
    pub kind: BlockErrorKind,
    pub location: Option<crate::SourceLocation>,
}

impl BlockError {
    fn new(item: u32, target: Option<Target>, kind: BlockErrorKind) -> Self {
        Self {
            block: 0,
            item: item as usize,
            target,
            kind,
            location: None,
        }
    }

    fn in_block(self, block: usize) -> Self {
        Self { block, ..self }
    }
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(location) = self.location {
            write!(f, "{location}: ")?;
        }
        write!(f, "block {} item {}: ", self.block, self.item)?;
        match self.kind {
            BlockErrorKind::Encode(err) => fmt::Display::fmt(&err, f),
            BlockErrorKind::Assemble(err) => fmt::Display::fmt(&err, f),
            BlockErrorKind::UnboundLabel(lbl) => write!(f, "unbound label {}", lbl.0),
            BlockErrorKind::DuplicateLabel(lbl) => write!(f, "duplicate label {}", lbl.0),
            BlockErrorKind::AmbiguousTarget(addr) => {
                write!(f, "ambiguous branch target {addr:#x}")
            }
            BlockErrorKind::InvalidAlignment(align) => {
                write!(f, "alignment {align} is not a power of two")
            }
        }
    }
}

impl core::error::Error for BlockError {}

crate::macros::block_inputs!(u64);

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

    /// Byte offsets in label allocation order. Unbound labels have no offset.
    #[inline]
    pub fn label_offsets(&self) -> &[Option<usize>] {
        &self.labels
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

#[derive(Clone)]
pub(crate) enum Node {
    Fixed {
        start: u32,
        len: u32,
    },
    Align {
        align: u32,
        item: u32,
    },
    Memory {
        exact: bool,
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
        heads: HeadMask,
        first: relative::Reach,
    },
    Error {
        item: u32,
        target: Option<Target>,
        kind: BlockErrorKind,
    },
}

#[derive(Clone)]
struct Fixup {
    item: u32,
    start: u32,
    len: u8,
    target: Target,
    field: AddressField,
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
        BlockError::new(self.item, Some(self.target), BlockErrorKind::Encode(err))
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
        site: BranchSite<'_>,
        block: &Block,
        cur_ip: u64,
        dest: u64,
        pool_ip: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), BlockError> {
        let at = out.len();
        let write_pool = |opcode_modrm: u8,
                          slot: u32,
                          bnd: bool,
                          at_ip: u64,
                          buf: &mut Vec<u8>|
         -> Result<(), BlockError> {
            let inst_len = 6 + u64::from(bnd);
            let slot_va = pool_ip.wrapping_add(u64::from(slot) * 8);
            let delta = slot_va.wrapping_sub(at_ip.wrapping_add(inst_len)) as i64;
            let disp = i32::try_from(delta).map_err(|_| {
                BlockError::new(
                    site.item,
                    Some(site.target),
                    BlockErrorKind::Encode(EncodeError::Displacement),
                )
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
        }?;
        let bytes = &out[at..];
        let (head, code) = match self {
            Self::PoolJmp { .. } => (0, Code::JMP_RM64),
            Self::PoolCall { .. } => (0, Code::CALL_NEAR_RM64),
            Self::PoolJcc { .. } => (2, Code::JMP_RM64),
            Self::AbsJmp => (0, Code::JMPABS_ABSBRU64_APX),
            Self::AbsJcc { .. } => (2, Code::JMPABS_ABSBRU64_APX),
        };
        if !block.supports(code, &bytes[head..])
            || head != 0
                && !block.supports(legacy::JCC_SHORT[(bytes[0] & 15) as usize], &bytes[..head])
        {
            return Err(unsupported(site.item, Some(site.target)));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShortTest {
    Loop,
    Inverse(Condition),
}

impl ShortTest {
    fn instruction(self, inst: &Instruction) -> Instruction {
        let mut head = *inst;
        if let Self::Inverse(c) = self {
            head.header.code = legacy::JCC_SHORT[c.invert() as usize];
            let hint = match head.segment() {
                super::Register::CS => super::Register::DS,
                super::Register::DS => super::Register::CS,
                _ => return head,
            };
            head.set_segment(hint).expect("branch hint");
        }
        head
    }

    fn skip_len(self) -> u8 {
        match self {
            Self::Loop => 2,
            Self::Inverse(_) => 0,
        }
    }

    fn distance(self, tail_len: u8) -> u8 {
        match self {
            Self::Loop => 2,
            Self::Inverse(_) => tail_len,
        }
    }

    fn jump(self, code: Code, inst: &Instruction) -> Instruction {
        let mut jump = Instruction::branch(code);
        if matches!(self, Self::Inverse(_)) {
            jump.set_repeat_prefix(inst.repeat_prefix());
        }
        jump
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LongJump {
    Near(BranchRule, u8),
    Far(FarKind),
}

impl LongJump {
    fn len(self) -> u8 {
        match self {
            Self::Near(_, len) => len,
            Self::Far(f) => f.len(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BranchWork {
    None,
    Memory(Code, u8),
    Align {
        align: u32,
        next: u32,
        larger: u32,
    },
    Direct {
        rule: BranchRule,
        len: u8,
    },
    Sequence {
        test: ShortTest,
        head: BranchRule,
        short_len: u8,
        tail: LongJump,
    },
    Far(FarKind),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BranchRule {
    code: Code,
    heads: HeadMask,
    first: relative::Reach,
}

impl BranchRule {
    fn plan(
        self,
        bits: Bitness,
        inst: &Instruction,
        ip: u64,
        target_at: impl FnMut(u8) -> Option<u64>,
    ) -> Result<relative::Plan, BlockErrorKind> {
        let form = encoder::branch_form(self.code).expect("branch form");
        relative::plan_for(form, bits, self.code, inst, ip, target_at, self.heads)
            .map_err(BlockErrorKind::Encode)?
            .ok_or(BlockErrorKind::Assemble(AssembleError::UnsupportedTarget))
    }
}

impl BranchWork {
    fn len(self) -> u64 {
        match self {
            Self::Direct { len, .. } | Self::Memory(_, len) => len.into(),
            Self::Sequence {
                test,
                short_len,
                tail,
                ..
            } => u64::from(short_len + test.skip_len() + tail.len()),
            Self::Far(far) => far.len().into(),
            Self::None | Self::Align { .. } => unreachable!(),
        }
    }
}

struct Placement<'a> {
    block: &'a Block,
    ip: u64,
    mask: u64,
    offsets: Vec<u64>,
    first_align: u32,
}

impl Placement<'_> {
    fn label_ip(&self, label: Label, addend: i64) -> u64 {
        let (node, inner) = self.block.labels[label.0 as usize].expect("checked label");
        self.ip
            .wrapping_add(self.offsets[node as usize])
            .wrapping_add(u64::from(inner))
            .wrapping_add_signed(addend)
            & self.mask
    }
}

struct Pass {
    works: Vec<BranchWork>,
    pool: Vec<Target>,
    next_offsets: Vec<u64>,
    spellings: Vec<(usize, Code, u8)>,
}

struct Widths<'a> {
    node: usize,
    original: Code,
    previous: BranchWork,
    spellings: &'a mut Vec<(usize, Code, u8)>,
    shorter: &'a mut dyn FnMut() -> bool,
}

impl Widths<'_> {
    fn fixed(&self, code: Code) -> Option<u8> {
        self.spellings
            .iter()
            .find(|&&(i, c, _)| (i, c) == (self.node, code))
            .map(|&(_, _, n)| n)
    }

    fn plan(
        &mut self,
        bits: Bitness,
        rule: BranchRule,
        inst: &Instruction,
        ip: u64,
        target: impl Fn(u8) -> u64,
    ) -> Result<u8, BlockErrorKind> {
        let code = rule.code;
        let fixed = self.fixed(code);
        let target_at = |n| fixed.is_none_or(|f| f == n).then(|| target(n));
        let len = rule.plan(bits, inst, ip, target_at)?.len();
        let previous = match self.previous {
            BranchWork::Direct { rule: r, len, .. } if r.code == code => len,
            BranchWork::Sequence {
                tail: LongJump::Near(near, near_len),
                ..
            } if near.code == code => near_len,
            BranchWork::Sequence {
                short_len, test, ..
            } if code
                == match test {
                    ShortTest::Loop => self.original,
                    ShortTest::Inverse(c) => legacy::JCC_SHORT[c.invert() as usize],
                } =>
            {
                short_len
            }
            _ => return Ok(len),
        };
        // A 66 prefix can change IP wrapping. Two branches may each determine the other's length.
        if fixed.is_none() && len < previous {
            let selected = if (self.shorter)() { len } else { previous };
            self.spellings.push((self.node, code, selected));
            return Ok(selected);
        }
        Ok(len)
    }
}

/// An instruction sequence builder with symbolic labels, branch relaxation, and alignment.
#[derive(Clone)]
pub struct Block {
    bitness: Bitness,
    features: Captured,
    pub far_branch: FarBranch,
    /// Uses 32-bit label and continuation offsets for a 16-bit block even when its base is below 64 KiB.
    pub wide_ip: bool,
    pub(crate) bytes: Vec<u8>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) labels: Vec<Option<(u32, u32)>>,
    fixups: Vec<Fixup>,
    pub(crate) items: u32,
    last_terminator_end: Option<(u32, u32)>,
    sources: crate::text::SourceMap,
}

impl Block {
    pub fn new(bitness: Bitness) -> Self {
        Self::with_features(bitness, Captured::default())
    }

    /// Captures the CPU capabilities once for instruction selection and layout.
    pub fn with_cpu(bitness: Bitness, cpu: &(impl super::cpu::Target + ?Sized)) -> Self {
        Self::for_target((bitness, cpu))
    }

    fn for_target(target: impl AssemblyTarget) -> Self {
        Self::with_features(target.bitness(), Captured::capture(&target))
    }

    fn with_features(bitness: Bitness, features: Captured) -> Self {
        Self {
            bitness,
            features,
            far_branch: FarBranch::None,
            wide_ip: false,
            bytes: Vec::new(),
            nodes: Vec::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
            items: 0,
            last_terminator_end: None,
            sources: Default::default(),
        }
    }

    fn supports(&self, code: Code, bytes: &[u8]) -> bool {
        self.features.supports(self.bitness, code, bytes)
    }

    fn branch_rule(&self, code: Code, inst: &Instruction) -> Result<BranchRule, EncodeError> {
        let (heads, first) = relative::choices(
            encoder::branch_form(code).expect("branch form"),
            self.bitness,
            code,
            inst,
            self.features.active().then_some(|plan: relative::Plan| {
                let mut bytes = encoder::Buffer::default();
                let n = plan.write_into(code.opcode().byte, &mut bytes);
                self.supports(code, &bytes[..n])
            }),
        )?;
        Ok(BranchRule { code, heads, first })
    }

    fn add_branch(&mut self, item: u32, inst: Instruction, target: Target, exact: bool) {
        let node = match self.branch_rule(inst.code(), &inst) {
            Ok(rule) => Node::Branch {
                item,
                inst,
                target,
                exact,
                heads: rule.heads,
                first: rule.first,
            },
            Err(e) => Node::Error {
                item,
                target: Some(target),
                kind: BlockErrorKind::Encode(e),
            },
        };
        self.nodes.push(node);
    }

    #[doc(hidden)]
    pub fn reserve_assembly(&mut self, nodes: usize, bytes: usize) {
        self.nodes.reserve(nodes);
        self.bytes.reserve(bytes);
    }

    /// Resets the block to empty while retaining its allocated buffers and layout settings.
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.nodes.clear();
        self.labels.clear();
        self.fixups.clear();
        self.items = 0;
        self.last_terminator_end = None;
        self.sources.clear();
    }

    /// Appends Intel assembly with local labels. A parse error discards the appended statements.
    pub fn append_text(&mut self, source: &str) -> Result<&mut Self, super::text::ParseError> {
        let (nodes, bytes, labels) = (self.nodes.len(), self.bytes.len(), self.labels.len());
        let (items, end) = (self.items, self.last_terminator_end);
        let tail = self.nodes.last().and_then(|node| match node {
            Node::Fixed { len, .. } => Some(*len),
            _ => None,
        });
        if let Err(error) = super::text::append(self, source) {
            self.nodes.truncate(nodes);
            self.bytes.truncate(bytes);
            self.labels.truncate(labels);
            self.items = items;
            self.last_terminator_end = end;
            if let (Some(old), Some(Node::Fixed { len, .. })) = (tail, self.nodes.last_mut()) {
                *len = old;
            }
            return Err(error);
        }
        Ok(self)
    }

    /// Allocates one label per entry. To run inserted code on branches to an entry, place its label before the inserted code.
    pub fn map_entries(&mut self, entries: &[impl BlockEntry]) -> EntryMap {
        let mut map = EntryMap::with_capacity(entries.len());
        self.labels.reserve(entries.len());
        map.extend(
            entries.iter().map(|e| (e.entry().0, self.label())),
            Target::from,
        );
        map.index();
        map
    }

    /// Redirects a direct branch to the label at its original target address. If several entries match, encoding fails with [`BlockErrorKind::AmbiguousTarget`]. IP-relative data references keep their original addresses.
    pub fn push_mapped(&mut self, map: &EntryMap, entry: impl BlockEntry) -> &mut Self {
        let (_, input) = entry.entry();
        if let Some(dest) = input.instruction().near_branch_target() {
            let mut targets = map.targets(dest);
            if let Some(target) = targets.next() {
                if targets.next().is_none() {
                    return self.push_target(input, target);
                }
                let item = self.next_item();
                self.last_terminator_end = None;
                self.nodes.push(Node::Error {
                    item,
                    target: Some(Target::Address(dest)),
                    kind: BlockErrorKind::AmbiguousTarget(dest),
                });
                return self;
            }
        }
        self.push(input)
    }

    /// Builds a [`Block`] from `(ip, Instruction)` pairs or [`Record`] values, binding direct branches to unambiguous entry addresses.
    ///
    /// Returns the constructed block and one entry [`Label`] per input instruction.
    pub fn from_entries(
        target: impl AssemblyTarget,
        entries: &[impl BlockEntry],
    ) -> (Self, Vec<Label>) {
        let mut block = Self::for_target(target);
        let labels = block.extend_from_slice(entries);
        (block, labels)
    }

    /// Collects the entries before calling [`Self::extend_from_slice`], so forward branches can refer to later entries in the same iterator.
    pub fn extend_entries<E: BlockEntry>(
        &mut self,
        entries: impl IntoIterator<Item = E>,
    ) -> Vec<Label> {
        let list: Vec<_> = entries.into_iter().collect();
        self.extend_from_slice(&list)
    }

    /// Only direct branches between entries in this call are updated. For branches between separate groups, create one map with [`Self::map_entries`] and pass it to [`Self::push_mapped`] for each group.
    pub fn extend_from_slice(&mut self, entries: &[impl BlockEntry]) -> Vec<Label> {
        if entries.is_sorted_by(|a, b| a.entry().0 < b.entry().0) {
            let base_lbl = self.labels.len();
            self.labels.resize(base_lbl + entries.len(), None);
            let labels: Vec<Label> = (base_lbl..base_lbl + entries.len())
                .map(|id| Label::new(id as u32))
                .collect();
            for (entry, &label) in entries.iter().zip(&labels) {
                let (_, input) = entry.entry();
                self.place(label);
                if let Some(dest) = input.instruction().near_branch_target()
                    && let Ok(pos) = entries.binary_search_by_key(&dest, |e| e.entry().0)
                {
                    self.push_target(input, labels[pos]);
                    continue;
                }
                self.push(input);
            }
            return labels;
        }

        let map = self.map_entries(entries);
        for (entry, &label) in entries.iter().zip(map.labels()) {
            self.place(label);
            self.push_mapped(&map, entry);
        }
        map.into_labels()
    }

    /// Imports branches within this slice without returning a label for every instruction.
    pub fn push_entries(&mut self, entries: &[impl BlockEntry]) -> &mut Self {
        let Some(bindings) = crate::label::bindings(
            entries,
            |e| e.entry().0,
            |e| e.entry().1.instruction().near_branch_target(),
            self,
            Self::label,
        ) else {
            self.extend_from_slice(entries);
            return self;
        };
        for (entry, (label, target)) in entries.iter().zip(bindings) {
            if let Some(label) = label {
                self.place(label);
            }
            let input = entry.entry().1;
            if let Some(target) = target {
                self.push_target(input, target);
            } else {
                self.push(input);
            }
        }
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
        Label::new(id)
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
            let item = self.next_item();
            self.nodes.push(Node::Error {
                item,
                target: Some(label.into()),
                kind: BlockErrorKind::UnboundLabel(label),
            });
            return self;
        }
        if self.labels[idx].is_some() {
            let item = self.next_item();
            self.nodes.push(Node::Error {
                item,
                target: Some(label.into()),
                kind: BlockErrorKind::DuplicateLabel(label),
            });
            return self;
        }
        self.labels[idx] = Some(self.current_pos());
        self
    }

    /// Appends an [`Instruction`] with branch relaxation, or a [`Record`] in its original layout and code width.
    /// A record whose target does not fit its original field produces [`EncodeError::Displacement`] at emission.
    pub fn push(&mut self, input: impl BlockInput) -> &mut Self {
        self.add_input(input, None)
    }

    /// Binds a direct branch, IP-relative address or absolute memory offset to `target`.
    /// A move between memory and the accumulator can widen to a 64-bit offset. A record keeps its original field width.
    pub fn push_target(&mut self, input: impl BlockInput, target: impl Into<Target>) -> &mut Self {
        self.add_input(input, Some(target.into()))
    }

    /// Requires the selected `Code`. An out-of-range branch fails during encoding even if a wider form could reach the target.
    pub fn push_exact(&mut self, instruction: Instruction) -> &mut Self {
        self.add_instruction(instruction, None, true)
    }

    /// Like [`Self::push_target`], but the displacement must fit the selected `Code`.
    pub fn push_exact_target(
        &mut self,
        instruction: Instruction,
        target: impl Into<Target>,
    ) -> &mut Self {
        self.add_instruction(instruction, Some(target.into()), true)
    }

    /// Selects an encoding for the supplied operands. [`Self::encode`] reports any selection or layout error.
    #[inline]
    pub fn emit(&mut self, mnemonic: impl Into<Assembly>, operands: &[Operand]) -> &mut Self {
        self.add_assembled(mnemonic.into(), operands, Binding::Operand)
    }

    /// Include the branch or memory operand in `operands`. Layout replaces its address with `target`.
    /// For an indexed address without a base register, `target` locates the start of the table.
    #[inline]
    pub fn emit_target(
        &mut self,
        mnemonic: impl Into<Assembly>,
        operands: &[Operand],
        target: impl Into<Target>,
    ) -> &mut Self {
        self.add_assembled(mnemonic.into(), operands, Binding::Target(target.into()))
    }

    /// Starts with the shortest form of a direct branch or call. The final displacement may require a longer form.
    #[inline]
    pub fn branch(
        &mut self,
        mnemonic: impl Into<Assembly>,
        target: impl Into<Target>,
    ) -> &mut Self {
        let target = target.into();
        let probe_addr = match target {
            Target::Address(addr) => addr,
            Target::Label(..) | Target::Block(..) => 0,
        };
        self.add_assembled(
            mnemonic.into(),
            &[Operand::Branch(probe_addr)],
            Binding::Target(target),
        )
    }

    /// Appends a symbolic unconditional jump starting from the shortest form.
    pub fn jmp(&mut self, target: impl Into<Target>) -> &mut Self {
        let item = self.next_item();
        self.add_branch(
            item,
            Instruction::branch(Code::JMP_RELBRB),
            target.into(),
            false,
        );
        self.last_terminator_end = Some(self.current_pos());
        self
    }

    /// Appends a symbolic conditional jump starting from the shortest form.
    pub fn jcc(&mut self, condition: Condition, target: impl Into<Target>) -> &mut Self {
        let item = self.next_item();
        self.last_terminator_end = None;
        self.add_branch(
            item,
            Instruction::branch(legacy::JCC_SHORT[condition as usize]),
            target.into(),
            false,
        );
        self
    }

    /// Appends a direct near call.
    pub fn call(&mut self, target: impl Into<Target>) -> &mut Self {
        self.push_target(
            Instruction::branch(legacy::CALL_NEAR[self.bitness as usize]),
            target,
        )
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
            self.nodes.push(Node::Align {
                align: alignment,
                item,
            });
        }
        self
    }

    fn next_item(&mut self) -> u32 {
        let id = self.items;
        self.items += 1;
        id
    }

    pub(crate) fn text_locations(&mut self) -> (usize, &mut crate::text::SourceMap) {
        (self.items as usize, &mut self.sources)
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

    fn add_input(&mut self, input: impl BlockInput, target: Option<Target>) -> &mut Self {
        match input.record() {
            Some(record) => self.add_record(record, target),
            None => self.add_instruction(*input.instruction(), target, false),
        }
    }

    fn add_record(&mut self, record: &Record, target: Option<Target>) -> &mut Self {
        let item = self.next_item();
        let field = record.address_field().or_else(|| {
            target?;
            let (kind, _) = record.instruction().absolute_field(self.bitness)?;
            Some((0, record.displacement_field(kind)))
        });
        let error = if record.bitness() != self.bitness {
            EncodeError::Bitness
        } else if field.is_none() && target.is_some() {
            EncodeError::Operands
        } else {
            let start = self.bytes.len() as u32;
            let len = record.bytes().len() as u8;
            self.bytes.extend_from_slice(record.bytes());
            if let Some((address, field)) = field {
                self.fixups.push(Fixup {
                    item,
                    start,
                    len,
                    field,
                    target: target.unwrap_or(Target::Address(address)),
                });
            }
            self.append_fixed(start, u32::from(len));
            return self.finish_instruction(record.instruction());
        };
        self.nodes.push(Node::Error {
            item,
            target,
            kind: BlockErrorKind::Encode(error),
        });
        self.last_terminator_end = None;
        self
    }

    #[doc(hidden)]
    pub fn displacement_error(&mut self) -> &mut Self {
        let item = self.next_item();
        self.displacement_error_at(item)
    }

    fn displacement_error_at(&mut self, item: u32) -> &mut Self {
        self.last_terminator_end = None;
        self.nodes.push(Node::Error {
            item,
            target: None,
            kind: BlockErrorKind::Encode(EncodeError::Displacement),
        });
        self
    }

    #[doc(hidden)]
    pub fn add_assembled(
        &mut self,
        mnemonic: Assembly,
        operands: &[Operand],
        binding: Binding,
    ) -> &mut Self {
        self.add_filtered(mnemonic, operands, binding, None)
    }

    #[doc(hidden)]
    pub fn prepared(
        &mut self,
        mnemonic: &Assembly,
        operands: &[Operand],
        binding: Binding,
        template: &assembler::Template,
    ) -> &mut Self {
        let deferred = matches!(operands, [Operand::Branch(_)]);
        let (selected, buf) = &template.0[self.bitness as usize];
        // A supported winner stays optimal when other candidates are excluded.
        if !deferred
            && self.features.active()
            && !matches!(*selected, Ok((inst, len)) if self.supports(inst.code(), &buf[..len]))
        {
            return self.add_assembled(*mnemonic, operands, binding);
        }
        self.add_selected(*selected, buf, binding, deferred)
    }

    pub(super) fn add_filtered(
        &mut self,
        mnemonic: Assembly,
        operands: &[Operand],
        binding: Binding,
        filter: Option<fn(Code, Bitness) -> bool>,
    ) -> &mut Self {
        let mut buf = [0u8; 15];
        let deferred = matches!(operands, [Operand::Branch(_)]);
        let check = self.features.active() && !deferred;
        let mut accept = |code, raw: &[u8]| {
            filter.is_none_or(|matches| matches(code, self.bitness))
                && (!check || self.supports(code, raw))
        };
        let selected = assembler::select(
            self.bitness,
            mnemonic,
            operands,
            None,
            matches!(binding, Binding::Target(_)),
            &mut buf,
            (check || filter.is_some()).then_some(&mut accept),
        );
        self.add_selected(selected, &buf, binding, deferred)
    }

    fn add_selected(
        &mut self,
        selected: Result<(Instruction, usize), AssembleError>,
        buf: &[u8; 15],
        binding: Binding,
        deferred: bool,
    ) -> &mut Self {
        let explicit_target = match binding {
            Binding::Target(t) => Some(t),
            _ => None,
        };
        let item = self.next_item();
        let (instruction, len) = match selected {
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
                self.add_branch(item, instruction, target, false);
            } else if deferred && !self.supports(instruction.code(), &buf[..len]) {
                self.nodes.push(Node::Error {
                    item,
                    target: Some(target),
                    kind: BlockErrorKind::Assemble(AssembleError::UnsupportedTarget),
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

        if let Some(dest) = instruction.ip_relative_memory_address().or_else(|| {
            explicit_target?;
            instruction.absolute_field(self.bitness).map(|_| 0)
        }) {
            if let Binding::Displacement(disp) | Binding::FromStart(disp) = binding {
                // At IP zero the end is known once the encoding has been selected.
                let origin = if matches!(binding, Binding::FromStart(_)) {
                    0
                } else {
                    len
                };
                let mut fixed = instruction;
                fixed.values[MEMORY_SLOT] = if fixed.base == Register::EIP {
                    let Ok(delta) = i32::try_from(encoder::address_delta(disp, Bitness::Bits32))
                    else {
                        return self.displacement_error_at(item);
                    };
                    u64::from((origin as u32).wrapping_add_signed(delta))
                } else {
                    (origin as u64).wrapping_add_signed(disp)
                };
                return self.encode_fixed(item, fixed);
            }
            let target = explicit_target.unwrap_or(Target::Address(dest));
            self.nodes.push(Node::Memory {
                exact: instruction.displacement_size() != 0,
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
                self.add_branch(item, instruction, target, exact);
            } else {
                let mut probe = instruction;
                probe.values[0] = 0;
                let mut buf = encoder::Buffer::default();
                match encoder::encode_raw(self.bitness, &probe, 0, &mut buf) {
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
        if let Some(dest) = instruction.ip_relative_memory_address().or_else(|| {
            explicit_target?;
            instruction.absolute_field(self.bitness).map(|_| 0)
        }) {
            let target = explicit_target.unwrap_or(Target::Address(dest));
            let mut probe = instruction;
            probe.values[MEMORY_SLOT] = 0;
            let mut buf = encoder::Buffer::default();
            match encoder::encode_raw(self.bitness, &probe, 0, &mut buf) {
                Ok(len) => self.nodes.push(Node::Memory {
                    exact,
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
        self.encode_fixed(item, instruction)
    }

    fn encode_fixed(&mut self, item: u32, instruction: Instruction) -> &mut Self {
        let start = self.bytes.len() as u32;
        match encoder::encode_into(self.bitness, &instruction, 0, &mut self.bytes) {
            Ok(len) => self.append_fixed(start, len as u32),
            Err(e) => self.nodes.push(Node::Error {
                item,
                target: None,
                kind: BlockErrorKind::Encode(e),
            }),
        }
        self.finish_instruction(&instruction)
    }

    fn check_label(
        &self,
        item: u32,
        target: Target,
        blocks: &[(&Block, u64)],
    ) -> Result<(), BlockError> {
        let (block, label) = match target {
            Target::Address(_) => return Ok(()),
            Target::Label(label, _) => (Some(self), label),
            Target::Block(index, label, _) => (blocks.get(index).map(|&(b, _)| b), label),
        };
        if block
            .and_then(|b| b.labels.get(label.0 as usize))
            .copied()
            .flatten()
            .is_some()
        {
            Ok(())
        } else {
            Err(BlockError::new(
                item,
                Some(target),
                BlockErrorKind::UnboundLabel(label),
            ))
        }
    }

    fn targets(&self) -> impl Iterator<Item = Target> + '_ {
        self.nodes
            .iter()
            .filter_map(|node| match node {
                Node::Memory { target, .. }
                | Node::AbsBranch { target, .. }
                | Node::Branch { target, .. } => Some(*target),
                _ => None,
            })
            .chain(self.fixups.iter().map(|f| f.target))
    }
}

impl Placement<'_> {
    fn estimate_target(
        &self,
        cursor: (usize, u64, u32),
        works: &[BranchWork],
        target: Target,
        next_offsets: &[u64],
        blocks: &[Self],
    ) -> u64 {
        let (i, after_i, mut alignment) = cursor;
        let (ip, mask) = (self.ip, self.mask);
        let offsets = &self.offsets;
        match target {
            Target::Address(addr) => addr,
            Target::Block(other, label, addend) => blocks[other].label_ip(label, addend),
            Target::Label(lbl, addend) => {
                let (t_node, t_inner) = self.block.labels[lbl.0 as usize].expect("checked label");
                let t_idx = t_node as usize;
                let base = if t_idx <= i {
                    next_offsets[t_idx]
                } else {
                    let mut shift = after_i as i64 - offsets[i + 1] as i64;
                    while shift != 0 && alignment < t_node {
                        let k = alignment as usize;
                        let BranchWork::Align { align, larger, .. } = works[k] else {
                            unreachable!()
                        };
                        let new_s = (offsets[k] as i64 + shift) as u64;
                        let pad =
                            (ip.wrapping_add(new_s) & mask).wrapping_neg() & (u64::from(align) - 1);
                        shift = (new_s + pad) as i64 - offsets[k + 1] as i64;
                        // Both IPs now agree modulo this alignment and every smaller power of two.
                        alignment = larger;
                    }
                    (offsets[t_idx] as i64 + shift) as u64
                };
                ip.wrapping_add(base)
                    .wrapping_add(u64::from(t_inner))
                    .wrapping_add_signed(addend)
                    & mask
            }
        }
    }
}

impl Block {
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

    fn plan_sequence(
        &self,
        site: BranchSite<'_>,
        place: (u64, u64),
        target_at: impl Fn(u64) -> u64,
        test: ShortTest,
        pool: &mut Vec<Target>,
        widths: &mut Widths<'_>,
    ) -> Result<BranchWork, BlockError> {
        let (cur_ip, mask) = place;
        let error = |kind| BlockError::new(site.item, Some(site.target), kind);
        let near_rule = |code| {
            self.branch_rule(code, &test.jump(code, site.inst))
                .map_err(|e| site.err(e))
        };
        let head_inst = test.instruction(site.inst);
        let (head, tail) = match widths.previous {
            BranchWork::Sequence { head, tail, .. } => (head, tail),
            _ => {
                let near = near_rule(legacy::JMP_NEAR[self.bitness as usize])?;
                (
                    self.branch_rule(head_inst.code(), &head_inst)
                        .map_err(|e| site.err(e))?,
                    LongJump::Near(near, near.first.len()),
                )
            }
        };
        let short_len = widths
            .plan(self.bitness, head, &head_inst, cur_ip, |n| {
                cur_ip.wrapping_add(u64::from(n + test.distance(tail.len()))) & mask
            })
            .map_err(error)?;
        let seq = |tail| BranchWork::Sequence {
            test,
            head,
            short_len,
            tail,
        };
        let LongJump::Near(mut rule, _) = tail else {
            return Ok(seq(tail));
        };
        let prefix = u64::from(short_len + test.skip_len());
        let near_ip = cur_ip.wrapping_add(prefix) & mask;
        loop {
            let code = rule.code;
            let jump = test.jump(code, site.inst);
            match widths.plan(self.bitness, rule, &jump, near_ip, |n| {
                target_at(prefix + u64::from(n))
            }) {
                Ok(len) => return Ok(seq(LongJump::Near(rule, len))),
                Err(
                    kind @ (BlockErrorKind::Encode(EncodeError::Displacement)
                    | BlockErrorKind::Assemble(AssembleError::UnsupportedTarget)),
                ) => {
                    if let BranchStep::Widen(wider) = legacy::branch_step(code, self.bitness) {
                        rule = near_rule(wider)?;
                        continue;
                    }
                    if let Some(far) = self.promote_far(
                        code,
                        BranchSite {
                            inst: &jump,
                            ..site
                        },
                        pool,
                    ) {
                        return Ok(seq(LongJump::Far(far)));
                    }
                    if !matches!(kind, BlockErrorKind::Encode(EncodeError::Displacement)) {
                        return Err(error(kind));
                    }
                    return Ok(seq(LongJump::Near(
                        rule,
                        widths.fixed(code).unwrap_or(rule.first.len()),
                    )));
                }
                Err(kind) => return Err(error(kind)),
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
        let blocks = [(self, ip)];
        with_spellings(&blocks, |shorter| {
            let (position, work) = self.prepare(ip, &blocks)?;
            // The initial offsets already describe the shortest permitted branch heads.
            if let Ok(layout) = position.write(core::slice::from_ref(&position), &work, output) {
                return Ok(layout);
            }
            let mut positions = [position];
            let mut passes = [work];
            settle(&mut positions, &mut passes, shorter)?;
            positions[0].write(&positions, &passes[0], output)
        })
    }

    fn prepare(
        &self,
        ip: u64,
        blocks: &[(&Block, u64)],
    ) -> Result<(Placement<'_>, Pass), BlockError> {
        let mask = match self.bitness {
            Bitness::Bits16 if !self.wide_ip && ip <= 0xffff => 0xffff,
            Bitness::Bits16 | Bitness::Bits32 => 0xffff_ffff,
            Bitness::Bits64 => u64::MAX,
        };
        let n = self.nodes.len();
        let mut last_align = n as u32;
        let mut works = vec![BranchWork::None; n];
        let mut offsets = Vec::with_capacity(n + 1);
        let mut cur = 0u64;
        offsets.push(0);

        for (i, node) in self.nodes.iter().enumerate() {
            match node {
                Node::Error { item, target, kind } => {
                    return Err(BlockError::new(*item, *target, *kind));
                }
                Node::Fixed { len, .. } => cur += u64::from(*len),
                Node::Align { align, .. } => {
                    works[i] = BranchWork::Align {
                        align: *align,
                        next: last_align,
                        larger: n as u32,
                    };
                    last_align = i as u32;
                    cur += (ip.wrapping_add(cur) & mask).wrapping_neg() & (u64::from(*align) - 1);
                }
                Node::Memory {
                    item, target, len, ..
                }
                | Node::AbsBranch {
                    item, target, len, ..
                } => {
                    self.check_label(*item, *target, blocks)?;
                    cur += u64::from(*len);
                }
                Node::Branch {
                    item,
                    inst,
                    target,
                    heads,
                    first,
                    ..
                } => {
                    self.check_label(*item, *target, blocks)?;
                    let code = inst.code();
                    works[i] = BranchWork::Direct {
                        rule: BranchRule {
                            code,
                            heads: *heads,
                            first: *first,
                        },
                        len: first.len(),
                    };
                    cur += u64::from(first.len());
                }
            }
            offsets.push(cur);
        }

        // Reverse the alignment list, using the larger links as a monotone stack.
        let mut first_align = n as u32;
        while let Some(&BranchWork::Align { align, next, .. }) = works.get(last_align as usize) {
            let mut larger = first_align;
            while let Some(&BranchWork::Align {
                align: size,
                larger: link,
                ..
            }) = works.get(larger as usize)
                && size <= align
            {
                larger = link;
            }
            works[last_align as usize] = BranchWork::Align {
                align,
                next: first_align,
                larger,
            };
            first_align = last_align;
            last_align = next;
        }
        for f in &self.fixups {
            self.check_label(f.item, f.target, blocks)?;
        }
        Ok((
            Placement {
                block: self,
                ip,
                mask,
                offsets,
                first_align,
            },
            Pass {
                works,
                pool: Vec::new(),
                next_offsets: Vec::new(),
                spellings: Vec::new(),
            },
        ))
    }
}

impl Placement<'_> {
    fn advance(
        &self,
        index: usize,
        blocks: &[Self],
        pass: &mut Pass,
        shorter: &mut dyn FnMut() -> bool,
    ) -> Result<bool, BlockError> {
        let (ip, mask) = (self.ip, self.mask);
        let block = self.block;
        let Pass {
            works,
            pool,
            next_offsets,
            spellings,
        } = pass;
        let mut changed = false;
        let mut cur = 0u64;
        let mut alignment = self.first_align;
        if next_offsets.is_empty() {
            *next_offsets = vec![0; block.nodes.len() + 1];
        }

        for (i, node) in block.nodes.iter().enumerate() {
            next_offsets[i] = cur;
            let cur_ip = ip.wrapping_add(cur) & mask;
            match node {
                Node::Fixed { len, .. } => cur += u64::from(*len),
                Node::Align { align, .. } => {
                    let BranchWork::Align { next, .. } = works[i] else {
                        unreachable!()
                    };
                    alignment = next;
                    cur += cur_ip.wrapping_neg() & (u64::from(*align) - 1);
                }
                Node::Memory {
                    item,
                    inst,
                    len,
                    target,
                    exact: false,
                } => {
                    if works[i] == BranchWork::None
                        && let Some((AddressKind::SignExtended, width)) =
                            inst.absolute_field(block.bitness)
                        && let Some(code) = inst.code().moffs()
                    {
                        let dest = self.estimate_target(
                            (i, cur + u64::from(*len), alignment),
                            works,
                            *target,
                            next_offsets,
                            blocks,
                        );
                        if !AddressKind::SignExtended.fits(dest, width) {
                            let mut wider = inst.widened(code);
                            wider.values[MEMORY_SLOT] = dest;
                            if let Ok(encoded) = encoder::encode(block.bitness, &wider, cur_ip) {
                                if !block.supports(code, encoded.bytes()) {
                                    return Err(unsupported(*item, Some(*target)));
                                }
                                works[i] = BranchWork::Memory(code, encoded.byte_len() as u8);
                                changed = true;
                            }
                        }
                    }
                    cur += if let BranchWork::Memory(_, width) = works[i] {
                        width
                    } else {
                        *len
                    } as u64;
                }
                Node::Memory { len, .. } | Node::AbsBranch { len, .. } => {
                    cur += u64::from(*len);
                }
                Node::Branch {
                    item,
                    inst,
                    target,
                    exact,
                    ..
                } => {
                    let target = match *target {
                        Target::Block(owner, label, addend) if owner == index => {
                            Target::Label(label, addend)
                        }
                        target => target,
                    };
                    let site = BranchSite {
                        item: *item,
                        inst,
                        target,
                    };
                    let target_at = |len| {
                        self.estimate_target(
                            (i, cur + len, alignment),
                            works,
                            target,
                            next_offsets,
                            blocks,
                        )
                    };
                    let prev = works[i];
                    let mut widths = Widths {
                        node: i,
                        original: inst.code(),
                        previous: prev,
                        spellings,
                        shorter,
                    };
                    let next = match prev {
                        BranchWork::Direct { len, rule }
                            if rule.heads != 0
                                && len == rule.first.len()
                                && rule
                                    .first
                                    .delta(cur_ip, target_at(u64::from(len)))
                                    .is_some() =>
                        {
                            cur += u64::from(len);
                            continue;
                        }
                        BranchWork::Direct { mut rule, .. } => loop {
                            let code = rule.code;
                            match widths.plan(block.bitness, rule, inst, cur_ip, |len| {
                                target_at(u64::from(len))
                            }) {
                                Ok(len) => break BranchWork::Direct { rule, len },
                                Err(
                                    BlockErrorKind::Encode(EncodeError::Displacement)
                                    | BlockErrorKind::Assemble(AssembleError::UnsupportedTarget),
                                ) if *exact => {
                                    break prev;
                                }
                                Err(BlockErrorKind::Assemble(AssembleError::UnsupportedTarget))
                                    if !*exact
                                        && code.opcode().map != 0
                                        && let Some(cond) = inst.condition() =>
                                {
                                    break block.plan_sequence(
                                        site,
                                        (cur_ip, mask),
                                        target_at,
                                        ShortTest::Inverse(cond),
                                        pool,
                                        &mut widths,
                                    )?;
                                }
                                Err(
                                    kind @ (BlockErrorKind::Encode(EncodeError::Displacement)
                                    | BlockErrorKind::Assemble(
                                        AssembleError::UnsupportedTarget,
                                    )),
                                ) if !*exact => match legacy::branch_step(code, block.bitness) {
                                    BranchStep::Widen(wider) => {
                                        rule = block
                                            .branch_rule(wider, inst)
                                            .map_err(|e| site.err(e))?;
                                    }
                                    BranchStep::ShortLoop => {
                                        break block.plan_sequence(
                                            site,
                                            (cur_ip, mask),
                                            target_at,
                                            ShortTest::Loop,
                                            pool,
                                            &mut widths,
                                        )?;
                                    }
                                    BranchStep::Terminal => {
                                        if let Some(far) = block.promote_far(code, site, pool) {
                                            break BranchWork::Far(far);
                                        }
                                        if matches!(kind, BlockErrorKind::Assemble(_)) {
                                            return Err(BlockError::new(*item, Some(target), kind));
                                        }
                                        break BranchWork::Direct {
                                            rule,
                                            len: widths.fixed(code).unwrap_or(rule.first.len()),
                                        };
                                    }
                                },
                                Err(kind) => {
                                    return Err(BlockError::new(*item, Some(target), kind));
                                }
                            }
                        },
                        BranchWork::Sequence { test, .. } => block.plan_sequence(
                            site,
                            (cur_ip, mask),
                            target_at,
                            test,
                            pool,
                            &mut widths,
                        )?,
                        BranchWork::Far(_) => prev,
                        BranchWork::Memory(..) | BranchWork::None | BranchWork::Align { .. } => {
                            unreachable!()
                        }
                    };
                    if next != prev {
                        works[i] = next;
                        changed = true;
                    }
                    cur += next.len();
                }
                Node::Error { .. } => unreachable!(),
            }
        }
        next_offsets[block.nodes.len()] = cur;
        Ok(changed)
    }

    fn write(
        &self,
        blocks: &[Self],
        pass: &Pass,
        output: &mut Vec<u8>,
    ) -> Result<BlockLayout, BlockError> {
        let (ip, mask, offsets) = (self.ip, self.mask, &self.offsets);
        let block = self.block;
        let Pass { works, pool, .. } = pass;
        let skip_pool = !pool.is_empty()
            && block
                .last_terminator_end
                .is_none_or(|end| block.labels.iter().flatten().any(|&pos| pos >= end));
        let pool_bytes = pool.len() * 8;
        let skip_len = if !skip_pool {
            0
        } else if pool_bytes <= 127 {
            2
        } else {
            5
        };

        let body_len = offsets[block.nodes.len()] as usize;
        let code_len = body_len + skip_len;
        let total_len = code_len + pool_bytes;
        let pool_ip = ip.wrapping_add(code_len as u64) & mask;
        let saved_len = output.len();
        output.reserve(total_len);

        let resolve = |target: Target| match target {
            Target::Address(addr) => addr,
            Target::Label(lbl, addend) => self.label_ip(lbl, addend),
            Target::Block(other, lbl, addend) => blocks[other].label_ip(lbl, addend),
        };

        let emit_res: Result<(), BlockError> = (|| {
            let mut fixups = block.fixups.iter().peekable();
            for (i, node) in block.nodes.iter().enumerate() {
                let cur_ip = ip.wrapping_add(offsets[i]) & mask;
                match node {
                    Node::Fixed { start, len } => {
                        let s = *start as usize;
                        let base = output.len();
                        output.extend_from_slice(&block.bytes[s..s + *len as usize]);
                        while let Some(f) = fixups.next_if(|f| f.start - *start < *len) {
                            let inner = f.start - *start;
                            let at = base + inner as usize;
                            let ip = cur_ip.wrapping_add(u64::from(inner)) & mask;
                            f.field
                                .write(
                                    &mut output[at..at + usize::from(f.len)],
                                    ip,
                                    resolve(f.target),
                                )
                                .map_err(|e| {
                                    BlockError::new(
                                        f.item,
                                        Some(f.target),
                                        BlockErrorKind::Encode(e),
                                    )
                                })?;
                        }
                    }
                    Node::Align { item, .. } => {
                        let pad = (offsets[i + 1] - offsets[i]) as usize;
                        write_nops(block, *item, pad, output)?;
                    }
                    Node::Memory {
                        item,
                        inst,
                        target,
                        len,
                        ..
                    } => {
                        let (mut patched, len) = match works[i] {
                            BranchWork::Memory(code, n) => (inst.widened(code), n),
                            _ => (*inst, *len),
                        };
                        let address = resolve(*target);
                        if let Some((kind, width)) = patched.absolute_field(block.bitness)
                            && !kind.fits(address, width)
                        {
                            return Err(BlockError::new(
                                *item,
                                Some(*target),
                                BlockErrorKind::Encode(EncodeError::Displacement),
                            ));
                        }
                        patched.values[MEMORY_SLOT] = address;
                        let written = encoder::encode_into(block.bitness, &patched, cur_ip, output)
                            .map_err(|e| {
                                BlockError::new(*item, Some(*target), BlockErrorKind::Encode(e))
                            })?;
                        debug_assert_eq!(written, usize::from(len));
                    }
                    Node::AbsBranch {
                        item,
                        inst,
                        target,
                        len,
                    } => {
                        let mut patched = *inst;
                        patched.values[0] = resolve(*target);
                        let written = encoder::encode_into(block.bitness, &patched, cur_ip, output)
                            .map_err(|e| {
                                BlockError::new(*item, Some(*target), BlockErrorKind::Encode(e))
                            })?;
                        debug_assert_eq!(written, usize::from(*len));
                    }
                    Node::Branch {
                        item, inst, target, ..
                    } => {
                        let site = BranchSite {
                            item: *item,
                            inst,
                            target: *target,
                        };
                        let dest = resolve(*target);
                        match works[i] {
                            BranchWork::Direct { rule, len, .. } => {
                                let p = rule
                                    .plan(block.bitness, inst, cur_ip, |n| {
                                        (n == len).then_some(dest)
                                    })
                                    .map_err(|kind| BlockError::new(*item, Some(*target), kind))?;
                                debug_assert_eq!(p.len(), len);
                                p.write(rule.code.opcode().byte, output);
                            }
                            BranchWork::Sequence {
                                test,
                                head: head_rule,
                                short_len,
                                tail,
                            } => {
                                let head = test.instruction(inst);
                                let near_ip = cur_ip
                                    .wrapping_add(u64::from(short_len + test.skip_len()))
                                    & mask;
                                let dst = cur_ip
                                    .wrapping_add(u64::from(short_len + test.distance(tail.len())))
                                    & mask;
                                head_rule
                                    .plan(block.bitness, &head, cur_ip, |n| {
                                        (n == short_len).then_some(dst)
                                    })
                                    .map_err(|kind| BlockError::new(*item, Some(*target), kind))?
                                    .write(head.code().opcode().byte, output);
                                if matches!(test, ShortTest::Loop) {
                                    let skip = [0xeb, tail.len()];
                                    if !block.supports(Code::JMP_RELBRB, &skip) {
                                        return Err(unsupported(*item, Some(*target)));
                                    }
                                    output.extend_from_slice(&skip);
                                }
                                match tail {
                                    LongJump::Near(rule, len) => {
                                        let jump = test.jump(rule.code, inst);
                                        rule.plan(block.bitness, &jump, near_ip, |n| {
                                            (n == len).then_some(dest)
                                        })
                                        .map_err(|kind| {
                                            BlockError::new(*item, Some(*target), kind)
                                        })?
                                        .write(rule.code.opcode().byte, output);
                                    }
                                    LongJump::Far(far) => {
                                        far.write(site, block, near_ip, dest, pool_ip, output)?
                                    }
                                }
                            }
                            BranchWork::Far(far) => {
                                far.write(site, block, cur_ip, dest, pool_ip, output)?;
                            }
                            BranchWork::Memory(..)
                            | BranchWork::None
                            | BranchWork::Align { .. } => unreachable!(),
                        }
                    }
                    Node::Error { .. } => unreachable!(),
                }
            }

            let skip_at = output.len();
            if skip_len == 2 {
                output.extend_from_slice(&[0xeb, pool_bytes as u8]);
            } else if skip_len == 5 {
                let disp = i32::try_from(pool_bytes).map_err(|_| {
                    BlockError::new(
                        block.items,
                        None,
                        BlockErrorKind::Encode(EncodeError::Displacement),
                    )
                })?;
                output.push(0xe9);
                output.extend_from_slice(&disp.to_le_bytes());
            }
            if skip_len != 0 {
                let code = if skip_len == 2 {
                    Code::JMP_RELBRB
                } else {
                    legacy::JMP_NEAR[block.bitness as usize]
                };
                if !block.supports(code, &output[skip_at..]) {
                    return Err(unsupported(block.items, None));
                }
            }

            for &target in pool {
                output.extend_from_slice(&resolve(target).to_le_bytes());
            }
            Ok(())
        })();

        if let Err(err) = emit_res {
            output.truncate(saved_len);
            return Err(err);
        }

        let resolved_labels = block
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

fn with_spellings<T>(
    blocks: &[(&Block, u64)],
    mut run: impl FnMut(&mut dyn FnMut(usize) -> bool) -> Result<T, BlockError>,
) -> Result<T, BlockError> {
    let mut path = Vec::new();
    loop {
        let mut used = 0;
        let result = run(&mut |owner| {
            if used == path.len() {
                path.push((owner, false));
            }
            used += 1;
            path[used - 1].1
        })
        .map_err(|mut error| {
            error.location = blocks[error.block].0.sources.get(error.item);
            error
        });
        let Err(e) = &result else { return result };
        if used == 0
            || !matches!(
                e.kind,
                BlockErrorKind::Encode(EncodeError::Displacement)
                    | BlockErrorKind::Assemble(AssembleError::UnsupportedTarget)
            )
        {
            return result;
        }
        // Only a block supplying a label to the failed layout can change its displacement.
        let mut related = vec![false; blocks.len()];
        let mut pending = vec![e.block];
        related[e.block] = true;
        while let Some(owner) = pending.pop() {
            let block = blocks[owner].0;
            for target in block.targets() {
                if let Target::Block(other, ..) = target
                    && !related[other]
                {
                    related[other] = true;
                    pending.push(other);
                }
            }
        }
        let Some(i) = path[..used]
            .iter()
            .rposition(|&(owner, shorter)| related[owner] && !shorter)
        else {
            return result;
        };
        path.truncate(i + 1);
        path[i].1 = true;
    }
}

fn settle(
    blocks: &mut [Placement<'_>],
    passes: &mut [Pass],
    shorter: &mut dyn FnMut(usize) -> bool,
) -> Result<(), BlockError> {
    loop {
        let mut changed = false;
        for (i, (p, pass)) in blocks.iter().zip(&mut *passes).enumerate() {
            changed |= p
                .advance(i, blocks, pass, &mut || shorter(i))
                .map_err(|e| e.in_block(i))?;
        }
        if !changed {
            return Ok(());
        }
        for (p, pass) in blocks.iter_mut().zip(&mut *passes) {
            mem::swap(&mut p.offsets, &mut pass.next_offsets);
        }
    }
}

/// Encodes separately placed blocks together. Qualified label targets use input indices.
/// Each output buffer and layout belongs to the block at the same index.
pub fn encode_blocks(blocks: &[(&Block, u64)]) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    with_spellings(blocks, |shorter| {
        let mut positions = Vec::with_capacity(blocks.len());
        let mut passes = Vec::with_capacity(blocks.len());
        for (i, &(block, ip)) in blocks.iter().enumerate() {
            let (p, pass) = block.prepare(ip, blocks).map_err(|e| e.in_block(i))?;
            positions.push(p);
            passes.push(pass);
        }
        settle(&mut positions, &mut passes, shorter)?;
        positions
            .iter()
            .zip(&passes)
            .enumerate()
            .map(|(i, (p, pass))| {
                let mut output = Vec::new();
                let layout = p
                    .write(&positions, pass, &mut output)
                    .map_err(|e| e.in_block(i))?;
                Ok((output, layout))
            })
            .collect()
    })
}

/// Updates direct branches across all input blocks when exactly one instruction matches the original target address. Other addresses stay fixed.
/// If execution can continue past the last instruction of a block, place its successor immediately after it or add an explicit jump.
///
/// Each layout's [`BlockLayout::label_offsets`] lists the starts of that block's instructions in input order.
pub fn relocate_blocks<E: BlockEntry>(
    target: impl AssemblyTarget,
    blocks: &[(&[E], u64)],
    far_branch: FarBranch,
) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let bitness = target.bitness();
    let features = Captured::capture(&target);
    let mut map = EntryMap::with_capacity(blocks.iter().map(|(list, _)| list.len()).sum());
    let mut built = Vec::with_capacity(blocks.len());
    for (i, &(list, _)) in blocks.iter().enumerate() {
        let mut block = Block::with_features(bitness, features);
        block.far_branch = far_branch;
        block.labels.reserve(list.len());
        map.extend(list.iter().map(|e| (e.entry().0, block.label())), |label| {
            (i, label).into()
        });
        built.push(block);
    }
    map.index();
    let mut labels = map.labels().iter();
    for (block, &(list, _)) in built.iter_mut().zip(blocks) {
        for (entry, &label) in list.iter().zip(&mut labels) {
            block.place(label).push_mapped(&map, entry);
        }
    }
    let placed: Vec<_> = built
        .iter()
        .zip(blocks)
        .map(|(b, &(_, ip))| (b, ip))
        .collect();
    encode_blocks(&placed)
}

/// Relocates entries to `new_ip`. Original records retain their field positions and lengths.
pub fn relocate(
    target: impl AssemblyTarget,
    instructions: &[impl BlockEntry],
    new_ip: u64,
    far_branch: FarBranch,
) -> Result<(Vec<u8>, BlockLayout), BlockError> {
    let mut block = Block::for_target(target);
    block.far_branch = far_branch;
    block.push_entries(instructions);
    block.encode(new_ip)
}

/// Relocates entries to `new_ip`, appending into `output`.
pub fn relocate_into(
    target: impl AssemblyTarget,
    instructions: &[impl BlockEntry],
    new_ip: u64,
    far_branch: FarBranch,
    output: &mut Vec<u8>,
) -> Result<BlockLayout, BlockError> {
    let mut block = Block::for_target(target);
    block.far_branch = far_branch;
    block.push_entries(instructions);
    block.encode_into(new_ip, output)
}
