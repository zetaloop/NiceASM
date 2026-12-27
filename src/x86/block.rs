use crate::x86::CodeMode;
mod layout;
pub use layout::encode_blocks;

use alloc::vec::Vec;
use core::{fmt, iter::StepBy, ops::Range};

pub use crate::label::EntryMap;
pub type Label = crate::label::Label<u64>;
pub type Target = crate::label::Target<u64>;

use super::assembler::{self, AssembleError, Assembly, AssemblyTarget};
use super::cpu::Captured;
use super::decoder::{AddressField, AddressKind};
use super::encoder::{self, EncodeError, relative};
use super::generated::legacy::{self, HeadMask};
use super::instruction::MEMORY_SLOT;
use super::{Bitness, Code, Condition, Flow, FlowKind, Instruction, Operand, Record, Register};

#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum Binding {
    Operand,
    Target(Target),
    Displacement(i64),
    FromStart(i64),
}

type Statement = (
    &'static Binding,
    Option<(&'static [Operand], &'static assembler::Template)>,
);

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
    let bitness = block.bitness();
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

const fn unconditional_terminator(flow: Flow) -> bool {
    !flow.conditional
        && (flow.is_jump()
            || matches!(
                flow.kind,
                FlowKind::Return
                    | FlowKind::SystemReturn
                    | FlowKind::ExceptionReturn
                    | FlowKind::Exception
            ))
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

#[derive(Clone, Copy)]
struct Fixup {
    start: u32,
    item: u32,
    target: Option<Target>,
    kind: Patch,
}

#[derive(Clone, Copy)]
enum Patch {
    Align(u32),
    Branch {
        rule: BranchRule,
        flags: u32,
        policy: BranchPolicy,
    },
    Address {
        len: u8,
        field: AddressField,
        form: AddressForm,
    },
    Error(BlockErrorKind),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BranchPolicy {
    Exact,
    Relax,
    Select,
}

#[derive(Clone, Copy)]
enum AddressForm {
    Original,
    Fixed,
    // Only the bytes before the eight-byte offset differ between wide MOV encodings.
    Moffs {
        head: [u8; 15 - 8],
        len: u8,
        supported: bool,
    },
}

#[derive(Clone, Copy)]
struct BranchRule {
    code: Code,
    heads: HeadMask,
    first: relative::Reach,
}

/// An instruction sequence builder with symbolic labels, branch relaxation, and alignment.
#[derive(Clone)]
pub struct Block {
    mode: CodeMode,
    features: Captured,
    pub far_branch: FarBranch,
    bytes: Vec<u8>,
    labels: Vec<Option<(u32, u32)>>,
    fixups: Vec<Fixup>,
    items: u32,
    last_terminator_end: Option<(u32, u32)>,
    sources: crate::text::SourceMap,
}

impl Block {
    pub fn new(mode: impl Into<CodeMode>) -> Self {
        Self::with_features(mode.into(), Captured::default())
    }

    /// Captures the CPU capabilities once for instruction selection and layout.
    pub fn with_cpu(mode: impl Into<CodeMode>, cpu: &(impl super::cpu::Target + ?Sized)) -> Self {
        Self::for_target((mode.into(), cpu))
    }

    fn for_target(target: impl AssemblyTarget) -> Self {
        Self::with_features(target.mode(), Captured::capture(&target))
    }

    fn with_features(mode: CodeMode, features: Captured) -> Self {
        Self {
            mode,
            features,
            far_branch: FarBranch::None,
            bytes: Vec::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
            items: 0,
            last_terminator_end: None,
            sources: Default::default(),
        }
    }

    fn supports(&self, code: Code, bytes: &[u8]) -> bool {
        self.features.supports(self.bitness(), code, bytes)
    }

    #[inline]
    fn branch_plans(
        &self,
        code: Code,
        inst: &Instruction,
    ) -> Result<(BranchRule, relative::Template), EncodeError> {
        let (heads, plan) = relative::choices(
            encoder::branch_form(code).expect("branch form"),
            self.bitness(),
            code,
            inst,
            self.features.active().then_some(|plan: relative::Plan| {
                let mut bytes = encoder::Buffer::default();
                let n = plan.write_into(code.opcode().byte, &mut bytes);
                self.supports(code, &bytes[..n])
            }),
        )?;
        Ok((
            BranchRule {
                code,
                heads,
                first: plan.reach,
            },
            plan,
        ))
    }

    fn branch_rule(&self, code: Code, inst: &Instruction) -> Result<BranchRule, EncodeError> {
        self.branch_plans(code, inst).map(|(rule, _)| rule)
    }

    fn fixup(&mut self, item: u32, target: Option<Target>, kind: Patch) {
        self.fixups.push(Fixup {
            start: self.bytes.len() as u32,
            item,
            target,
            kind,
        });
    }

    fn add_branch(&mut self, item: u32, inst: Instruction, target: Target, policy: BranchPolicy) {
        match self.branch_plans(inst.code(), &inst) {
            Ok((rule, plan)) => {
                self.fixup(
                    item,
                    Some(target),
                    Patch::Branch {
                        rule,
                        flags: inst.raw_flags(),
                        policy,
                    },
                );
                plan.write(rule.code, &mut self.bytes);
            }
            Err(e) => self.fixup(item, Some(target), Patch::Error(BlockErrorKind::Encode(e))),
        }
    }

    #[doc(hidden)]
    pub const fn templates<const N: usize>(
        rows: [(Option<Statement>, bool, usize); N],
    ) -> (usize, [usize; 3], [Statement; N]) {
        let mut templates = [(&Binding::Operand, None); N];
        let mut bytes = [0; 3];
        let (mut n, mut fixups) = (0, 0);
        let mut rest = rows.as_slice();
        while let Some((&(row, bound, len), tail)) = rest.split_first() {
            rest = tail;
            let mut sizes = [len; 3];
            fixups += bound as usize;
            if let Some(statement) = row {
                templates[n] = statement;
                n += 1;
                if let Some((args, template)) = statement.1 {
                    fixups += (matches!(statement.0, Binding::Target(_))
                        || matches!(args, [Operand::Branch(_)]))
                        as usize;
                    let mut i = 0;
                    while i < sizes.len() {
                        if let Ok((_, len)) = template.0[i].0 {
                            sizes[i] = len;
                        }
                        i += 1;
                    }
                }
            }
            let mut i = 0;
            while i < sizes.len() {
                bytes[i] += sizes[i];
                i += 1;
            }
        }
        (fixups, bytes, templates)
    }

    #[doc(hidden)]
    pub fn reserve_assembly(&mut self, fixups: usize, bytes: usize) {
        self.fixups.reserve(fixups);
        self.bytes.reserve(bytes);
    }

    /// Resets the block to empty while retaining its allocated buffers and layout settings.
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.labels.clear();
        self.fixups.clear();
        self.items = 0;
        self.last_terminator_end = None;
        self.sources.clear();
    }

    /// Appends Intel assembly with local labels. A parse error discards the appended statements.
    pub fn append_text(&mut self, source: &str) -> Result<&mut Self, super::text::ParseError> {
        let (fixups, bytes, labels) = (self.fixups.len(), self.bytes.len(), self.labels.len());
        let (items, end) = (self.items, self.last_terminator_end);
        if let Err(error) = super::text::append(self, source) {
            self.fixups.truncate(fixups);
            self.bytes.truncate(bytes);
            self.labels.truncate(labels);
            self.items = items;
            self.last_terminator_end = end;
            return Err(error);
        }
        Ok(self)
    }

    pub(super) fn assembly_error(&self) -> Option<BlockErrorKind> {
        let f = self.fixups.last()?;
        if f.item + 1 == self.items
            && let Patch::Error(kind) = f.kind
        {
            Some(kind)
        } else {
            None
        }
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
                self.fixup(
                    item,
                    Some(Target::Address(dest)),
                    Patch::Error(BlockErrorKind::AmbiguousTarget(dest)),
                );
                return self;
            }
        }
        self.push(input)
    }

    /// Builds a [`Block`] from `(ip, Instruction)` pairs or [`Record`] values, binding direct branches to unambiguous entry addresses.
    pub fn from_entries(
        target: impl AssemblyTarget,
        entries: &[impl BlockEntry],
    ) -> (Self, Vec<Label>) {
        let mut block = Self::for_target(target);
        let labels = block.extend_from_slice(entries);
        (block, labels)
    }

    /// Collects the entire iterator so branches can refer to later entries.
    pub fn extend_entries<E: BlockEntry>(
        &mut self,
        entries: impl IntoIterator<Item = E>,
    ) -> Vec<Label> {
        let list: Vec<_> = entries.into_iter().collect();
        self.extend_from_slice(&list)
    }

    /// Returns labels in input order. To rebind branches across separate calls, share one [`Self::map_entries`] result with [`Self::push_mapped`].
    pub fn extend_from_slice(&mut self, entries: &[impl BlockEntry]) -> Vec<Label> {
        if let Some(find) = crate::label::ordered(entries, |e| e.entry().0) {
            let base_lbl = self.labels.len();
            self.labels.resize(base_lbl + entries.len(), None);
            let labels: Vec<Label> = (base_lbl..base_lbl + entries.len())
                .map(|id| Label::new(id as u32))
                .collect();
            for (entry, &label) in entries.iter().zip(&labels) {
                let (_, input) = entry.entry();
                self.place(label);
                if let Some(dest) = input.instruction().near_branch_target()
                    && let Some(pos) = find(dest)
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

    /// Rebinds direct branches within this slice. Use [`Self::extend_from_slice`] to get the entry labels.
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
    pub const fn mode(&self) -> CodeMode {
        self.mode
    }

    pub const fn bitness(&self) -> Bitness {
        self.mode.bitness()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty() && self.fixups.is_empty()
    }

    /// Allocates a new unbound [`Label`].
    #[inline]
    pub fn label(&mut self) -> Label {
        let id = self.labels.len() as u32;
        self.labels.push(None);
        Label::new(id)
    }

    /// Returns a label bound to the current position.
    pub fn here(&mut self) -> Label {
        let label = self.label();
        self.place(label);
        label
    }

    fn current_pos(&self) -> (u32, u32) {
        (self.fixups.len() as u32, self.bytes.len() as u32)
    }

    /// Binds `label` to the current position in the block.
    pub fn place(&mut self, label: Label) -> &mut Self {
        let idx = label.0 as usize;
        let pos = self.current_pos();
        let kind = match self.labels.get_mut(idx) {
            Some(slot @ None) => {
                *slot = Some(pos);
                return self;
            }
            Some(_) => BlockErrorKind::DuplicateLabel(label),
            None => BlockErrorKind::UnboundLabel(label),
        };
        let item = self.next_item();
        self.fixup(item, Some(label.into()), Patch::Error(kind));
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

    /// Selection and layout errors are reported by [`Self::encode`].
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
        let request = mnemonic.into();
        let bits = self.bitness();
        if !self.features.active()
            && request.modifiers == super::Modifiers::new()
            && let Some(plan) = request.mnemonic.branch_template(bits)
            && assembler::fits_size(request, bits, plan.code)
        {
            return self.prepared_branch(
                &Instruction::branch(plan.code, 0),
                target,
                plan.reach,
                &plan.bytes[..plan.reach.len() as usize],
            );
        }
        self.add_assembled(request, &[Operand::Branch(0)], Binding::Target(target))
    }

    pub fn jmp(&mut self, target: impl Into<Target>) -> &mut Self {
        let item = self.next_item();
        self.add_branch(
            item,
            Instruction::branch(Code::JMP_RELBRB, 0),
            target.into(),
            BranchPolicy::Select,
        );
        self.last_terminator_end = Some(self.current_pos());
        self
    }

    pub fn jcc(&mut self, condition: Condition, target: impl Into<Target>) -> &mut Self {
        let item = self.next_item();
        self.last_terminator_end = None;
        self.add_branch(
            item,
            Instruction::branch(legacy::JCC_SHORT[condition as usize], 0),
            target.into(),
            BranchPolicy::Select,
        );
        self
    }

    pub fn call(&mut self, target: impl Into<Target>) -> &mut Self {
        self.push_target(
            Instruction::branch(legacy::CALL_NEAR[self.bitness() as usize], 0),
            target,
        )
    }

    pub fn bytes(&mut self, data: &[u8]) -> &mut Self {
        let _ = self.next_item();
        if !data.is_empty() {
            self.last_terminator_end = None;
            self.bytes.extend_from_slice(data);
        }
        self
    }

    /// Pads the current position to a power-of-two byte boundary with architectural NOPs.
    pub fn align(&mut self, alignment: u32) -> &mut Self {
        let item = self.next_item();
        if !alignment.is_power_of_two() {
            self.fixup(
                item,
                None,
                Patch::Error(BlockErrorKind::InvalidAlignment(alignment)),
            );
        } else if alignment > 1 {
            self.fixup(item, None, Patch::Align(alignment));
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

    fn finish_instruction(&mut self, instruction: &Instruction) -> &mut Self {
        self.last_terminator_end =
            unconditional_terminator(instruction.flow()).then(|| self.current_pos());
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
            let (kind, _) = record.instruction().absolute_field(self.bitness())?;
            Some((0, record.displacement_field(kind)))
        });
        let error = if record.bitness() != self.bitness() {
            EncodeError::Bitness
        } else if field.is_none() && target.is_some() {
            EncodeError::Operands
        } else {
            if let Some((address, field)) = field {
                let target = target.unwrap_or(Target::Address(address));
                self.fixup(
                    item,
                    Some(target),
                    Patch::Address {
                        len: record.bytes().len() as u8,
                        field,
                        form: AddressForm::Original,
                    },
                );
            }
            self.bytes.extend_from_slice(record.bytes());
            return self.finish_instruction(record.instruction());
        };
        self.fixup(item, target, Patch::Error(BlockErrorKind::Encode(error)));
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
        self.fixup(
            item,
            None,
            Patch::Error(BlockErrorKind::Encode(EncodeError::Displacement)),
        );
        self
    }

    #[doc(hidden)]
    #[inline]
    pub fn bind_operands(
        &mut self,
        mnemonic: Assembly,
        operands: &mut [Operand],
        binding: Binding,
        request: &Option<(usize, assembler::Request)>,
    ) -> &mut Self {
        let Some((slot, plan)) = request else {
            mnemonic.resolve_address(operands);
            return self.add_assembled(mnemonic, operands, binding);
        };
        let Operand::Memory(memory) = operands[*slot] else {
            unreachable!()
        };
        self.bind_memory(plan, memory, binding)
    }

    fn bind_memory(
        &mut self,
        plan: &assembler::Request,
        mut memory: super::Memory,
        binding: Binding,
    ) -> &mut Self {
        let mut request = *plan;
        if matches!(binding, Binding::Target(_)) {
            memory.displacement = 0;
        }
        let mut buf = [0; 15];
        let mut accept = |code, raw: &[u8]| self.supports(code, raw);
        let selected = request.bind(memory).and_then(|()| {
            request.select(
                self.bitness(),
                &mut buf,
                self.features.active().then_some(&mut accept),
            )
        });
        self.add_selected(selected, &buf, binding, false)
    }

    fn add_assembled(
        &mut self,
        mnemonic: Assembly,
        operands: &[Operand],
        binding: Binding,
    ) -> &mut Self {
        self.add_filtered(mnemonic, operands, binding, None)
    }

    #[inline]
    fn prepared_branch(
        &mut self,
        inst: &Instruction,
        target: Target,
        first: relative::Reach,
        bytes: &[u8],
    ) -> &mut Self {
        let item = self.next_item();
        let rule = BranchRule {
            code: inst.code(),
            heads: HeadMask::MAX,
            first,
        };
        self.fixup(
            item,
            Some(target),
            Patch::Branch {
                rule,
                flags: inst.raw_flags(),
                policy: BranchPolicy::Select,
            },
        );
        self.bytes.extend_from_slice(bytes);
        self.finish_instruction(inst)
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
        let (selected, buf, reach) = &template.0[self.bitness() as usize];
        if let (Some(first), Ok((inst, len)), Binding::Target(target)) =
            (*reach, *selected, binding)
            && !self.features.active()
        {
            return self.prepared_branch(&inst, target, first, &buf[..len]);
        }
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
            filter.is_none_or(|matches| matches(code, self.bitness()))
                && (!check || self.supports(code, raw))
        };
        let selected = assembler::select(
            self.bitness(),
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
                self.fixup(
                    item,
                    explicit_target,
                    Patch::Error(BlockErrorKind::from_assemble(err)),
                );
                return self;
            }
        };

        if let Some(dest) = instruction.near_branch_target() {
            let target = explicit_target.unwrap_or(Target::Address(dest));
            if encoder::branch_form(instruction.code()).is_some() {
                self.add_branch(item, instruction, target, BranchPolicy::Select);
            } else if deferred && !self.supports(instruction.code(), &buf[..len]) {
                self.fixup(
                    item,
                    Some(target),
                    Patch::Error(BlockErrorKind::Assemble(AssembleError::UnsupportedTarget)),
                );
            } else {
                self.add_address(item, instruction, target, true, &buf[..len]);
            }
            return self.finish_instruction(&instruction);
        }

        if let Some(dest) = instruction.ip_relative_memory_address().or_else(|| {
            explicit_target?;
            instruction.absolute_field(self.bitness()).map(|_| 0)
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
            self.add_address(
                item,
                instruction,
                target,
                instruction.displacement_size() != 0,
                &buf[..len],
            );
        } else if explicit_target.is_some() {
            self.fixup(
                item,
                explicit_target,
                Patch::Error(BlockErrorKind::Encode(EncodeError::Operands)),
            );
            self.last_terminator_end = None;
            return self;
        } else {
            self.bytes.extend_from_slice(&buf[..len]);
        }
        self.finish_instruction(&instruction)
    }

    fn add_address(
        &mut self,
        item: u32,
        inst: Instruction,
        target: Target,
        exact: bool,
        bytes: &[u8],
    ) {
        let len = bytes.len() as u8;
        let (kind, width, tail) = if inst.near_branch_target().is_some() {
            (AddressKind::Absolute, 8, 0)
        } else {
            let (kind, width) = match inst.base {
                Register::RIP => (AddressKind::Relative(64), 4),
                Register::EIP => (AddressKind::Relative(32), 4),
                _ => inst
                    .absolute_field(self.bitness())
                    .expect("address operand"),
            };
            (kind, width, inst.code().memory_tail())
        };
        let field = AddressField::new(len - width - tail, width, kind);
        let form = if !exact
            && kind == AddressKind::SignExtended
            && let Some(code) = inst.code().moffs()
            && let Ok(encoded) = encoder::encode(self.bitness(), &inst.widened(code), 0)
        {
            let mut head = [0; 15 - 8];
            let n = encoded.byte_len() - 8;
            head[..n].copy_from_slice(&encoded.bytes()[..n]);
            AddressForm::Moffs {
                head,
                len: encoded.byte_len() as u8,
                supported: self.supports(code, encoded.bytes()),
            }
        } else {
            AddressForm::Fixed
        };
        self.fixup(item, Some(target), Patch::Address { len, field, form });
        self.bytes.extend_from_slice(bytes);
    }

    fn add_instruction(
        &mut self,
        instruction: Instruction,
        explicit_target: Option<Target>,
        exact: bool,
    ) -> &mut Self {
        let item = self.next_item();
        let mut probe = instruction;
        let dest = if let Some(dest) = instruction.near_branch_target() {
            if encoder::branch_form(instruction.code()).is_some() {
                self.add_branch(
                    item,
                    instruction,
                    explicit_target.unwrap_or(Target::Address(dest)),
                    if exact {
                        BranchPolicy::Exact
                    } else {
                        BranchPolicy::Relax
                    },
                );
                return self.finish_instruction(&instruction);
            }
            probe.values[0] = 0;
            Some(dest)
        } else {
            let address = instruction.ip_relative_memory_address().or_else(|| {
                explicit_target?;
                instruction.absolute_field(self.bitness()).map(|_| 0)
            });
            probe.values[MEMORY_SLOT] = 0;
            address
        };
        if let Some(dest) = dest {
            let target = explicit_target.unwrap_or(Target::Address(dest));
            let mut buf = encoder::Buffer::default();
            match encoder::encode_raw(self.bitness(), &probe, 0, &mut buf) {
                Ok(len) => self.add_address(item, instruction, target, exact, &buf[..len]),
                Err(e) => self.fixup(item, Some(target), Patch::Error(BlockErrorKind::Encode(e))),
            }
        } else if explicit_target.is_some() {
            self.fixup(
                item,
                explicit_target,
                Patch::Error(BlockErrorKind::Encode(EncodeError::Operands)),
            );
            self.last_terminator_end = None;
            return self;
        } else {
            return self.encode_fixed(item, instruction);
        }
        self.finish_instruction(&instruction)
    }

    fn encode_fixed(&mut self, item: u32, instruction: Instruction) -> &mut Self {
        if let Err(e) = encoder::encode_into(self.bitness(), &instruction, 0, &mut self.bytes) {
            self.fixup(item, None, Patch::Error(BlockErrorKind::Encode(e)));
        }
        self.finish_instruction(&instruction)
    }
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
    let mode = target.mode();
    let features = Captured::capture(&target);
    let mut map = EntryMap::with_capacity(blocks.iter().map(|(list, _)| list.len()).sum());
    let mut built = Vec::with_capacity(blocks.len());
    for (i, &(list, ip)) in blocks.iter().enumerate() {
        let mut block = Block::with_features(mode, features);
        block.far_branch = far_branch;
        block.labels.reserve(list.len());
        let mut len = 0;
        map.extend(
            list.iter().map(|e| {
                let (ip, input) = e.entry();
                if let Some(record) = input.record() {
                    len += record.bytes().len();
                }
                (ip, block.label())
            }),
            |label| (i, label).into(),
        );
        block.bytes.reserve(len);
        built.push((block, ip));
    }
    map.index();
    let mut labels = map.labels().iter();
    for ((block, _), &(list, _)) in built.iter_mut().zip(blocks) {
        for (entry, &label) in list.iter().zip(&mut labels) {
            block.place(label).push_mapped(&map, entry);
        }
    }
    layout::relocated(built)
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
    block.into_encoded(new_ip)
}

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
