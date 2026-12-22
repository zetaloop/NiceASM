use alloc::{vec, vec::Vec};
use core::{fmt, ops::Range};

pub use crate::label::{EntryMap, Label, Target};

use super::{
    AssemblyTarget, Code, Error, Instruction, Operand, Record, Relative, Slot, memory::OffsetForm,
};

pub trait BlockInput {
    fn instruction(&self) -> &Instruction;
    fn record(&self) -> Option<&Record> {
        None
    }
}

impl BlockInput for Instruction {
    fn instruction(&self) -> &Instruction {
        self
    }
}

impl BlockInput for Record {
    fn instruction(&self) -> &Instruction {
        self.instruction()
    }
    fn record(&self) -> Option<&Record> {
        Some(self)
    }
}

impl<T: BlockInput + ?Sized> BlockInput for &T {
    fn instruction(&self) -> &Instruction {
        (*self).instruction()
    }
    fn record(&self) -> Option<&Record> {
        (*self).record()
    }
}

/// An instruction and its address in the source block.
pub trait BlockEntry {
    type Input: BlockInput;
    fn entry(&self) -> (u64, &Self::Input);
}

impl BlockEntry for (u64, Instruction) {
    type Input = Instruction;

    fn entry(&self) -> (u64, &Instruction) {
        (self.0, &self.1)
    }
}

impl BlockEntry for Record {
    type Input = Self;

    fn entry(&self) -> (u64, &Self) {
        (self.ip(), self)
    }
}

impl<T: BlockEntry + ?Sized> BlockEntry for &T {
    type Input = T::Input;

    fn entry(&self) -> (u64, &Self::Input) {
        (*self).entry()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockErrorKind {
    Encode(Error),
    InvalidAlignment(u32),
    UnboundLabel(Label),
    DuplicateLabel(Label),
    AmbiguousTarget(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockError {
    pub block: usize,
    pub ip: u64,
    pub target: Option<Target>,
    pub kind: BlockErrorKind,
    pub location: Option<crate::SourceLocation>,
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(location) = self.location {
            write!(f, "{location}: ")?;
        }
        write!(f, "block {} at {:#x}: ", self.block, self.ip)?;
        match self.kind {
            BlockErrorKind::Encode(e) => fmt::Display::fmt(&e, f),
            BlockErrorKind::InvalidAlignment(n) => write!(f, "alignment {n} is not a power of two"),
            BlockErrorKind::UnboundLabel(l) => write!(f, "unbound label {}", l.0),
            BlockErrorKind::DuplicateLabel(l) => write!(f, "duplicate label {}", l.0),
            BlockErrorKind::AmbiguousTarget(ip) => {
                write!(f, "ambiguous branch target {ip:#x}")
            }
        }
    }
}

impl core::error::Error for BlockError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockLayout {
    ip: u64,
    len: usize,
    labels: Vec<Option<usize>>,
}

impl BlockLayout {
    pub const fn base_ip(&self) -> u64 {
        self.ip
    }
    pub const fn len(&self) -> usize {
        self.len
    }
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn label_offsets(&self) -> &[Option<usize>] {
        &self.labels
    }
    pub fn label_offset(&self, label: Label) -> Option<usize> {
        self.labels.get(label.0 as usize).copied().flatten()
    }
    pub fn label_ip(&self, label: Label) -> Option<u64> {
        self.label_offset(label)
            .map(|n| self.ip.wrapping_add(n as u64))
    }
}

#[derive(Clone, Copy)]
pub(super) enum Long {
    Direct,
    Skip(u32),
    Taken,
}

impl Long {
    fn len(self) -> u8 {
        match self {
            Self::Direct => 4,
            Self::Skip(_) => 8,
            Self::Taken => 12,
        }
    }
    fn write(
        self,
        word: u32,
        rule: &Relative,
        ip: u64,
        address: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let b = Code::B_ONLY_BRANCH_IMM;
        let direct = b.relative().unwrap();
        let last = ip.wrapping_add(u64::from(self.len() - 4));
        let jump = direct.encode(b.form().value, last, address)?;
        match self {
            Self::Direct => {}
            Self::Skip(inverse) => {
                out.extend_from_slice(&rule.encode(inverse, ip, ip.wrapping_add(8))?.to_le_bytes())
            }
            Self::Taken => {
                out.extend_from_slice(&rule.encode(word, ip, ip.wrapping_add(8))?.to_le_bytes());
                out.extend_from_slice(
                    &direct
                        .encode(b.form().value, ip.wrapping_add(4), ip.wrapping_add(12))?
                        .to_le_bytes(),
                );
            }
        }
        out.extend_from_slice(&jump.to_le_bytes());
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Field {
    Relative(&'static Relative, Option<Code>),
    Low12 { start: u8, scale: u8 },
}

impl Slot {
    pub(super) const fn page_field(self) -> (u8, u8, u32) {
        match self {
            Self::Memory(form) => match form.offset {
                OffsetForm::Immediate {
                    start,
                    width: 12,
                    shift,
                    sign: None,
                } => (start, shift, 0),
                _ => panic!("expected unsigned page offset"),
            },
            Self::Shifted {
                wire: &[(start, 12)],
                select,
                step: 12,
                ..
            } => (start, 0, 1 << select),
            _ => panic!("expected page immediate"),
        }
    }
}

impl Field {
    fn apply(self, word: u32, ip: u64, address: u64) -> Result<u32, Error> {
        match self {
            Self::Relative(rule, _) => rule.encode(word, ip, rule.base(address)),
            Self::Low12 { start, scale } => {
                let low = (address & 0xfff) as u32;
                if low & ((1 << scale) - 1) != 0 {
                    return Err(Error::Alignment);
                }
                Ok((word & !(0xfff << start)) | ((low >> scale) << start))
            }
        }
    }
}

#[derive(Clone)]
enum Node {
    Fixed {
        data: Range<usize>,
        code: bool,
    },
    Place(Label),
    Align(u32),
    Word {
        word: u32,
        field: Field,
        target: Target,
    },
    Error(BlockErrorKind, Option<Target>),
}

#[derive(Default, Clone)]
pub struct Block {
    data: Vec<u8>,
    nodes: Vec<Node>,
    labels: u32,
    relaxable: bool,
    sources: crate::text::SourceMap,
}

impl Block {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn text_locations(&mut self) -> (usize, &mut crate::text::SourceMap) {
        (self.nodes.len(), &mut self.sources)
    }

    #[doc(hidden)]
    #[inline]
    pub fn reserve_assembly(&mut self, nodes: usize, words: usize) {
        self.nodes.reserve(nodes);
        self.data.reserve(4 * words);
    }

    /// Whether no code, data, or pending emission has been appended.
    pub fn is_empty(&self) -> bool {
        self.nodes.iter().all(|node| matches!(node, Node::Place(_)))
    }

    pub fn clear(&mut self) {
        self.data.clear();
        self.nodes.clear();
        self.labels = 0;
        self.relaxable = false;
        self.sources.clear();
    }

    /// Appends assembly with local labels. A parse error discards the appended statements.
    pub fn append_text(&mut self, source: &str) -> Result<&mut Self, super::text::ParseError> {
        let (nodes, data, labels, relaxable) = (
            self.nodes.len(),
            self.data.len(),
            self.labels,
            self.relaxable,
        );
        if let Err(error) = super::text::append(self, source) {
            self.nodes.truncate(nodes);
            self.data.truncate(data);
            self.labels = labels;
            self.relaxable = relaxable;
            if let Some(Node::Fixed { data: range, .. }) = self.nodes.last_mut() {
                range.end = data;
            }
            return Err(error);
        }
        Ok(self)
    }

    pub(super) fn assembly_error(&self) -> bool {
        matches!(self.nodes.last(), Some(Node::Error(..)))
    }

    pub fn label(&mut self) -> Label {
        let label = Label(self.labels);
        self.labels += 1;
        label
    }

    pub fn map_entries(&mut self, entries: &[impl BlockEntry]) -> EntryMap {
        let mut map = EntryMap::with_capacity(entries.len());
        map.extend(
            entries.iter().map(|e| (e.entry().0, self.label())),
            Target::from,
        );
        map.index();
        map
    }

    /// Binds direct control transfers to unique source entries; data addresses stay fixed.
    pub fn push_mapped(&mut self, map: &EntryMap, entry: impl BlockEntry) -> &mut Self {
        let (_, input) = entry.entry();
        if let Some(ip) = input.instruction().branch_target() {
            let mut targets = map.targets(ip);
            if let Some(target) = targets.next() {
                if targets.next().is_none() {
                    return self.push_target(input, target);
                }
                self.nodes.push(Node::Error(
                    BlockErrorKind::AmbiguousTarget(ip),
                    Some(ip.into()),
                ));
                return self;
            }
        }
        self.push(input)
    }

    pub fn from_entries(entries: &[impl BlockEntry]) -> (Self, Vec<Label>) {
        let mut block = Self::new();
        let labels = block.extend_from_slice(entries);
        (block, labels)
    }

    pub fn extend_entries<E: BlockEntry>(
        &mut self,
        entries: impl IntoIterator<Item = E>,
    ) -> Vec<Label> {
        let entries: Vec<_> = entries.into_iter().collect();
        self.extend_from_slice(&entries)
    }

    /// Imports a sequence and binds direct transfers between its entries.
    pub fn extend_from_slice(&mut self, entries: &[impl BlockEntry]) -> Vec<Label> {
        self.reserve_assembly(2 * entries.len(), entries.len());
        let map = self.map_entries(entries);
        for (entry, &label) in entries.iter().zip(map.labels()) {
            self.place(label).push_mapped(&map, entry);
        }
        map.into_labels()
    }

    pub fn place(&mut self, label: Label) -> &mut Self {
        self.nodes.push(Node::Place(label));
        self
    }

    fn fixed(&mut self, bytes: &[u8], code: bool) -> &mut Self {
        if !bytes.is_empty() {
            let start = self.data.len();
            self.data.extend_from_slice(bytes);
            if let Some(Node::Fixed {
                data,
                code: previous,
            }) = self.nodes.last_mut()
                && *previous == code
            {
                data.end = self.data.len();
            } else {
                self.nodes.push(Node::Fixed {
                    data: start..self.data.len(),
                    code,
                });
            }
        }
        self
    }

    pub fn bytes(&mut self, data: &[u8]) -> &mut Self {
        self.fixed(data, false)
    }

    /// Aligns the next byte at its final address, filling aligned words with NOPs.
    pub fn align(&mut self, alignment: u32) -> &mut Self {
        if !alignment.is_power_of_two() {
            self.nodes.push(Node::Error(
                BlockErrorKind::InvalidAlignment(alignment),
                None,
            ));
        } else if alignment > 1 {
            self.nodes.push(Node::Align(alignment));
        }
        self
    }

    /// Semantic conditional branches can expand into direct transfers. Original records keep their word.
    pub fn push(&mut self, input: impl BlockInput) -> &mut Self {
        self.add(input, None, false)
    }

    /// Binds an explicit PC-relative operand. ADRP selects the page of the resolved address.
    pub fn push_target(&mut self, input: impl BlockInput, target: impl Into<Target>) -> &mut Self {
        self.add(input, Some(target.into()), false)
    }

    pub fn push_exact(&mut self, inst: Instruction) -> &mut Self {
        self.add(inst, None, true)
    }

    pub fn push_exact_target(&mut self, inst: Instruction, target: impl Into<Target>) -> &mut Self {
        self.add(inst, Some(target.into()), true)
    }

    fn assembled(
        &mut self,
        mnemonic: impl AssemblyTarget,
        operands: &[Operand],
        target: Option<Target>,
    ) -> Option<Instruction> {
        match Instruction::assemble(mnemonic, operands) {
            Ok(i) => Some(i),
            Err(e) => {
                self.nodes
                    .push(Node::Error(BlockErrorKind::Encode(e), target));
                None
            }
        }
    }

    #[doc(hidden)]
    pub fn operand_error(&mut self) -> &mut Self {
        self.nodes
            .push(Node::Error(BlockErrorKind::Encode(Error::Operand), None));
        self
    }

    pub fn emit(&mut self, mnemonic: impl AssemblyTarget, operands: &[Operand]) -> &mut Self {
        if let Some(i) = self.assembled(mnemonic, operands, None) {
            self.push(i);
        }
        self
    }

    /// Assembles the complete operand list and replaces its PC-relative target.
    pub fn emit_target(
        &mut self,
        mnemonic: impl AssemblyTarget,
        operands: &[Operand],
        target: impl Into<Target>,
    ) -> &mut Self {
        let target = target.into();
        if let Some(i) = self.assembled(mnemonic, operands, Some(target)) {
            self.push_target(i, target);
        }
        self
    }

    /// Assembles the complete operand list and binds its page-offset field.
    pub fn emit_lo12(
        &mut self,
        mnemonic: impl AssemblyTarget,
        operands: &[Operand],
        target: impl Into<Target>,
    ) -> &mut Self {
        let target = target.into();
        if let Some(i) = self.assembled(mnemonic, operands, Some(target)) {
            self.push_lo12(i, target);
        }
        self
    }

    /// Appends a direct branch with a single target operand.
    pub fn branch(
        &mut self,
        mnemonic: impl AssemblyTarget,
        target: impl Into<Target>,
    ) -> &mut Self {
        let target = target.into();
        if let Some(i) = self.assembled(mnemonic, &[Operand::Address(0)], Some(target)) {
            if i.branch_target().is_some() {
                self.push_target(i, target);
            } else {
                self.nodes.push(Node::Error(
                    BlockErrorKind::Encode(Error::Operand),
                    Some(target),
                ));
            }
        }
        self
    }

    fn add(&mut self, input: impl BlockInput, target: Option<Target>, exact: bool) -> &mut Self {
        let inst = input.instruction();
        let record = input.record();
        let word = record.map_or(inst.fields, Record::word);
        let node = if let Some(rule) = inst.code.relative() {
            if target.is_none() && rule.base(inst.target) != inst.target {
                Node::Error(
                    BlockErrorKind::Encode(Error::Alignment),
                    Some(inst.target.into()),
                )
            } else {
                let code = (!exact && record.is_none()).then_some(inst.code);
                self.relaxable |= code.is_some();
                Node::Word {
                    word,
                    field: Field::Relative(rule, code),
                    target: target.unwrap_or(Target::Address(inst.target)),
                }
            }
        } else if let Some(t) = target {
            Node::Error(BlockErrorKind::Encode(Error::Operand), Some(t))
        } else {
            return self.fixed(&word.to_le_bytes(), true);
        };
        self.nodes.push(node);
        self
    }

    /// Binds an ADD immediate or an unsigned load/store offset to the low 12 address bits.
    pub fn push_lo12(&mut self, input: impl BlockInput, target: impl Into<Target>) -> &mut Self {
        let inst = input.instruction();
        let target = target.into();
        self.nodes.push(match inst.code.page_field() {
            Some((start, scale, shift_bit)) => Node::Word {
                word: input.record().map_or(inst.fields, Record::word) & !shift_bit,
                field: Field::Low12 { start, scale },
                target,
            },
            None => Node::Error(BlockErrorKind::Encode(Error::Operand), Some(target)),
        });
        self
    }

    fn layout(
        &self,
        block: usize,
        ip: u64,
        wide: &[Option<Long>],
    ) -> Result<BlockLayout, BlockError> {
        let mut layout = BlockLayout {
            ip,
            len: 0,
            labels: vec![None; self.labels as usize],
        };
        for (i, node) in self.nodes.iter().enumerate() {
            let at = ip.wrapping_add(layout.len as u64);
            let error = |kind, target| BlockError {
                block,
                ip: at,
                target,
                kind,
                location: self.sources.get(i),
            };
            if at & 3 != 0 && matches!(node, Node::Fixed { code: true, .. } | Node::Word { .. }) {
                return Err(error(BlockErrorKind::Encode(Error::Alignment), None));
            }
            match node {
                Node::Fixed { data, .. } => layout.len += data.len(),
                Node::Align(n) => layout.len += padding(at, *n),
                Node::Word { .. } => layout.len += width(wide, i),
                Node::Error(kind, t) => return Err(error(*kind, *t)),
                Node::Place(l) => {
                    let pos = layout
                        .labels
                        .get_mut(l.0 as usize)
                        .ok_or_else(|| error(BlockErrorKind::UnboundLabel(*l), None))?;
                    if pos.replace(layout.len).is_some() {
                        return Err(error(BlockErrorKind::DuplicateLabel(*l), None));
                    }
                }
            }
        }
        Ok(layout)
    }

    fn write(
        &self,
        block: usize,
        layouts: &[BlockLayout],
        wide: &[Option<Long>],
        out: &mut Vec<u8>,
    ) -> Result<(), BlockError> {
        let start = out.len();
        out.reserve(layouts[block].len);
        for (i, node) in self.nodes.iter().enumerate() {
            match node {
                Node::Fixed { data, .. } => out.extend_from_slice(&self.data[data.clone()]),
                Node::Align(n) => {
                    let ip = layouts[block].ip.wrapping_add((out.len() - start) as u64);
                    let pad = padding(ip, *n);
                    out.resize(out.len() + pad % 4, 0);
                    for _ in 0..pad / 4 {
                        out.extend_from_slice(&Code::NOP_HI_HINTS.form().value.to_le_bytes());
                    }
                }
                Node::Place(_) => {}
                Node::Error(..) => unreachable!(),
                Node::Word {
                    word,
                    field,
                    target,
                } => {
                    let ip = layouts[block].ip.wrapping_add((out.len() - start) as u64);
                    let result = address(layouts, block, *target).and_then(|a| {
                        if let Some(Some(long)) = wide.get(i)
                            && let Field::Relative(rule, _) = field
                        {
                            long.write(*word, rule, ip, a, out)
                        } else {
                            field
                                .apply(*word, ip, a)
                                .map(|w| out.extend_from_slice(&w.to_le_bytes()))
                        }
                        .map_err(BlockErrorKind::Encode)
                    });
                    if let Err(kind) = result {
                        out.truncate(start);
                        return Err(BlockError {
                            block,
                            ip,
                            target: Some(*target),
                            kind,
                            location: self.sources.get(i),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    pub fn encode(&self, ip: u64) -> Result<(Vec<u8>, BlockLayout), BlockError> {
        let mut out = Vec::new();
        let layout = self.encode_into(ip, &mut out)?;
        Ok((out, layout))
    }

    pub fn encode_into(&self, ip: u64, out: &mut Vec<u8>) -> Result<BlockLayout, BlockError> {
        let mut layout = self.layout(0, ip, &[])?;
        match self.write(0, core::slice::from_ref(&layout), &[], out) {
            Ok(()) => return Ok(layout),
            Err(e) if self.relaxable && e.may_move() => {}
            Err(e) => return Err(e),
        }
        let mut wide = Vec::new();
        settle(
            &[(self, ip)],
            core::slice::from_mut(&mut layout),
            core::slice::from_mut(&mut wide),
        )?;
        self.write(0, core::slice::from_ref(&layout), &wide, out)?;
        Ok(layout)
    }
}

fn address(layouts: &[BlockLayout], block: usize, target: Target) -> Result<u64, BlockErrorKind> {
    let (b, l, n) = match target {
        Target::Address(ip) => return Ok(ip),
        Target::Label(l, n) => (block, l, n),
        Target::Block(b, l, n) => (b, l, n),
    };
    layouts
        .get(b)
        .and_then(|b| b.label_ip(l))
        .map(|a| a.wrapping_add_signed(n))
        .ok_or(BlockErrorKind::UnboundLabel(l))
}

impl BlockError {
    fn may_move(&self) -> bool {
        matches!(
            self.kind,
            BlockErrorKind::Encode(Error::Alignment | Error::Displacement)
        )
    }
}

fn width(wide: &[Option<Long>], i: usize) -> usize {
    wide.get(i)
        .copied()
        .flatten()
        .map_or(4, |long| usize::from(long.len()))
}

fn padding(ip: u64, alignment: u32) -> usize {
    (ip.wrapping_neg() & u64::from(alignment - 1)) as usize
}

fn settle(
    blocks: &[(&Block, u64)],
    layouts: &mut [BlockLayout],
    wide: &mut [Vec<Option<Long>>],
) -> Result<(), BlockError> {
    loop {
        let mut changed = false;
        for (b, &(block, base)) in blocks.iter().enumerate() {
            if !block.relaxable {
                continue;
            }
            let mut ip = base;
            for (i, node) in block.nodes.iter().enumerate() {
                match node {
                    Node::Fixed { data, .. } => ip = ip.wrapping_add(data.len() as u64),
                    Node::Align(n) => ip = ip.wrapping_add(padding(ip, *n) as u64),
                    Node::Word {
                        word,
                        field,
                        target,
                    } => {
                        let len = width(&wide[b], i);
                        if let Field::Relative(rule, Some(code)) = *field
                            && wide[b].get(i).is_none_or(Option::is_none)
                            && let Ok(dest) = address(layouts, b, *target)
                            && rule.encode(*word, ip, dest) == Err(Error::Displacement)
                            && let Some(long) = code.expansion(*word)
                        {
                            wide[b].resize(block.nodes.len(), None);
                            wide[b][i] = Some(long);
                            changed |= long.len() > 4;
                        }
                        ip = ip.wrapping_add(len as u64);
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            return Ok(());
        }
        for (i, &(b, ip)) in blocks.iter().enumerate() {
            layouts[i] = b.layout(i, ip, &wide[i])?;
        }
    }
}

pub fn encode_blocks(blocks: &[(&Block, u64)]) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let mut layouts = blocks
        .iter()
        .enumerate()
        .map(|(i, (b, ip))| b.layout(i, *ip, &[]))
        .collect::<Result<Vec<_>, _>>()?;
    let emit = |layouts: &[BlockLayout], wide: &[Vec<Option<Long>>]| {
        blocks
            .iter()
            .enumerate()
            .map(|(i, (b, _))| {
                let mut out = Vec::new();
                b.write(i, layouts, wide.get(i).map_or(&[], Vec::as_slice), &mut out)?;
                Ok(out)
            })
            .collect::<Result<Vec<_>, BlockError>>()
    };
    let bytes = match emit(&layouts, &[]) {
        Ok(out) => out,
        Err(e) if e.may_move() && blocks.iter().any(|(b, _)| b.relaxable) => {
            let mut wide = vec![Vec::new(); blocks.len()];
            settle(blocks, &mut layouts, &mut wide)?;
            emit(&layouts, &wide)?
        }
        Err(e) => return Err(e),
    };
    Ok(bytes.into_iter().zip(layouts).collect())
}

/// Relocates a set of blocks together, rebinding direct branches across their original entries.
pub fn relocate_blocks<E: BlockEntry>(
    blocks: &[(&[E], u64)],
) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let mut map = EntryMap::with_capacity(blocks.iter().map(|(list, _)| list.len()).sum());
    let mut built: Vec<_> = blocks
        .iter()
        .enumerate()
        .map(|(i, (list, _))| {
            let mut block = Block::new();
            block.reserve_assembly(2 * list.len(), list.len());
            map.extend(list.iter().map(|e| (e.entry().0, block.label())), |l| {
                (i, l).into()
            });
            block
        })
        .collect();
    map.index();
    let mut labels = map.labels().iter();
    for (b, (entries, _)) in built.iter_mut().zip(blocks) {
        for (entry, &label) in entries.iter().zip(&mut labels) {
            b.place(label).push_mapped(&map, entry);
        }
    }
    let placed: Vec<_> = built
        .iter()
        .zip(blocks)
        .map(|(b, (_, ip))| (b, *ip))
        .collect();
    encode_blocks(&placed)
}

pub fn relocate(
    entries: &[impl BlockEntry],
    ip: u64,
) -> Result<(Vec<u8>, BlockLayout), BlockError> {
    Block::from_entries(entries).0.encode(ip)
}

/// Appends relocated instructions to `output`, leaving its original contents intact on error.
pub fn relocate_into(
    entries: &[impl BlockEntry],
    ip: u64,
    output: &mut Vec<u8>,
) -> Result<BlockLayout, BlockError> {
    Block::from_entries(entries).0.encode_into(ip, output)
}
