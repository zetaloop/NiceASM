use alloc::{vec, vec::Vec};
use core::{fmt, ops::Range};

pub use crate::label::EntryMap;
use crate::label::padding;
pub type Label = crate::label::Label<u64>;
pub type Target = crate::label::Target<u64>;

use super::{
    Code, Error, Instruction, Mnemonic, Offset, Operand, Record, Relative, Slot, cpu,
    memory::OffsetForm,
};

crate::macros::block_inputs!(u64);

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

type Placed = (Vec<u8>, BlockLayout);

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

type Select = fn(&dyn cpu::Target, Mnemonic, &[Operand]) -> Result<Instruction, Error>;

#[derive(Default, Clone)]
pub struct Block<'a> {
    cpu: Option<(&'a (dyn cpu::Target + Sync), Select)>,
    data: Vec<u8>,
    nodes: Vec<Node>,
    labels: u32,
    relaxable: bool,
    sources: crate::text::SourceMap,
}

impl<'a> Block<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a block whose assembly requests use `cpu` as their hardware target.
    pub fn with_cpu(cpu: &'a (dyn cpu::Target + Sync)) -> Self {
        Self {
            cpu: Some((cpu, |cpu, mnemonic, operands| {
                Instruction::assemble((mnemonic, cpu), operands)
            })),
            ..Self::new()
        }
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

    /// A block containing only labels is empty.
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

    #[doc(hidden)]
    pub fn assemble(&self, mnemonic: Mnemonic, operands: &[Operand]) -> Result<Instruction, Error> {
        match self.cpu {
            Some((cpu, select)) => select(cpu, mnemonic, operands),
            None => Instruction::assemble(mnemonic, operands),
        }
    }

    #[doc(hidden)]
    #[inline]
    pub fn template(
        &self,
        mnemonic: Mnemonic,
        operands: &[Operand],
        inst: Result<Instruction, Error>,
    ) -> Result<Instruction, Error> {
        match self.cpu {
            Some((cpu, select)) => select(cpu, mnemonic, operands),
            None => inst,
        }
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

    pub(super) fn assembly_error(&self) -> Option<Error> {
        match self.nodes.last() {
            Some(Node::Error(BlockErrorKind::Encode(e), _)) => Some(*e),
            _ => None,
        }
    }

    pub fn label(&mut self) -> Label {
        let label = Label::new(self.labels);
        self.labels += 1;
        label
    }

    /// Returns a label bound to the current position.
    pub fn here(&mut self) -> Label {
        let label = self.label();
        self.place(label);
        label
    }

    /// Allocates one label per entry. If you insert code before an entry, place the label before that code to include it in the branch path, or after it to skip it.
    pub fn map_entries(&mut self, entries: &[impl BlockEntry]) -> EntryMap {
        let mut map = EntryMap::with_capacity(entries.len());
        map.extend(
            entries.iter().map(|e| (e.entry().0, self.label())),
            Target::from,
        );
        map.index();
        map
    }

    /// Redirects a direct branch to the label at its original target address. If several entries match, encoding fails with [`BlockErrorKind::AmbiguousTarget`]. Data references keep their original addresses.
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

    /// Updates direct branches between entries and returns their labels in input order.
    pub fn from_entries(entries: &[impl BlockEntry]) -> (Self, Vec<Label>) {
        let mut block = Self::new();
        let labels = block.extend_from_slice(entries);
        (block, labels)
    }

    /// Collects the entries before calling [`Self::extend_from_slice`], so forward branches can refer to later entries in the same iterator.
    pub fn extend_entries<E: BlockEntry>(
        &mut self,
        entries: impl IntoIterator<Item = E>,
    ) -> Vec<Label> {
        let entries: Vec<_> = entries.into_iter().collect();
        self.extend_from_slice(&entries)
    }

    /// Imports branches within this slice without returning a label for every instruction.
    pub fn push_entries(&mut self, entries: &[impl BlockEntry]) -> &mut Self {
        let Some(bindings) = crate::label::bindings(
            entries,
            |e| e.entry().0,
            |e| e.entry().1.instruction().branch_target(),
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

    /// Only direct branches between entries in this call are updated. For branches between separate groups, create one map with [`Self::map_entries`] and pass it to [`Self::push_mapped`] for each group.
    pub fn extend_from_slice(&mut self, entries: &[impl BlockEntry]) -> Vec<Label> {
        self.reserve_assembly(2 * entries.len(), entries.len());
        if let Some(find) = crate::label::ordered(entries, |e| e.entry().0) {
            let labels: Vec<_> = entries.iter().map(|_| self.label()).collect();
            for (entry, &label) in entries.iter().zip(&labels) {
                let input = entry.entry().1;
                let target = input
                    .instruction()
                    .branch_target()
                    .and_then(&find)
                    .map(|pos| labels[pos].into());
                self.place(label).add(input, target, false);
            }
            return labels;
        }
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

    pub(super) fn fixed(&mut self, bytes: &[u8], code: bool) -> &mut Self {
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

    /// A conditional branch supplied as an [`Instruction`] can expand if its target is out of range. For example, `b.eq` can become a `b.ne` that skips an unconditional `b`.
    /// For a [`Record`], the new displacement must fit the original field.
    pub fn push(&mut self, input: impl BlockInput) -> &mut Self {
        self.add(input, None, false)
    }

    /// Binds an explicit PC-relative operand. ADRP selects the page of the resolved address.
    pub fn push_target(&mut self, input: impl BlockInput, target: impl Into<Target>) -> &mut Self {
        self.add(input, Some(target.into()), false)
    }

    /// Requires the selected encoding even if a longer branch sequence could reach the target.
    pub fn push_exact(&mut self, instruction: Instruction) -> &mut Self {
        self.add(instruction, None, true)
    }

    pub fn push_exact_target(
        &mut self,
        instruction: Instruction,
        target: impl Into<Target>,
    ) -> &mut Self {
        self.add(instruction, Some(target.into()), true)
    }

    #[doc(hidden)]
    pub fn prepared(
        &mut self,
        inst: Result<Instruction, Error>,
        target: Option<(Target, bool)>,
    ) -> &mut Self {
        match inst {
            Ok(i) => match target {
                None => self.push(i),
                Some((t, false)) => self.push_target(i, t),
                Some((t, true)) => self.push_lo12(i, t),
            },
            Err(e) => {
                self.nodes.push(Node::Error(
                    BlockErrorKind::Encode(e),
                    target.map(|(t, _)| t),
                ));
                self
            }
        }
    }

    /// Selects an encoding from the operands. [`Self::encode`] reports any selection or layout error.
    pub fn emit(&mut self, mnemonic: Mnemonic, operands: &[Operand]) -> &mut Self {
        self.prepared(self.assemble(mnemonic, operands), None)
    }

    /// Include the PC-relative operand in `operands`. Its value is replaced with the address of `target` during layout.
    pub fn emit_target(
        &mut self,
        mnemonic: Mnemonic,
        operands: &[Operand],
        target: impl Into<Target>,
    ) -> &mut Self {
        let target = target.into();
        self.prepared(self.assemble(mnemonic, operands), Some((target, false)))
    }

    /// Uses the low 12 bits of `target` for the page offset in `operands`. Use the same label for the corresponding `ADRP`.
    pub fn emit_lo12(
        &mut self,
        mnemonic: Mnemonic,
        operands: &[Operand],
        target: impl Into<Target>,
    ) -> &mut Self {
        let target = target.into();
        let inst = match *operands {
            [dst, src, Operand::Immediate(_)] => {
                self.assemble(mnemonic, &[dst, src, Operand::Immediate(0)])
            }
            [dst, src, Operand::ShiftedImmediate(imm)] => {
                self.assemble(mnemonic, &[dst, src, imm.kind.operand(0, imm.shift.get())])
            }
            [reg, Operand::Memory(mut mem)] if matches!(mem.offset, Offset::Immediate(_)) => {
                mem.offset = Offset::from(0);
                self.assemble(mnemonic, &[reg, mem.into()])
            }
            _ => self.assemble(mnemonic, operands),
        };
        self.prepared(inst, Some((target, true)))
    }

    /// Appends a direct branch with a single target operand.
    pub fn branch(&mut self, mnemonic: Mnemonic, target: impl Into<Target>) -> &mut Self {
        let target = target.into();
        let inst = self.assemble(mnemonic, &[Operand::Address(0)]);
        if matches!(inst, Ok(i) if i.branch_target().is_none()) {
            return self.prepared(Err(Error::Operand), Some((target, false)));
        }
        self.prepared(inst, Some((target, false)))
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
        placed: &[Placed],
        wide: &[Option<Long>],
        out: &mut Vec<u8>,
    ) -> Result<(), BlockError> {
        let start = out.len();
        let layout = &placed[block].1;
        out.reserve(layout.len);
        for (i, node) in self.nodes.iter().enumerate() {
            match node {
                Node::Fixed { data, .. } => out.extend_from_slice(&self.data[data.clone()]),
                Node::Align(n) => {
                    let ip = layout.ip.wrapping_add((out.len() - start) as u64);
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
                    let ip = layout.ip.wrapping_add((out.len() - start) as u64);
                    let result = address(placed, block, *target).and_then(|a| {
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

    pub fn encode_into(&self, ip: u64, output: &mut Vec<u8>) -> Result<BlockLayout, BlockError> {
        let mut placed = [(Vec::new(), self.layout(0, ip, &[])?)];
        match self.write(0, &placed, &[], output) {
            Ok(()) => {}
            Err(e) if self.relaxable && e.may_move() => {
                let mut wide = [Vec::new()];
                settle(&[(self, ip)], &mut placed, &mut wide)?;
                self.write(0, &placed, &wide[0], output)?;
            }
            Err(e) => return Err(e),
        }
        let [(_, layout)] = placed;
        Ok(layout)
    }
}

fn address(placed: &[Placed], block: usize, target: Target) -> Result<u64, BlockErrorKind> {
    target.resolve(block, Ok, |b, l, n| {
        placed
            .get(b)
            .and_then(|(_, layout)| layout.label_ip(l))
            .map(|a| a.wrapping_add_signed(n))
            .ok_or(BlockErrorKind::UnboundLabel(l))
    })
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

fn settle(
    blocks: &[(&Block<'_>, u64)],
    placed: &mut [Placed],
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
                            && let Ok(dest) = address(placed, b, *target)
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
            placed[i].1 = b.layout(i, ip, &wide[i])?;
        }
    }
}

pub fn encode_blocks(
    blocks: &[(&Block<'_>, u64)],
) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let mut placed = Vec::with_capacity(blocks.len());
    for (i, &(b, ip)) in blocks.iter().enumerate() {
        placed.push((Vec::new(), b.layout(i, ip, &[])?));
    }
    let emit = |placed: &mut [Placed], wide: &[Vec<Option<Long>>]| {
        for (i, &(b, _)) in blocks.iter().enumerate() {
            let mut out = core::mem::take(&mut placed[i].0);
            out.clear();
            b.write(i, placed, wide.get(i).map_or(&[], Vec::as_slice), &mut out)?;
            placed[i].0 = out;
        }
        Ok::<_, BlockError>(())
    };
    match emit(&mut placed, &[]) {
        Ok(()) => {}
        Err(e) if e.may_move() && blocks.iter().any(|(b, _)| b.relaxable) => {
            let mut wide = vec![Vec::new(); blocks.len()];
            settle(blocks, &mut placed, &mut wide)?;
            emit(&mut placed, &wide)?
        }
        Err(e) => return Err(e),
    }
    Ok(placed)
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
