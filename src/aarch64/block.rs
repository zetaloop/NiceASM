use alloc::{vec, vec::Vec};
use core::{fmt, ops::Range};

pub use crate::label::{DecodedMap, Label, Target};

use super::{Decoded, Error, Instruction, Relative, Slot, memory::OffsetForm};

pub trait BlockInput {
    fn instruction(&self) -> &Instruction;
    fn record(&self) -> Option<&Decoded> {
        None
    }
}

impl BlockInput for Instruction {
    fn instruction(&self) -> &Instruction {
        self
    }
}

impl BlockInput for Decoded {
    fn instruction(&self) -> &Instruction {
        self.instruction()
    }
    fn record(&self) -> Option<&Decoded> {
        Some(self)
    }
}

impl<T: BlockInput + ?Sized> BlockInput for &T {
    fn instruction(&self) -> &Instruction {
        (*self).instruction()
    }
    fn record(&self) -> Option<&Decoded> {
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

impl BlockEntry for Decoded {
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
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "block {} at {:#x}: ", self.block, self.ip)?;
        match self.kind {
            BlockErrorKind::Encode(e) => fmt::Display::fmt(&e, f),
            BlockErrorKind::UnboundLabel(l) => write!(f, "unbound label {}", l.0),
            BlockErrorKind::DuplicateLabel(l) => write!(f, "duplicate label {}", l.0),
            BlockErrorKind::AmbiguousTarget(ip) => {
                write!(f, "ambiguous decoded branch target {ip:#x}")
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
enum Field {
    Relative(&'static Relative),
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
            Self::Relative(rule) => rule.encode(word, ip, rule.base(address)),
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
    Word {
        word: u32,
        field: Field,
        target: Target,
    },
    Error(BlockErrorKind, Target),
}

#[derive(Default, Clone)]
pub struct Block {
    data: Vec<u8>,
    nodes: Vec<Node>,
    labels: u32,
}

impl Block {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.data.clear();
        self.nodes.clear();
        self.labels = 0;
    }

    pub fn label(&mut self) -> Label {
        let label = Label(self.labels);
        self.labels += 1;
        label
    }

    pub fn map_decoded(&mut self, entries: &[impl BlockEntry]) -> DecodedMap {
        let mut map = DecodedMap::with_capacity(entries.len());
        map.extend(
            entries.iter().map(|e| (e.entry().0, self.label())),
            Target::from,
        );
        map.index();
        map
    }

    /// Binds direct control transfers to unique source entries; data addresses stay fixed.
    pub fn push_mapped(&mut self, map: &DecodedMap, input: impl BlockInput) -> &mut Self {
        if let Some(ip) = input.instruction().branch_target() {
            let mut targets = map.targets(ip);
            if let Some(target) = targets.next() {
                if targets.next().is_none() {
                    return self.push_target(input, target);
                }
                self.nodes
                    .push(Node::Error(BlockErrorKind::AmbiguousTarget(ip), ip.into()));
                return self;
            }
        }
        self.push(input)
    }

    pub fn from_decoded(entries: &[impl BlockEntry]) -> (Self, Vec<Label>) {
        let mut block = Self::new();
        let map = block.map_decoded(entries);
        for (entry, &label) in entries.iter().zip(map.labels()) {
            block.place(label).push_mapped(&map, entry.entry().1);
        }
        (block, map.into_labels())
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

    pub fn push(&mut self, input: impl BlockInput) -> &mut Self {
        let inst = input.instruction();
        let word = input.record().map_or(inst.fields, Decoded::word);
        if let Some(rule) = inst.code().relative() {
            let target = Target::Address(inst.target);
            self.nodes.push(if rule.base(inst.target) == inst.target {
                Node::Word {
                    word,
                    field: Field::Relative(rule),
                    target,
                }
            } else {
                Node::Error(BlockErrorKind::Encode(Error::Alignment), target)
            });
            return self;
        }
        self.fixed(&word.to_le_bytes(), true)
    }

    /// Binds an explicit PC-relative operand. ADRP selects the page of the resolved address.
    pub fn push_target(&mut self, input: impl BlockInput, target: impl Into<Target>) -> &mut Self {
        let inst = input.instruction();
        let target = target.into();
        self.nodes.push(match inst.code.relative() {
            Some(rule) => Node::Word {
                word: input.record().map_or(inst.fields, Decoded::word),
                field: Field::Relative(rule),
                target,
            },
            None => Node::Error(BlockErrorKind::Encode(Error::Operand), target),
        });
        self
    }

    /// Binds an ADD immediate or an unsigned load/store offset to the low 12 address bits.
    pub fn push_lo12(&mut self, input: impl BlockInput, target: impl Into<Target>) -> &mut Self {
        let inst = input.instruction();
        let target = target.into();
        self.nodes.push(match inst.code.page_field() {
            Some((start, scale, shift_bit)) => Node::Word {
                word: input.record().map_or(inst.fields, Decoded::word) & !shift_bit,
                field: Field::Low12 { start, scale },
                target,
            },
            None => Node::Error(BlockErrorKind::Encode(Error::Operand), target),
        });
        self
    }

    fn layout(&self, block: usize, ip: u64) -> Result<BlockLayout, BlockError> {
        let mut layout = BlockLayout {
            ip,
            len: 0,
            labels: vec![None; self.labels as usize],
        };
        for node in &self.nodes {
            let at = ip.wrapping_add(layout.len as u64);
            let error = |kind, target| BlockError {
                block,
                ip: at,
                target,
                kind,
            };
            if at & 3 != 0 && matches!(node, Node::Fixed { code: true, .. } | Node::Word { .. }) {
                return Err(error(BlockErrorKind::Encode(Error::Alignment), None));
            }
            match node {
                Node::Fixed { data, .. } => layout.len += data.len(),
                Node::Word { .. } => layout.len += 4,
                Node::Error(kind, t) => return Err(error(*kind, Some(*t))),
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
        out: &mut Vec<u8>,
    ) -> Result<(), BlockError> {
        let start = out.len();
        out.reserve(layouts[block].len);
        for node in &self.nodes {
            match node {
                Node::Fixed { data, .. } => out.extend_from_slice(&self.data[data.clone()]),
                Node::Place(_) => {}
                Node::Error(..) => unreachable!(),
                Node::Word {
                    word,
                    field,
                    target,
                } => {
                    let ip = layouts[block].ip.wrapping_add((out.len() - start) as u64);
                    let resolve = |b: usize, l: Label, n: i64| {
                        layouts
                            .get(b)
                            .and_then(|layout| layout.label_ip(l))
                            .map(|addr| addr.wrapping_add_signed(n))
                            .ok_or(BlockErrorKind::UnboundLabel(l))
                    };
                    let address = match *target {
                        Target::Address(n) => Ok(n),
                        Target::Label(l, n) => resolve(block, l, n),
                        Target::Block(b, l, n) => resolve(b, l, n),
                    };
                    match address
                        .and_then(|a| field.apply(*word, ip, a).map_err(BlockErrorKind::Encode))
                    {
                        Ok(word) => out.extend_from_slice(&word.to_le_bytes()),
                        Err(kind) => {
                            out.truncate(start);
                            return Err(BlockError {
                                block,
                                ip,
                                target: Some(*target),
                                kind,
                            });
                        }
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
        let layout = self.layout(0, ip)?;
        self.write(0, core::slice::from_ref(&layout), out)?;
        Ok(layout)
    }
}

pub fn encode_blocks(blocks: &[(&Block, u64)]) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let layouts = blocks
        .iter()
        .enumerate()
        .map(|(i, (b, ip))| b.layout(i, *ip))
        .collect::<Result<Vec<_>, _>>()?;
    let bytes = blocks
        .iter()
        .enumerate()
        .map(|(i, (b, _))| {
            let mut out = Vec::new();
            b.write(i, &layouts, &mut out)?;
            Ok(out)
        })
        .collect::<Result<Vec<_>, BlockError>>()?;
    Ok(bytes.into_iter().zip(layouts).collect())
}

/// Relocates a set of blocks together, rebinding direct branches across their original entries.
pub fn relocate_blocks<E: BlockEntry>(
    blocks: &[(&[E], u64)],
) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let mut map = DecodedMap::with_capacity(blocks.iter().map(|(list, _)| list.len()).sum());
    let mut built: Vec<_> = blocks
        .iter()
        .enumerate()
        .map(|(i, (list, _))| {
            let mut block = Block::new();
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
            b.place(label).push_mapped(&map, entry.entry().1);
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
    Block::from_decoded(entries).0.encode(ip)
}
