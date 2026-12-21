use alloc::{vec, vec::Vec};
use core::{fmt, ops::Range};

use super::{
    Assembly, AssemblyTarget, Code, Condition, Decoded, Encoded, Error, Instruction, Isa, ItSlot,
    ItState, Mnemonic, Operand, alias, encode,
};
pub use crate::label::{Label, Target};

/// The same source byte address can have both an Arm and a Thumb entry.
pub type DecodedMap = crate::label::DecodedMap<(Isa, u32)>;

/// An instruction, optionally with its original encoding and placement.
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

/// An entry at its original byte address, before any change in layout.
pub trait BlockEntry {
    type Input: BlockInput;
    fn entry(&self) -> (u32, &Self::Input);
}

impl BlockEntry for (u32, Instruction) {
    type Input = Instruction;
    fn entry(&self) -> (u32, &Instruction) {
        (self.0, &self.1)
    }
}

impl BlockEntry for Decoded {
    type Input = Self;
    fn entry(&self) -> (u32, &Self) {
        (self.ip(), self)
    }
}

impl<T: BlockEntry + ?Sized> BlockEntry for &T {
    type Input = T::Input;
    fn entry(&self) -> (u32, &Self::Input) {
        (*self).entry()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockErrorKind {
    Encode(Error),
    InvalidAlignment(u32),
    UnboundLabel(Label),
    DuplicateLabel(Label),
    AmbiguousTarget(Isa, u32),
    InstructionSet,
    ItState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockError {
    pub block: usize,
    pub ip: u32,
    pub target: Option<Target>,
    pub kind: BlockErrorKind,
    pub source: Option<crate::SourceSpan>,
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(source) = self.source {
            write!(f, "{source}: ")?;
        }
        write!(f, "block {} at {:#x}: ", self.block, self.ip)?;
        match self.kind {
            BlockErrorKind::Encode(e) => fmt::Display::fmt(&e, f),
            BlockErrorKind::InvalidAlignment(n) => write!(f, "alignment {n} is not a power of two"),
            BlockErrorKind::UnboundLabel(l) => write!(f, "unbound label {}", l.0),
            BlockErrorKind::DuplicateLabel(l) => write!(f, "duplicate label {}", l.0),
            BlockErrorKind::AmbiguousTarget(isa, ip) => {
                write!(f, "ambiguous {isa:?} target {ip:#x}")
            }
            BlockErrorKind::InstructionSet => f.write_str("incompatible instruction set"),
            BlockErrorKind::ItState => f.write_str("incompatible IT state"),
        }
    }
}

impl core::error::Error for BlockError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockLayout {
    ip: u32,
    len: usize,
    labels: Vec<Option<usize>>,
    entry: ItState,
    exit: ItState,
}

impl BlockLayout {
    pub const fn base_ip(&self) -> u32 {
        self.ip
    }
    pub const fn len(&self) -> usize {
        self.len
    }
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub const fn entry_state(&self) -> ItState {
        self.entry
    }
    /// ITSTATE for the next sequential instruction after the block.
    pub const fn it_state(&self) -> ItState {
        self.exit
    }
    pub fn label_offsets(&self) -> &[Option<usize>] {
        &self.labels
    }
    pub fn label_offset(&self, label: Label) -> Option<usize> {
        self.labels.get(label.0 as usize).copied().flatten()
    }
    pub fn label_ip(&self, label: Label) -> Option<u32> {
        self.label_offset(label)
            .map(|n| self.ip.wrapping_add(n as u32))
    }
}

#[derive(Clone, Copy)]
enum Input {
    Original(Decoded),
    Raw(Decoded),
    Exact(Instruction),
    Flexible(Instruction, Option<super::ThumbWidth>),
    Offset(Instruction),
}

impl Input {
    fn inst(&self) -> &Instruction {
        match self {
            Self::Original(r) | Self::Raw(r) => r.instruction(),
            Self::Exact(i) | Self::Flexible(i, _) | Self::Offset(i) => i,
        }
    }

    fn select(
        isa: Isa,
        slot: ItSlot,
        request: Assembly,
        ops: &[Operand],
        bound: bool,
        filter: Option<&mut alias::Filter<'_>>,
    ) -> Result<Self, Error> {
        let address = bound || ops.iter().any(|op| matches!(op, Operand::Address(_)));
        // With PC as the origin, numeric [PC, #imm] and ADD/SUB PC keep the
        // requested displacement. Address operands are placed by the layout.
        alias::select(isa, slot, request, ops, 0, filter, |inst| {
            if !address && let Some(rule) = inst.code.relative() {
                rule.encode(0, inst.target)?;
                return Ok(Self::Offset(inst));
            }
            Ok(Self::Flexible(inst, request.width))
        })
    }

    fn write(
        self,
        ip: u32,
        size: usize,
        destination: Option<(u32, Option<Isa>)>,
        out: &mut Vec<u8>,
    ) -> Result<(), BlockErrorKind> {
        use BlockErrorKind::{Encode, InstructionSet};
        let mut inst = *self.inst();
        if let Some((address, isa)) = destination {
            let expected = inst.branch_isa();
            inst.target = address;
            if let Some(expected) = expected {
                let isa = isa.unwrap_or(expected);
                if !address.is_multiple_of(isa.alignment()) {
                    return Err(Encode(Error::Alignment));
                }
                if inst.adr_pc() {
                    inst.target |= u32::from(isa == Isa::T32);
                } else if isa != expected {
                    if !matches!(self, Self::Flexible(..)) || inst.mnemonic() != Mnemonic::BL {
                        return Err(InstructionSet);
                    }
                    return inst.exchange(ip, out).map_err(Encode);
                }
            }
        }
        if inst.bx_pc() && !matches!(self, Self::Raw(_)) {
            let dest = inst.branch_at(ip).ok_or(Encode(Error::Alignment))?;
            if destination.is_some() && inst.target != dest {
                return Err(Encode(Error::Displacement));
            }
        }
        let bytes = match self {
            Self::Raw(r) => {
                out.extend_from_slice(r.bytes());
                return Ok(());
            }
            Self::Original(r) => r.rebuild(&inst, ip),
            Self::Exact(_) => encode(&inst, ip),
            Self::Flexible(..) => inst.relaxed(ip, size, out),
            Self::Offset(_) => {
                let pc = inst.code.relative().unwrap().base(inst.code.isa().pc(ip));
                inst.target = pc.wrapping_add(inst.target);
                encode(&inst, ip)
            }
        }
        .map_err(Encode)?;
        out.extend_from_slice(bytes.bytes());
        Ok(())
    }
}

#[derive(Clone)]
enum Node {
    Data(Range<usize>),
    Place(Label),
    Align(u32),
    Instruction(Input, Option<Target>),
    Error(BlockErrorKind, Option<Target>),
}

/// One instruction stream. Interworking transfers can reference other blocks.
#[derive(Clone)]
pub struct Block {
    isa: Isa,
    entry: ItState,
    state: ItState,
    aligned_in_it: bool,
    alternatives: Vec<(usize, Node)>,
    nodes: Vec<Node>,
    labels: u32,
    data: Vec<u8>,
    sources: crate::text::SourceMap,
}

impl Block {
    pub fn new(isa: Isa) -> Self {
        Self {
            isa,
            entry: ItState::default(),
            state: ItState::default(),
            aligned_in_it: false,
            alternatives: Vec::new(),
            nodes: Vec::new(),
            labels: 0,
            data: Vec::new(),
            sources: Default::default(),
        }
    }

    pub(crate) fn text_locations(&mut self) -> (usize, &mut crate::text::SourceMap) {
        (self.nodes.len(), &mut self.sources)
    }

    /// Starts a Thumb fragment with the supplied entry ITSTATE.
    pub fn thumb(state: ItState) -> Self {
        Self {
            entry: state,
            state,
            ..Self::new(Isa::T32)
        }
    }

    pub fn clear(&mut self) {
        self.state = self.entry;
        self.aligned_in_it = false;
        self.alternatives.clear();
        self.nodes.clear();
        self.data.clear();
        self.sources.clear();
        self.labels = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.iter().all(|n| matches!(n, Node::Place(_)))
    }

    /// Appends assembly in the current ISA and IT state. Labels are local to this source.
    pub fn append_text(&mut self, source: &str) -> Result<&mut Self, super::text::ParseError> {
        let (nodes, data, alternatives) =
            (self.nodes.len(), self.data.len(), self.alternatives.len());
        let (labels, state, aligned) = (self.labels, self.state, self.aligned_in_it);
        if let Err(error) = super::text::append(self, self.isa, source) {
            self.nodes.truncate(nodes);
            self.data.truncate(data);
            self.alternatives.truncate(alternatives);
            self.labels = labels;
            self.state = state;
            self.aligned_in_it = aligned;
            return Err(error);
        }
        Ok(self)
    }

    pub(super) fn assembly_error(&self) -> bool {
        matches!(self.nodes.last(), Some(Node::Error(..)))
    }

    pub(super) fn raw_thumb(&mut self, word: u32, len: usize) -> crate::text::Result<()> {
        let bits = if len == 4 { word.rotate_left(16) } else { word };
        let bytes = bits.to_le_bytes();
        let mut decoder = super::Decoder::thumb(&bytes[..len], 0, self.state);
        let record = decoder
            .decode_record()
            .map_err(|_| "invalid Thumb instruction word")?;
        if len != decoder.position() || len == 2 && word > u16::MAX.into() {
            return Err("incorrect Thumb width");
        }
        self.append(Input::Raw(record), None);
        Ok(())
    }

    pub fn label(&mut self) -> Label {
        let label = Label(self.labels);
        self.labels += 1;
        label
    }

    pub fn place(&mut self, label: Label) -> &mut Self {
        self.nodes.push(Node::Place(label));
        self
    }

    pub fn bytes(&mut self, data: &[u8]) -> &mut Self {
        if !data.is_empty() {
            let start = self.data.len();
            self.data.extend_from_slice(data);
            self.nodes.push(Node::Data(start..self.data.len()));
        }
        self
    }

    /// Aligns the next byte. Each inserted Thumb NOP consumes one IT slot.
    pub fn align(&mut self, n: u32) -> &mut Self {
        if !n.is_power_of_two() {
            return self.error(BlockErrorKind::InvalidAlignment(n), None);
        }
        if n > 1 {
            self.aligned_in_it = self.state.slot() != ItSlot::Outside;
            self.nodes.push(Node::Align(n));
        }
        self
    }

    fn error(&mut self, kind: BlockErrorKind, target: Option<Target>) -> &mut Self {
        self.nodes.push(Node::Error(kind, target));
        self
    }

    #[doc(hidden)]
    pub fn operand_error(&mut self) -> &mut Self {
        self.error(BlockErrorKind::Encode(Error::Operand), None)
    }

    fn append(&mut self, input: Input, target: Option<Target>) -> &mut Self {
        let inst = input.inst();
        if self.isa != inst.code.isa() {
            return self.error(BlockErrorKind::InstructionSet, target);
        }
        if target.is_some() && inst.code.relative().is_none() && !inst.bx_pc() {
            return self.error(BlockErrorKind::Encode(Error::Operand), target);
        }
        self.state = self.state.after(Some(inst.code), inst.fields);
        if self.state.slot() == ItSlot::Outside {
            self.aligned_in_it = false;
        }
        self.nodes.push(Node::Instruction(input, target));
        self
    }

    fn add(&mut self, input: impl BlockInput, target: Option<Target>) -> &mut Self {
        let item = match input.record() {
            Some(r) => Input::Original(*r),
            None => Input::Flexible(*input.instruction(), None),
        };
        let target = target.or_else(|| {
            input
                .record()
                .filter(|r| r.instruction().bx_pc())
                .and_then(Decoded::branch_target)
                .map(|ip| Target::Address(ip.into()))
        });
        self.append(item, target)
    }

    /// Semantic inputs can relax; records retain their original encoding.
    pub fn push(&mut self, input: impl BlockInput) -> &mut Self {
        self.add(input, None)
    }
    /// Binds a byte address. A code label supplies the destination ISA for BL and ADR PC.
    pub fn push_target(&mut self, input: impl BlockInput, target: impl Into<Target>) -> &mut Self {
        self.add(input, Some(target.into()))
    }
    pub fn push_exact(&mut self, inst: Instruction) -> &mut Self {
        self.append(Input::Exact(inst), None)
    }
    pub fn push_exact_target(&mut self, inst: Instruction, target: impl Into<Target>) -> &mut Self {
        self.append(Input::Exact(inst), Some(target.into()))
    }

    fn assembled(
        &mut self,
        mut request: Assembly,
        ops: &[Operand],
        target: Option<Target>,
        mut filter: Option<&mut alias::Filter<'_>>,
    ) -> &mut Self {
        // Immediate BLX in Arm state has no condition field. The guard skips
        // the call by branching to its own architectural PC.
        let guard = if self.isa == Isa::A32
            && request.mnemonic == Mnemonic::BLX
            && matches!(ops, [Operand::Address(_)])
            && let Some(c) = request
                .condition
                .filter(|c| !matches!(c, Condition::Al | Condition::Nv))
        {
            request.condition = None;
            Some(skip(Code::B_A1, c, 0))
        } else {
            None
        };
        let input = match Input::select(
            self.isa,
            self.state.slot(),
            request,
            ops,
            target.is_some(),
            filter.as_deref_mut(),
        ) {
            Ok(input) => input,
            Err(e) => return self.error(BlockErrorKind::Encode(e), target),
        };
        if let Some(guard) = guard {
            self.append(Input::Offset(guard), None);
        }
        if self.aligned_in_it {
            // Padding may consume any of the remaining IT slots. Keep only
            // encodings of the requested operation with its original condition.
            let request = Assembly {
                condition: input.inst().condition(),
                ..request
            };
            let mut state = self.state;
            while state.slot() != ItSlot::Outside {
                state = state.advance();
                if state.slot() != self.state.slot()
                    && let Ok(candidate) = Input::select(
                        self.isa,
                        state.slot(),
                        request,
                        ops,
                        target.is_some(),
                        filter.as_deref_mut(),
                    )
                {
                    self.alternatives
                        .push((self.nodes.len(), Node::Instruction(candidate, target)));
                }
            }
        }
        self.append(input, target)
    }

    /// Selects an encoding in the current logical IT slot. Alignment can change
    /// the encoding, but not the requested operation or its execution condition.
    pub fn emit(&mut self, mnemonic: impl AssemblyTarget, operands: &[Operand]) -> &mut Self {
        mnemonic.select(|request, filter| self.assembled(request, operands, None, filter))
    }

    /// Binds the address operand of a complete assembly request.
    pub fn emit_target(
        &mut self,
        mnemonic: impl AssemblyTarget,
        operands: &[Operand],
        target: impl Into<Target>,
    ) -> &mut Self {
        mnemonic.select(|request, filter| {
            self.assembled(request, operands, Some(target.into()), filter)
        })
    }

    /// Appends a direct branch or call with a single address operand.
    pub fn branch(
        &mut self,
        mnemonic: impl AssemblyTarget,
        target: impl Into<Target>,
    ) -> &mut Self {
        let target = Some(target.into());
        mnemonic.select(|request, filter| {
            if !matches!(request.mnemonic, Mnemonic::B | Mnemonic::BL | Mnemonic::BLX) {
                return self.error(BlockErrorKind::Encode(Error::Operand), target);
            }
            self.assembled(request, &[Operand::Address(0)], target, filter)
        })
    }

    fn mapped(&mut self, map: &DecodedMap, ip: Option<u32>, input: impl BlockInput) -> &mut Self {
        let inst = input.instruction();
        let dest = match ip {
            Some(ip) => inst.branch_at(ip),
            None => inst.branch_target(),
        };
        if let Some(addr) = dest {
            let isa = inst.branch_isa().unwrap();
            let mut matches = map.targets((isa, addr));
            if let Some(target) = matches.next() {
                if matches.next().is_some() {
                    return self.error(
                        BlockErrorKind::AmbiguousTarget(isa, addr),
                        Some(Target::Address(addr.into())),
                    );
                }
                return self.push_target(input, target);
            }
            if inst.bx_pc() {
                return self.push_target(input, Target::Address(addr.into()));
            }
        }
        self.push(input)
    }

    pub fn push_mapped(&mut self, map: &DecodedMap, input: impl BlockInput) -> &mut Self {
        self.mapped(map, input.record().map(Decoded::ip), input)
    }

    fn index(
        &mut self,
        map: &mut DecodedMap,
        entries: &[impl BlockEntry],
        target: impl Fn(Label) -> Target,
    ) {
        self.nodes.reserve(entries.len() * 2);
        map.extend(
            entries.iter().map(|e| {
                let (ip, input) = e.entry();
                ((input.instruction().code.isa(), ip), self.label())
            }),
            target,
        );
    }

    /// Allocates labels for splicing code into an imported instruction stream.
    pub fn map_decoded(&mut self, entries: &[impl BlockEntry]) -> DecodedMap {
        let mut map = DecodedMap::with_capacity(entries.len());
        self.index(&mut map, entries, Target::from);
        map.index();
        map
    }

    fn import(&mut self, map: &DecodedMap, entries: &[impl BlockEntry], labels: &[Label]) {
        for (e, &label) in entries.iter().zip(labels) {
            let (ip, input) = e.entry();
            self.place(label).mapped(map, Some(ip), input);
        }
    }

    pub fn extend_decoded_slice(&mut self, entries: &[impl BlockEntry]) -> Vec<Label> {
        let map = self.map_decoded(entries);
        self.import(&map, entries, map.labels());
        map.into_labels()
    }

    pub fn extend_decoded<E: BlockEntry>(
        &mut self,
        entries: impl IntoIterator<Item = E>,
    ) -> Vec<Label> {
        self.extend_decoded_slice(&entries.into_iter().collect::<Vec<_>>())
    }

    fn start(entries: &[impl BlockEntry]) -> Self {
        let Some(entry) = entries.first() else {
            return Self::new(Isa::A32);
        };
        let (_, first) = entry.entry();
        if first.instruction().code.isa() == Isa::A32 {
            return Self::new(Isa::A32);
        }
        if let Some(record) = first.record() {
            return Self::thumb(record.it_state());
        }
        let mut block = Self::new(Isa::T32);
        if first.instruction().slot == ItSlot::Outside {
            return block;
        }
        if let Some(state) =
            ItState::recover(entries.iter().map(|e| e.entry().1.instruction().slot))
        {
            return Self::thumb(state);
        }
        block.error(BlockErrorKind::ItState, None);
        block
    }

    /// Infers the entry state from a record or from the remaining IT slots.
    /// For a semantic fragment ending before the last slot, use [`Self::thumb`]
    /// and [`Self::extend_decoded_slice`] with the known entry state.
    pub fn from_decoded(entries: &[impl BlockEntry]) -> (Self, Vec<Label>) {
        let mut block = Self::start(entries);
        let labels = block.extend_decoded_slice(entries);
        (block, labels)
    }

    pub fn encode(&self, ip: u32) -> Result<(Vec<u8>, BlockLayout), BlockError> {
        let mut bytes = Vec::new();
        let layout = self.encode_into(ip, &mut bytes)?;
        Ok((bytes, layout))
    }

    pub fn encode_into(&self, ip: u32, output: &mut Vec<u8>) -> Result<BlockLayout, BlockError> {
        let mut plan = Plan::new(self, ip);
        settle(core::slice::from_mut(&mut plan))?;
        let start = output.len();
        if let Err(error) = plan.write(0, core::slice::from_ref(&plan), output) {
            output.truncate(start);
            return Err(error);
        }
        Ok(plan.layout)
    }
}

impl Isa {
    fn alignment(self) -> u32 {
        match self {
            Self::A32 => 4,
            Self::T32 => 2,
        }
    }
}

struct Plan<'a> {
    block: &'a Block,
    steps: Vec<(&'a Node, usize)>,
    layout: BlockLayout,
    it: Vec<Range<usize>>,
}

impl<'a> Plan<'a> {
    fn new(block: &'a Block, ip: u32) -> Self {
        let layout = BlockLayout {
            ip,
            len: 0,
            labels: vec![None; block.labels as usize],
            entry: block.entry,
            exit: block.entry,
        };
        Self {
            block,
            steps: block.nodes.iter().map(|node| (node, 0)).collect(),
            layout,
            it: Vec::new(),
        }
    }

    fn measure(&mut self, index: usize) -> Result<(), BlockError> {
        let layout = &mut self.layout;
        layout.labels.fill(None);
        self.it.clear();
        let mut state = layout.entry;
        let mut len = 0;
        let mut alternatives = self.block.alternatives.iter().peekable();
        for (i, (node, size)) in self.steps.iter_mut().enumerate() {
            if alternatives.peek().is_some_and(|(at, _)| *at == i) {
                let mut selected = &self.block.nodes[i];
                while let Some((_, candidate)) = alternatives.next_if(|(at, _)| *at == i) {
                    if let Node::Instruction(input, _) = candidate
                        && input.inst().slot == state.slot()
                    {
                        selected = candidate;
                    }
                }
                if !core::ptr::eq(*node, selected) {
                    *size = 0;
                    *node = selected;
                }
            }
            let ip = layout.ip.wrapping_add(len as u32);
            let err = |kind, target| BlockError {
                block: index,
                ip,
                target,
                kind,
                source: self.block.sources.get(i),
            };
            match **node {
                Node::Error(kind, target) => return Err(err(kind, target)),
                Node::Place(label) => {
                    let slot = layout
                        .labels
                        .get_mut(label.0 as usize)
                        .ok_or_else(|| err(BlockErrorKind::UnboundLabel(label), None))?;
                    if slot.replace(len).is_some() {
                        return Err(err(BlockErrorKind::DuplicateLabel(label), None));
                    }
                }
                Node::Data(ref r) => *size = r.len(),
                Node::Align(n) => {
                    *size = (ip.wrapping_neg() & (n - 1)) as usize;
                    for at in (len + *size % 2..len + *size).step_by(2) {
                        if state.slot() == ItSlot::Outside {
                            break;
                        }
                        self.it.push(at..at + 2);
                        state = state.advance();
                    }
                }
                Node::Instruction(input, _) => {
                    let inst = input.inst();
                    if *size == 0 {
                        *size = inst.code.byte_len();
                    }
                    if state.slot() != ItSlot::Outside {
                        self.it.push(len..len + *size);
                    }
                    state = state.after(Some(inst.code), inst.fields);
                }
            }
            len += *size;
        }
        layout.len = len;
        layout.exit = state;
        Ok(())
    }

    fn destination(
        plans: &[Self],
        block: usize,
        target: Target,
    ) -> Result<(u32, Option<usize>), BlockErrorKind> {
        let (b, label, delta) = match target {
            Target::Address(address) => {
                return Ok((
                    address
                        .try_into()
                        .map_err(|_| BlockErrorKind::Encode(Error::Displacement))?,
                    None,
                ));
            }
            Target::Label(l, n) => (block, l, n),
            Target::Block(i, l, n) => (i, l, n),
        };
        let addr = plans
            .get(b)
            .and_then(|p| p.layout.label_ip(label))
            .ok_or(BlockErrorKind::UnboundLabel(label))?;
        Ok((addr.wrapping_add(delta as u32), Some(b)))
    }

    fn in_it(&self, ip: u32) -> bool {
        let n = ip.wrapping_sub(self.layout.ip) as usize;
        if n == self.layout.len {
            return self.layout.exit.slot() != ItSlot::Outside;
        }
        let i = self.it.partition_point(|r| r.end <= n);
        self.it.get(i).is_some_and(|r| r.contains(&n))
    }

    fn write(&self, index: usize, plans: &[Self], out: &mut Vec<u8>) -> Result<(), BlockError> {
        let start = out.len();
        let mut state = self.layout.entry;
        out.reserve(self.layout.len);
        for (i, &(node, size)) in self.steps.iter().enumerate() {
            let ip = self.layout.ip.wrapping_add((out.len() - start) as u32);
            let err = |kind, target| BlockError {
                block: index,
                ip,
                target,
                kind,
                source: self.block.sources.get(i),
            };
            match *node {
                Node::Error(..) => unreachable!(),
                Node::Place(_) => {}
                Node::Data(ref r) => out.extend_from_slice(&self.block.data[r.clone()]),
                Node::Align(_) => {
                    let code = match self.block.isa {
                        Isa::A32 => Code::NOP_A1,
                        Isa::T32 => Code::NOP_T1,
                    };
                    let inst = Instruction::new(code, state.slot(), None, &[]).unwrap();
                    let padding = encode(&inst, ip).unwrap();
                    let nop = padding.bytes();
                    out.resize(out.len() + size % nop.len(), 0);
                    for _ in 0..size / nop.len() {
                        out.extend_from_slice(nop);
                        state = state.advance();
                    }
                }
                Node::Instruction(input, target) => {
                    let inst = input.inst();
                    let error = |kind| err(kind, target);
                    if !ip.is_multiple_of(self.block.isa.alignment()) {
                        return Err(error(BlockErrorKind::Encode(Error::Alignment)));
                    }
                    if inst.slot != state.slot() || !state.valid() {
                        return Err(error(BlockErrorKind::ItState));
                    }
                    state = state.after(Some(inst.code), inst.fields);
                    let destination = if let Some(target) = target {
                        let (addr, b) = Self::destination(plans, index, target).map_err(error)?;
                        if b.is_some_and(|b| plans[b].in_it(addr)) && inst.branch_isa().is_some() {
                            return Err(error(BlockErrorKind::ItState));
                        }
                        Some((addr, b.map(|b| plans[b].block.isa)))
                    } else {
                        None
                    };
                    input.write(ip, size, destination, out).map_err(error)?;
                }
            }
        }
        debug_assert_eq!(out.len() - start, self.layout.len);
        Ok(())
    }
}

fn skip(code: Code, c: Condition, target: u32) -> Instruction {
    let inverse = Condition::ALL[c as usize ^ 1];
    Instruction::new(
        code,
        ItSlot::Outside,
        Some(inverse),
        &[Operand::Address(target)],
    )
    .unwrap()
}

impl Instruction {
    fn exchange(self, mut ip: u32, out: &mut Vec<u8>) -> Result<(), Error> {
        let code = if self.code.isa() == Isa::A32 {
            if let Some(c) = self.condition().filter(|&c| c != Condition::Al) {
                out.extend_from_slice(
                    encode(&skip(Code::B_A1, c, ip.wrapping_add(8)), ip)?.bytes(),
                );
                ip = ip.wrapping_add(4);
            }
            Code::BL_I_A2
        } else {
            if matches!(self.slot, ItSlot::Inside(_)) {
                return Err(Error::Condition);
            }
            Code::BL_I_T2
        };
        let call = Self::new(code, self.slot, None, &[Operand::Address(self.target)])?;
        out.extend_from_slice(encode(&call, ip)?.bytes());
        Ok(())
    }

    fn relaxed(self, ip: u32, len: usize, out: &mut Vec<u8>) -> Result<Encoded, Error> {
        if len == self.code.byte_len() {
            match encode(&self, ip) {
                Err(Error::Displacement)
                    if matches!(
                        self.code,
                        Code::ADR_A1 | Code::ADR_A2 | Code::ADR_T2 | Code::ADR_T3
                    ) => {}
                result => return result,
            }
        }
        let target = Operand::Address(self.target);
        let wide =
            |code, ops: &[Operand]| encode(&Self::new(code, self.slot, self.condition(), ops)?, ip);
        match self.code {
            Code::B_T1 | Code::B_T3 if len == 6 => {
                let guard = skip(Code::B_T1, self.condition().unwrap(), ip.wrapping_add(6));
                out.extend_from_slice(encode(&guard, ip)?.bytes());
            }
            Code::CBZ_T1 | Code::CBNZ_T1 => {
                let inv = if self.code == Code::CBZ_T1 {
                    Code::CBNZ_T1
                } else {
                    Code::CBZ_T1
                };
                let guard = wide(
                    inv,
                    &[
                        self.operand(0).unwrap(),
                        Operand::Address(ip.wrapping_add(len as u32)),
                    ],
                )?;
                out.extend_from_slice(guard.bytes());
            }
            Code::B_T1 => return wide(Code::B_T3, &[target]),
            Code::B_T2 => return wide(Code::B_T4, &[target]),
            Code::LDR_L_T1 => return wide(Code::LDR_L_T2, &[self.operand(0).unwrap(), target]),
            Code::ADR_A1 | Code::ADR_A2 | Code::ADR_T1 | Code::ADR_T2 | Code::ADR_T3 => {
                let ops = [self.operand(0).unwrap(), target];
                let (add, sub) = if self.code.isa() == Isa::A32 {
                    (Code::ADR_A1, Code::ADR_A2)
                } else {
                    (Code::ADR_T3, Code::ADR_T2)
                };
                return wide(add, &ops).or_else(|_| wide(sub, &ops));
            }
            _ => unreachable!(),
        }
        let jump = if len == 4 { Code::B_T2 } else { Code::B_T4 };
        encode(
            &Self::new(jump, ItSlot::Outside, None, &[target])?,
            ip.wrapping_add(2),
        )
    }
}

fn settle(plans: &mut [Plan]) -> Result<(), BlockError> {
    for i in 0..plans.len() {
        for (j, node) in plans[i].block.nodes.iter().enumerate() {
            if let Node::Instruction(Input::Flexible(inst, _), Some(Target::Block(b, ..))) = node
                && inst.code == Code::BL_I_A1
                && inst.condition() != Some(Condition::Al)
                && plans.get(*b).is_some_and(|plan| plan.block.isa == Isa::T32)
            {
                plans[i].steps[j].1 = 8;
            }
        }
    }
    loop {
        for (i, p) in plans.iter_mut().enumerate() {
            p.measure(i)?;
        }
        let mut changed = false;
        for i in 0..plans.len() {
            let mut ip = plans[i].layout.ip;
            for j in 0..plans[i].steps.len() {
                let (node, len) = plans[i].steps[j];
                if let Node::Instruction(Input::Flexible(inst, None), target) = *node
                    && let Some((code, next)) = (match (inst.code, len) {
                        (Code::B_T1 | Code::B_T2 | Code::ADR_T1 | Code::LDR_L_T1, 2) => {
                            Some((inst.code, 4))
                        }
                        (Code::B_T1 | Code::B_T3, 4) if inst.slot == ItSlot::Outside => {
                            Some((Code::B_T3, 6))
                        }
                        (Code::CBZ_T1 | Code::CBNZ_T1, 2) if inst.slot == ItSlot::Outside => {
                            Some((inst.code, 4))
                        }
                        (Code::CBZ_T1 | Code::CBNZ_T1, 4) => Some((Code::B_T2, 6)),
                        _ => None,
                    })
                {
                    let dest = if let Some(t) = target {
                        Plan::destination(plans, i, t)
                            .map_err(|kind| BlockError {
                                block: i,
                                ip,
                                target,
                                kind,
                                source: plans[i].block.sources.get(j),
                            })?
                            .0
                    } else {
                        inst.target
                    };
                    let at = ip.wrapping_add((len - code.byte_len()) as u32);
                    if code
                        .relative()
                        .unwrap()
                        .encode(Isa::T32.pc(at), dest)
                        .is_err()
                    {
                        plans[i].steps[j].1 = next;
                        changed = true;
                    }
                }
                ip = ip.wrapping_add(len as u32);
            }
        }
        if !changed {
            return Ok(());
        }
    }
}

pub fn encode_blocks(blocks: &[(&Block, u32)]) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let mut plans: Vec<_> = blocks.iter().map(|&(b, ip)| Plan::new(b, ip)).collect();
    settle(&mut plans)?;
    let bytes = plans
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let mut out = Vec::new();
            p.write(i, &plans, &mut out)?;
            Ok(out)
        })
        .collect::<Result<Vec<_>, BlockError>>()?;
    Ok(bytes
        .into_iter()
        .zip(plans.into_iter().map(|p| p.layout))
        .collect())
}

/// Rebinds unique direct targets across the input streams by ISA and byte address.
/// Data references, including loads into PC, retain their original addresses.
pub fn relocate_blocks<E: BlockEntry>(
    blocks: &[(&[E], u32)],
) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let mut map = DecodedMap::with_capacity(blocks.iter().map(|(entries, _)| entries.len()).sum());
    let mut built: Vec<_> = blocks
        .iter()
        .enumerate()
        .map(|(b, (entries, _))| {
            let mut block = Block::start(entries);
            block.index(&mut map, entries, |l| (b, l).into());
            block
        })
        .collect();
    map.index();
    let mut labels = map.labels();
    for (block, (entries, _)) in built.iter_mut().zip(blocks) {
        let (here, rest) = labels.split_at(entries.len());
        block.import(&map, entries, here);
        labels = rest;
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
    ip: u32,
) -> Result<(Vec<u8>, BlockLayout), BlockError> {
    Block::from_decoded(entries).0.encode(ip)
}

pub fn relocate_into(
    entries: &[impl BlockEntry],
    ip: u32,
    output: &mut Vec<u8>,
) -> Result<BlockLayout, BlockError> {
    Block::from_decoded(entries).0.encode_into(ip, output)
}
