use alloc::{borrow::Cow, vec, vec::Vec};
use core::{fmt, ops::Range};

use super::{
    Assembly, Code, Condition, Encoded, Error, Instruction, Isa, ItSlot, ItState, Mnemonic,
    Operand, Record, alias, cpu, encode,
};
pub type Label = crate::label::Label<u32>;
pub type Target = crate::label::Target<u32>;

/// The same source byte address can have both an Arm and a Thumb entry.
pub type EntryMap = crate::label::EntryMap<(Isa, u32), u32>;

crate::macros::block_inputs!(u32);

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
            BlockErrorKind::AmbiguousTarget(isa, ip) => {
                write!(f, "ambiguous {isa:?} target {ip:#x}")
            }
            BlockErrorKind::InstructionSet => f.write_str("incompatible instruction set"),
            BlockErrorKind::ItState => f.write_str("incompatible IT state"),
        }
    }
}

impl core::error::Error for BlockError {}

impl BlockError {
    fn may_move(&self) -> bool {
        matches!(
            self.kind,
            BlockErrorKind::Encode(Error::Displacement | Error::Alignment)
                | BlockErrorKind::ItState
        )
    }
}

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
    pub const fn entry_it_state(&self) -> ItState {
        self.entry
    }
    /// ITSTATE for the next sequential instruction after the block.
    pub const fn exit_it_state(&self) -> ItState {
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
    Original(Record),
    Exact(Instruction),
    Flexible(Instruction, Option<super::ThumbWidth>),
    Offset(Instruction),
}

impl Input {
    fn inst(&self) -> &Instruction {
        match self {
            Self::Original(r) => r.instruction(),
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

    fn exchange(&self, isa: Option<Isa>) -> Result<Option<(Code, usize)>, BlockErrorKind> {
        let inst = self.inst();
        if let Some(isa) = isa
            && !inst.adr_pc()
            && inst.branch_isa().is_some_and(|expected| isa != expected)
        {
            if !matches!(self, Self::Flexible(..)) || inst.mnemonic() != Mnemonic::BL {
                return Err(BlockErrorKind::InstructionSet);
            }
            return Ok(Some(match isa {
                Isa::T32 => (
                    Code::BL_I_A2,
                    if inst.condition() == Some(Condition::Al) {
                        4
                    } else {
                        8
                    },
                ),
                Isa::A32 => (Code::BL_I_T2, 4),
            }));
        }
        Ok(None)
    }

    fn write(
        self,
        ip: u32,
        destination: Option<(u32, Option<Isa>)>,
        exchange: Option<Code>,
        out: &mut [u8],
    ) -> Result<(), Error> {
        let mut inst = *self.inst();
        if let Some((address, isa)) = destination {
            inst.target = address;
            if inst.adr_pc()
                && let Some(state) = isa
            {
                if !address.is_multiple_of(state.alignment()) {
                    return Err(Error::Alignment);
                }
                inst.target |= u32::from(state == Isa::T32);
            }
            if let Some(expected) = inst.branch_isa() {
                let target = inst.branch_target().unwrap_or(address);
                let isa = isa.unwrap_or(expected);
                if !target.is_multiple_of(isa.alignment()) {
                    return Err(Error::Alignment);
                }
                if let Some(code) = exchange {
                    return inst.exchange(code, ip, out);
                }
            }
        }
        if inst.bx_pc() {
            let dest = inst.branch_at(ip).ok_or(Error::Alignment)?;
            if destination.is_some() && inst.target != dest {
                return Err(Error::Displacement);
            }
        }
        let bytes = match self {
            Self::Original(r) => r.rebuild(&inst, ip),
            Self::Exact(_) => encode(&inst, ip),
            Self::Flexible(..) => inst.relaxed(ip, out),
            Self::Offset(_) => {
                let pc = inst.code.relative().unwrap().base(inst.code.isa().pc(ip));
                inst.target = pc.wrapping_add(inst.target);
                encode(&inst, ip)
            }
        }?;
        let start = out.len() - bytes.byte_len();
        out[start..].copy_from_slice(bytes.bytes());
        Ok(())
    }
}

#[derive(Clone)]
struct Fixup {
    offset: usize,
    kind: Step,
}

#[derive(Clone)]
enum Step {
    Raw(super::Encoded, Option<ItState>),
    Code,
    Align(u32),
    Instruction(Input, Option<Target>),
    Error(BlockErrorKind, Option<Target>),
}

impl Step {
    // Only the complete Thumb NOPs in an alignment gap consume IT slots.
    fn advance(&self, state: &mut ItState, len: usize) -> Range<usize> {
        let active = state.slot() != ItSlot::Outside;
        match self {
            Self::Align(_) => {
                let first = len % 2;
                let mut end = first;
                while end < len && state.slot() != ItSlot::Outside {
                    *state = state.advance();
                    end += 2;
                }
                return first..end;
            }
            Self::Raw(_, it) => *state = it.unwrap_or_else(|| state.advance()),
            Self::Instruction(input, _) => {
                let inst = input.inst();
                *state = state.after(Some(inst.code), inst.fields);
            }
            _ => return 0..0,
        }
        0..if active { len } else { 0 }
    }
}

/// Pass an [`Isa`] to start outside an IT block, or an [`ItState`] to resume Thumb code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EntryState {
    A32,
    T32(ItState),
}

impl From<Isa> for EntryState {
    fn from(isa: Isa) -> Self {
        match isa {
            Isa::A32 => Self::A32,
            Isa::T32 => Self::T32(ItState::default()),
        }
    }
}

impl From<ItState> for EntryState {
    fn from(state: ItState) -> Self {
        Self::T32(state)
    }
}

type Select = fn(&mut Block<'_>, &dyn cpu::Target, Assembly, &[Operand], Option<Target>);

/// One instruction stream. Interworking transfers can reference other blocks.
#[derive(Clone)]
pub struct Block<'a> {
    cpu: Option<(&'a (dyn cpu::Target + Sync), Select)>,
    isa: Isa,
    entry: ItState,
    state: ItState,
    aligned_in_it: bool,
    alternatives: Vec<(usize, Step)>,
    fixups: Vec<Fixup>,
    alignment: crate::arm::Alignment,
    labels: u32,
    places: Vec<(usize, usize, Label)>,
    data: Vec<u8>,
    sources: crate::text::SourceMap,
}

impl<'a> Block<'a> {
    pub fn new(entry: impl Into<EntryState>) -> Self {
        let (isa, state) = match entry.into() {
            EntryState::A32 => (Isa::A32, ItState::default()),
            EntryState::T32(state) => (Isa::T32, state),
        };
        Self {
            cpu: None,
            isa,
            entry: state,
            state,
            aligned_in_it: false,
            alternatives: Vec::new(),
            fixups: Vec::new(),
            alignment: Default::default(),
            labels: 0,
            places: Vec::new(),
            data: Vec::new(),
            sources: Default::default(),
        }
    }

    pub fn with_cpu(entry: impl Into<EntryState>, cpu: &'a (dyn cpu::Target + Sync)) -> Self {
        Self {
            cpu: Some((cpu, |block, cpu, request, ops, target| {
                alias::filtered(Some(cpu), |filter| {
                    block.select(request, ops, target, filter);
                });
            })),
            ..Self::new(entry)
        }
    }

    pub(crate) fn text_locations(&mut self) -> (usize, &mut crate::text::SourceMap) {
        (self.alignment.source(self.fixups.len()), &mut self.sources)
    }

    pub const fn isa(&self) -> Isa {
        self.isa
    }

    /// The IT state used to select the next instruction. Alignment can insert NOPs during layout, so use [`BlockLayout::exit_it_state`] when continuing at the final address.
    pub const fn it_state(&self) -> ItState {
        self.state
    }

    pub fn clear(&mut self) {
        self.state = self.entry;
        self.aligned_in_it = false;
        self.alternatives.clear();
        self.fixups.clear();
        self.places.clear();
        self.alignment = Default::default();
        self.data.clear();
        self.sources.clear();
        self.labels = 0;
    }

    /// A block containing only labels is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty() && self.fixups.is_empty()
    }

    /// Appends assembly in the current ISA and IT state. Labels are local to this source.
    pub fn append_text(&mut self, source: &str) -> Result<&mut Self, super::text::ParseError> {
        let places = self.places.len();
        let (fixups, data, alternatives) =
            (self.fixups.len(), self.data.len(), self.alternatives.len());
        let (labels, state, alignment, in_it) =
            (self.labels, self.state, self.alignment, self.aligned_in_it);
        if let Err(error) = super::text::append(self, self.isa, source) {
            self.fixups.truncate(fixups);
            self.places.truncate(places);
            self.data.truncate(data);
            self.alternatives.truncate(alternatives);
            self.labels = labels;
            self.state = state;
            self.alignment = alignment;
            self.aligned_in_it = in_it;
            return Err(error);
        }
        Ok(self)
    }

    pub(super) fn assembly_error(&self) -> Option<Error> {
        let last = self.fixups.last()?;
        match last.kind {
            Step::Error(BlockErrorKind::Encode(e), _) if last.offset == self.data.len() => Some(e),
            _ => None,
        }
    }

    pub(super) fn raw(&mut self, encoding: super::Encoding, word: u32) {
        let it = (encoding == super::Encoding::Narrow
            && super::generated::identify(encoding, word) == Some(Code::IT_T1))
        .then_some(ItState::from_bits(word as u8));
        let raw = Encoded::raw(encoding, word);
        if self.state == ItState::default() && it.is_none() {
            self.fixed(raw.bytes());
            return;
        }
        self.state = it.unwrap_or_else(|| self.state.advance());
        if self.state.slot() == ItSlot::Outside {
            self.aligned_in_it = false;
        }
        self.fixup(Step::Raw(raw, it));
        self.alignment.known = true;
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

    pub fn place(&mut self, label: Label) -> &mut Self {
        self.places
            .push((self.fixups.len(), self.data.len(), label));
        self
    }

    fn fixup(&mut self, kind: Step) {
        self.fixups.push(Fixup {
            offset: self.data.len(),
            kind,
        });
    }

    fn fixed(&mut self, bytes: &[u8]) {
        if self
            .alignment
            .needs_check(self.data.is_empty() && self.fixups.is_empty())
        {
            self.fixup(Step::Code);
        }
        self.data.extend_from_slice(bytes);
    }

    pub fn bytes(&mut self, data: &[u8]) -> &mut Self {
        self.alignment.known &= data.len().is_multiple_of(self.isa.alignment() as usize);
        self.data.extend_from_slice(data);
        self
    }

    /// Aligns the next byte. Each inserted Thumb NOP consumes one IT slot.
    pub fn align(&mut self, alignment: u32) -> &mut Self {
        if !alignment.is_power_of_two() {
            return self.error(BlockErrorKind::InvalidAlignment(alignment), None);
        }
        if alignment > 1 {
            self.aligned_in_it = self.state.slot() != ItSlot::Outside;
            self.fixup(Step::Align(alignment));
            self.alignment.known = alignment >= self.isa.alignment();
        }
        self
    }

    fn error(&mut self, kind: BlockErrorKind, target: Option<Target>) -> &mut Self {
        self.fixup(Step::Error(kind, target));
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
        if inst.code.relative().is_none() && !inst.bx_pc() {
            if target.is_some() {
                return self.error(BlockErrorKind::Encode(Error::Operand), target);
            }
            if self.state == ItState::default()
                && inst.slot == ItSlot::Outside
                && inst.code != Code::IT_T1
            {
                match input {
                    Input::Original(r) => self.fixed(r.bytes()),
                    _ => self.fixed(Encoded::raw(inst.code.form().encoding, inst.fields).bytes()),
                }
                return self;
            }
        }
        self.state = self.state.after(Some(inst.code), inst.fields);
        if self.state.slot() == ItSlot::Outside {
            self.aligned_in_it = false;
        }
        self.fixup(Step::Instruction(input, target));
        self.alignment.known = true;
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
                .and_then(Record::branch_target)
                .map(Target::Address)
        });
        self.append(item, target)
    }

    /// A Thumb branch supplied as an [`Instruction`] can use a wider encoding to reach its target.
    /// For a [`Record`], the new displacement must fit the original field.
    pub fn push(&mut self, input: impl BlockInput) -> &mut Self {
        self.add(input, None)
    }
    /// A block-qualified label supplies the destination ISA for `BL` and `ADR PC`.
    pub fn push_target(&mut self, input: impl BlockInput, target: impl Into<Target>) -> &mut Self {
        self.add(input, Some(target.into()))
    }

    /// Requires the selected encoding even if a wider Thumb instruction could reach the target.
    pub fn push_exact(&mut self, instruction: Instruction) -> &mut Self {
        self.append(Input::Exact(instruction), None)
    }
    pub fn push_exact_target(
        &mut self,
        instruction: Instruction,
        target: impl Into<Target>,
    ) -> &mut Self {
        self.append(Input::Exact(instruction), Some(target.into()))
    }

    fn assembled(
        &mut self,
        request: Assembly,
        ops: &[Operand],
        target: Option<Target>,
    ) -> &mut Self {
        if let Some((cpu, select)) = self.cpu {
            select(self, cpu, request, ops, target);
            self
        } else {
            self.select(request, ops, target, None)
        }
    }

    #[doc(hidden)]
    #[inline]
    pub fn prepared(
        &mut self,
        request: Assembly,
        ops: &mut [Operand],
        target: Option<Target>,
    ) -> &mut Self {
        if request.resolve_address(ops).is_none() {
            return self.operand_error();
        }
        self.assembled(request, ops, target)
    }

    fn select(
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
                        .push((self.fixups.len(), Step::Instruction(candidate, target)));
                }
            }
        }
        self.append(input, target)
    }

    /// If you omit the condition, the current IT slot determines it. Any NOPs inserted for alignment must leave the instruction in a slot with the same condition.
    /// [`Self::encode`] reports any selection or layout error.
    pub fn emit(&mut self, mnemonic: impl Into<Assembly>, operands: &[Operand]) -> &mut Self {
        self.assembled(mnemonic.into(), operands, None)
    }

    /// Include the address operand in `operands`. Its value is replaced with the address of `target` during layout.
    pub fn emit_target(
        &mut self,
        mnemonic: impl Into<Assembly>,
        operands: &[Operand],
        target: impl Into<Target>,
    ) -> &mut Self {
        self.assembled(mnemonic.into(), operands, Some(target.into()))
    }

    /// Appends a direct branch or call with a single address operand.
    pub fn branch(
        &mut self,
        mnemonic: impl Into<Assembly>,
        target: impl Into<Target>,
    ) -> &mut Self {
        let target = Some(target.into());
        let request = mnemonic.into();
        if !matches!(request.mnemonic, Mnemonic::B | Mnemonic::BL | Mnemonic::BLX) {
            return self.error(BlockErrorKind::Encode(Error::Operand), target);
        }
        self.assembled(request, &[Operand::Address(0)], target)
    }

    /// Binds statically known branch targets, resolving `BX PC` at the original instruction address.
    pub fn push_mapped(&mut self, map: &EntryMap, entry: impl BlockEntry) -> &mut Self {
        let (ip, input) = entry.entry();
        let inst = input.instruction();
        if let Some(addr) = inst.branch_at(ip) {
            let isa = inst.branch_isa().unwrap();
            let mut matches = map.targets((isa, addr));
            if let Some(target) = matches.next() {
                if matches.next().is_some() {
                    return self.error(
                        BlockErrorKind::AmbiguousTarget(isa, addr),
                        Some(Target::Address(addr)),
                    );
                }
                return self.push_target(input, target);
            }
            if inst.bx_pc() {
                return self.push_target(input, Target::Address(addr));
            }
        }
        self.push(input)
    }

    fn index(
        &mut self,
        map: &mut EntryMap,
        entries: &[impl BlockEntry],
        target: impl Fn(Label) -> Target,
    ) {
        self.places.reserve(entries.len());
        self.data.reserve(entries.len() * 4);
        map.extend(
            entries.iter().map(|e| {
                let (ip, input) = e.entry();
                ((input.instruction().code.isa(), ip), self.label())
            }),
            target,
        );
    }

    /// Allocates one label per entry. [`Self::push_mapped`] matches both the instruction set and the original byte address.
    pub fn map_entries(&mut self, entries: &[impl BlockEntry]) -> EntryMap {
        let mut map = EntryMap::with_capacity(entries.len());
        self.index(&mut map, entries, Target::from);
        map.index();
        map
    }

    fn import(&mut self, map: &EntryMap, entries: &[impl BlockEntry], labels: &[Label]) {
        for (entry, &label) in entries.iter().zip(labels) {
            self.place(label).push_mapped(map, entry);
        }
    }

    /// Rebinds statically known branch targets within this slice. Use [`Self::extend_from_slice`] to get the entry labels.
    pub fn push_entries(&mut self, entries: &[impl BlockEntry]) -> &mut Self {
        let isa = self.isa;
        let Some(bindings) = crate::label::bindings(
            entries,
            |e| e.entry().0,
            |e| {
                let (ip, input) = e.entry();
                input.instruction().local_branch(ip, isa)
            },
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
            let (ip, input) = entry.entry();
            let inst = input.instruction();
            let target = target.map(Target::from).or_else(|| inst.bx_address(ip));
            self.add(input, target);
        }
        self
    }

    /// Returns labels in input order. To rebind branches across separate calls, share one [`Self::map_entries`] result with [`Self::push_mapped`].
    pub fn extend_from_slice(&mut self, entries: &[impl BlockEntry]) -> Vec<Label> {
        if let Some(find) = crate::label::ordered(entries, |e| e.entry().0) {
            self.places.reserve(entries.len());
            self.data.reserve(entries.len() * 4);
            let labels: Vec<_> = entries.iter().map(|_| self.label()).collect();
            for (entry, &label) in entries.iter().zip(&labels) {
                let (ip, input) = entry.entry();
                let inst = input.instruction();
                let target = inst
                    .local_branch(ip, self.isa)
                    .and_then(&find)
                    .map(|pos| labels[pos].into())
                    .or_else(|| inst.bx_address(ip));
                self.place(label).add(input, target);
            }
            return labels;
        }
        let map = self.map_entries(entries);
        self.import(&map, entries, map.labels());
        map.into_labels()
    }

    /// Collects the entire iterator so branches can refer to later entries.
    pub fn extend_entries<E: BlockEntry>(
        &mut self,
        entries: impl IntoIterator<Item = E>,
    ) -> Vec<Label> {
        self.extend_from_slice(&entries.into_iter().collect::<Vec<_>>())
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
            return Self::new(record.it_state());
        }
        let mut block = Self::new(Isa::T32);
        if first.instruction().slot == ItSlot::Outside {
            return block;
        }
        if let Some(state) =
            ItState::recover(entries.iter().map(|e| e.entry().1.instruction().slot))
        {
            return Self::new(state);
        }
        block.error(BlockErrorKind::ItState, None);
        block
    }

    /// Infers the initial IT state from the first record or from the remaining IT slots.
    /// If the sequence starts and ends inside an IT block, the instructions alone may leave some slots unknown. Pass the initial [`ItState`] to [`Self::new`] and append the instructions with [`Self::extend_from_slice`].
    pub fn from_entries(entries: &[impl BlockEntry]) -> (Self, Vec<Label>) {
        let mut block = Self::start(entries);
        let labels = block.extend_from_slice(entries);
        (block, labels)
    }

    pub fn encode(&self, ip: u32) -> Result<(Vec<u8>, BlockLayout), BlockError> {
        let mut bytes = Vec::new();
        let layout = self.encode_into(ip, &mut bytes)?;
        Ok((bytes, layout))
    }

    pub fn encode_into(&self, ip: u32, output: &mut Vec<u8>) -> Result<BlockLayout, BlockError> {
        let mut plan = Plan::new(self, ip);
        let start = output.len();
        place(core::slice::from_mut(&mut plan), |plans| {
            output.resize(start + plans[0].layout.len, 0);
            let result = plans[0].write(0, plans, &mut output[start..]);
            if result.is_err() {
                output.truncate(start);
            }
            result
        })?;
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
    block: &'a Block<'a>,
    data: Cow<'a, [u8]>,
    steps: Vec<(&'a Step, usize)>,
    flexible: bool,
    layout: BlockLayout,
    it: Vec<Range<usize>>,
}

impl<'a> Plan<'a> {
    fn new(block: &'a Block<'a>, ip: u32) -> Self {
        let layout = BlockLayout {
            ip,
            len: 0,
            labels: vec![None; block.labels as usize],
            entry: block.entry,
            exit: block.entry,
        };
        let mut flexible = !block.alternatives.is_empty();
        let steps = block
            .fixups
            .iter()
            .map(|f| {
                flexible |= matches!(f.kind, Step::Instruction(Input::Flexible(_, None), _));
                (&f.kind, 0)
            })
            .collect();
        Self {
            block,
            data: Cow::Borrowed(&block.data),
            steps,
            flexible,
            layout,
            it: Vec::new(),
        }
    }

    fn take(block: &'a mut Block<'a>, ip: u32) -> Self {
        let data = core::mem::take(&mut block.data);
        Self {
            data: Cow::Owned(data),
            ..Self::new(block, ip)
        }
    }

    fn measure(&mut self, index: usize, initial: bool) -> Result<(), BlockError> {
        if self.block.alignment.entry && !self.layout.ip.is_multiple_of(self.block.isa.alignment())
        {
            return Err(BlockError {
                block: index,
                ip: self.layout.ip,
                target: None,
                kind: BlockErrorKind::Encode(Error::Alignment),
                location: self.block.sources.get(0),
            });
        }
        let layout = &mut self.layout;
        layout.labels.fill(None);
        self.it.clear();
        let mut state = layout.entry;
        let mut inserted = 0;
        let mut alternatives = self.block.alternatives.iter().peekable();
        let mut places = self.block.places.iter().peekable();
        for i in 0..=self.steps.len() {
            while let Some(&(_, offset, label)) = places.next_if(|(at, ..)| *at == i) {
                let pos = offset + inserted;
                let error = |kind| BlockError {
                    block: index,
                    ip: layout.ip.wrapping_add(pos as u32),
                    target: None,
                    kind,
                    location: None,
                };
                let slot = layout
                    .labels
                    .get_mut(label.0 as usize)
                    .ok_or_else(|| error(BlockErrorKind::UnboundLabel(label)))?;
                if slot.replace(pos).is_some() {
                    return Err(error(BlockErrorKind::DuplicateLabel(label)));
                }
            }
            let Some((node, size)) = self.steps.get_mut(i) else {
                break;
            };
            if alternatives.peek().is_some_and(|(at, _)| *at == i) {
                let mut selected = &self.block.fixups[i].kind;
                while let Some((_, candidate)) = alternatives.next_if(|(at, _)| *at == i) {
                    if let Step::Instruction(input, _) = candidate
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
            let len = self.block.fixups[i].offset + inserted;
            let ip = layout.ip.wrapping_add(len as u32);
            let err = |kind, target| BlockError {
                block: index,
                ip,
                target,
                kind,
                location: self.block.sources.get(self.block.alignment.source(i)),
            };
            match **node {
                Step::Error(kind, target) => return Err(err(kind, target)),
                Step::Raw(raw, _) => *size = raw.byte_len(),
                Step::Code => {}
                Step::Align(n) => *size = crate::label::padding(ip.into(), n),
                Step::Instruction(input, target) => {
                    let inst = input.inst();
                    if initial
                        && self.block.isa == Isa::T32
                        && matches!(input, Input::Flexible(_, None))
                        && let Target::Address(dest) =
                            target.unwrap_or(Target::Address(inst.target))
                    {
                        *size = inst.relaxed_len(ip, dest);
                    } else if *size == 0 {
                        *size = inst.code.byte_len();
                    }
                }
            }
            let occupied = node.advance(&mut state, *size);
            if !occupied.is_empty() {
                self.it.push(len + occupied.start..len + occupied.end);
            }
            inserted += *size;
        }
        layout.len = self.data.len() + inserted;
        layout.exit = state;
        Ok(())
    }

    fn error(&self, block: usize, i: usize, kind: BlockErrorKind) -> BlockError {
        let f = &self.block.fixups[i];
        let inserted: usize = self.steps[..i].iter().map(|&(_, size)| size).sum();
        BlockError {
            block,
            ip: self.layout.ip.wrapping_add((f.offset + inserted) as u32),
            target: match f.kind {
                Step::Instruction(_, target) => target,
                _ => None,
            },
            kind,
            location: self.block.sources.get(self.block.alignment.source(i)),
        }
    }

    fn destination(
        plans: &[Self],
        block: usize,
        target: Target,
    ) -> Result<(u32, Option<usize>), BlockErrorKind> {
        target.resolve(
            block,
            |ip| Ok((ip, None)),
            |b, label, delta| {
                let addr = plans
                    .get(b)
                    .and_then(|p| p.layout.label_ip(label))
                    .ok_or(BlockErrorKind::UnboundLabel(label))?;
                Ok((addr.wrapping_add(delta as u32), Some(b)))
            },
        )
    }

    fn in_it(&self, ip: u32) -> bool {
        let n = ip.wrapping_sub(self.layout.ip) as usize;
        if n == self.layout.len {
            return self.layout.exit.slot() != ItSlot::Outside;
        }
        let i = self.it.partition_point(|r| r.end <= n);
        self.it.get(i).is_some_and(|r| r.contains(&n))
    }

    fn write(&self, index: usize, plans: &[Self], out: &mut [u8]) -> Result<(), BlockError> {
        let mut state = self.layout.entry;
        let mut inserted = 0;
        let mut cursor = 0;
        for (i, &(node, size)) in self.steps.iter().enumerate() {
            let at = self.block.fixups[i].offset;
            let pos = at + inserted;
            if let Cow::Borrowed(data) = self.data {
                out[cursor + inserted..pos].copy_from_slice(&data[cursor..at]);
            }
            cursor = at;
            inserted += size;
            let slot = &mut out[pos..pos + size];
            let ip = self.layout.ip.wrapping_add(pos as u32);
            let err = |kind, target| BlockError {
                block: index,
                ip,
                target,
                kind,
                location: self.block.sources.get(self.block.alignment.source(i)),
            };
            match *node {
                Step::Error(..) => unreachable!(),
                Step::Raw(..) | Step::Code => {
                    if !ip.is_multiple_of(self.block.isa.alignment()) {
                        return Err(err(BlockErrorKind::Encode(Error::Alignment), None));
                    }
                    if let Step::Raw(raw, it) = node {
                        state = it.unwrap_or_else(|| state.advance());
                        slot.copy_from_slice(raw.bytes());
                    }
                }
                Step::Align(_) => {
                    let code = match self.block.isa {
                        Isa::A32 => Code::NOP_A1,
                        Isa::T32 => Code::NOP_T1,
                    };
                    let inst = Instruction::new(code, state.slot(), None, &[]).unwrap();
                    let padding = encode(&inst, ip).unwrap();
                    let nop = padding.bytes();
                    let (prefix, words) = slot.split_at_mut(size % nop.len());
                    prefix.fill(0);
                    for word in words.chunks_exact_mut(nop.len()) {
                        word.copy_from_slice(nop);
                        state = state.advance();
                    }
                }
                Step::Instruction(input, target) => {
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
                        // Local address expressions use the instruction's target state.
                        let isa = match target {
                            Target::Block(b, ..) => Some(plans[b].block.isa),
                            _ => None,
                        };
                        Some((addr, isa))
                    } else {
                        None
                    };
                    let exchange = input
                        .exchange(destination.and_then(|(_, isa)| isa))
                        .map_err(error)?;
                    input
                        .write(ip, destination, exchange.map(|(code, _)| code), slot)
                        .map_err(|e| error(BlockErrorKind::Encode(e)))?;
                }
            }
        }
        if let Cow::Borrowed(data) = self.data {
            out[cursor + inserted..].copy_from_slice(&data[cursor..]);
        }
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
    fn local_branch(&self, ip: u32, isa: Isa) -> Option<u32> {
        let addr = self.branch_at(ip)?;
        (self.branch_isa() == Some(isa)).then_some(addr)
    }

    fn bx_address(&self, ip: u32) -> Option<Target> {
        if self.bx_pc() {
            self.branch_at(ip).map(Target::Address)
        } else {
            None
        }
    }

    fn exchange(self, code: Code, mut ip: u32, mut out: &mut [u8]) -> Result<(), Error> {
        if self.code.isa() == Isa::A32 {
            if let Some(c) = self.condition().filter(|&c| c != Condition::Al) {
                let (guard, rest) = out.split_at_mut(4);
                guard
                    .copy_from_slice(encode(&skip(Code::B_A1, c, ip.wrapping_add(8)), ip)?.bytes());
                out = rest;
                ip = ip.wrapping_add(4);
            }
        } else if matches!(self.slot, ItSlot::Inside(_)) {
            return Err(Error::Condition);
        }
        let call = Self::new(code, self.slot, None, &[Operand::Address(self.target)])?;
        out.copy_from_slice(encode(&call, ip)?.bytes());
        Ok(())
    }

    fn wider(&self, size: usize) -> Option<Code> {
        match (self.code, size) {
            (Code::B_T1, 2) => Some(Code::B_T3),
            (Code::B_T2, 2) => Some(Code::B_T4),
            (Code::LDR_L_T1, 2) => Some(Code::LDR_L_T2),
            (Code::ADR_T1, 2) => Some(Code::ADR_T3),
            (Code::CBZ_T1 | Code::CBNZ_T1, 2) if self.slot == ItSlot::Outside => Some(Code::B_T2),
            (Code::CBZ_T1 | Code::CBNZ_T1 | Code::B_T1 | Code::B_T3, 4)
                if self.slot == ItSlot::Outside =>
            {
                Some(Code::B_T4)
            }
            _ => None,
        }
    }

    fn relaxed_len(&self, ip: u32, dest: u32) -> usize {
        let mut code = self.code;
        let mut size = code.byte_len();
        while let Some(next) = self.wider(size) {
            let at = ip.wrapping_add((size - code.byte_len()) as u32);
            if code
                .relative()
                .unwrap()
                .encode(Isa::T32.pc(at), dest)
                .is_ok()
            {
                break;
            }
            code = next;
            size += 2;
        }
        size
    }

    fn relaxed(self, ip: u32, out: &mut [u8]) -> Result<Encoded, Error> {
        let len = out.len();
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
                out[..2].copy_from_slice(encode(&guard, ip)?.bytes());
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
                out[..2].copy_from_slice(guard.bytes());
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

fn place<'a>(
    plans: &mut [Plan<'a>],
    mut write: impl FnMut(&mut [Plan<'a>]) -> Result<(), BlockError>,
) -> Result<(), BlockError> {
    for i in 0..plans.len() {
        if plans[i].block.isa == Isa::A32 {
            for (j, f) in plans[i].block.fixups.iter().enumerate() {
                if let Step::Instruction(input, Some(Target::Block(b, ..))) = &f.kind
                    && let Ok(Some((_, len))) = input.exchange(plans.get(*b).map(|p| p.block.isa))
                {
                    plans[i].steps[j].1 = len;
                }
            }
        }
        plans[i].measure(i, true)?;
    }
    let Err(error) = write(plans) else {
        return Ok(());
    };
    if !error.may_move() || !plans.iter().any(|p| p.flexible) {
        return Err(error);
    }
    let mut changed = false;
    for (b, plan) in plans.iter_mut().enumerate() {
        if plan.block.isa != Isa::T32 || !plan.flexible {
            continue;
        }
        // Walk back from the end so a forward jump includes the growth of
        // intervening instructions, but not the growth beyond its label.
        let mut inserted = plan.layout.len - plan.data.len();
        let mut growth = 0;
        let mut places = plan.block.places.iter().rev().peekable();
        let mut suffix = vec![0; plan.layout.labels.len()];
        for (i, (step, size)) in plan.steps.iter_mut().enumerate().rev() {
            while let Some(&(_, _, label)) = places.next_if(|(at, ..)| *at > i) {
                suffix[label.0 as usize] = growth;
            }
            inserted -= *size;
            if let Step::Instruction(Input::Flexible(inst, None), Some(t)) = **step {
                let label = match t {
                    Target::Label(label, 0) => label,
                    Target::Block(owner, label, 0) if owner == b => label,
                    _ => continue,
                };
                let Some(mut dest) = plan.layout.label_offset(label) else {
                    continue;
                };
                let pos = plan.block.fixups[i].offset + inserted;
                if dest > pos {
                    dest += growth - suffix[label.0 as usize];
                }
                let ip = plan.layout.ip.wrapping_add(pos as u32);
                let dest = plan.layout.ip.wrapping_add(dest as u32);
                let len = inst.relaxed_len(ip, dest);
                if len > *size {
                    growth += len - *size;
                    *size = len;
                }
            }
        }
        if growth != 0 {
            plan.measure(b, false)?;
            changed = true;
        }
    }
    if changed {
        match write(plans) {
            Ok(()) => return Ok(()),
            Err(e) if e.may_move() => {}
            Err(e) => return Err(e),
        }
    }
    settle(plans)?;
    write(plans)
}

fn settle(plans: &mut [Plan]) -> Result<(), BlockError> {
    use super::OffsetKind;
    use crate::label::layout::{Address, Form, Layout, Violation};
    let mut layout = Layout::new(plans.iter().map(|p| p.steps.len()));
    let labels: Vec<_> = plans
        .iter()
        .enumerate()
        .map(|(b, p)| {
            let mut points = vec![None; p.layout.labels.len()];
            for &(i, offset, l) in &p.block.places {
                points[l.0 as usize] =
                    Some(layout.address(b, i, u64::from(p.layout.ip) + offset as u64));
            }
            points
        })
        .collect();
    let mut forms = Vec::new();
    for (b, p) in plans.iter().enumerate() {
        let mut alternatives = p.block.alternatives.iter().peekable();
        for (i, f) in p.block.fixups.iter().enumerate() {
            let ip = u64::from(p.layout.ip) + f.offset as u64;
            let mut isa = None;
            let mut exchange = None;
            let addr = if let Step::Instruction(input, target) = f.kind {
                let error = |kind| p.error(b, i, kind);
                if let Some(Target::Block(owner, ..)) = target {
                    isa = plans.get(owner).map(|q| q.block.isa);
                    exchange = input.exchange(isa).map_err(error)?;
                }
                target
                    .unwrap_or(Target::Address(input.inst().target))
                    .resolve(
                        b,
                        |v| Ok(Address::from(u64::from(v))),
                        |owner, l, delta| {
                            let addr = labels
                                .get(owner)
                                .and_then(|v| v.get(l.0 as usize))
                                .copied()
                                .flatten()
                                .ok_or_else(|| error(BlockErrorKind::UnboundLabel(l)))?;
                            if plans[owner].block.isa == Isa::T32
                                && input.inst().branch_isa().is_some()
                            {
                                layout.entry(owner, layout.site(b, i));
                            }
                            Ok(addr.offset(delta))
                        },
                    )?
            } else {
                0.into()
            };
            let align = if let Step::Align(n) = f.kind { n } else { 1 };
            layout.step(b, ip, addr, align, u32::MAX.into());
            let mut options = core::iter::once(&f.kind).chain(core::iter::from_fn(|| {
                alternatives.next_if(|(at, _)| *at == i).map(|(_, v)| v)
            }));
            for step in &mut options {
                let mut add = |size: usize, code: Option<Code>| {
                    forms.push((step, size, isa, exchange.map(|(code, _)| code), b, i));
                    let Some((code, rule)) = code.and_then(|c| c.relative().map(|r| (c, r))) else {
                        layout.add(Form::fixed(size as i8));
                        return;
                    };
                    let width: u8 = rule.wire.iter().map(|&(_, n)| n).sum();
                    let extent = 1i64 << (width + rule.shift);
                    let max = extent - (1 << rule.shift);
                    let (lo, hi) = match rule.kind {
                        OffsetKind::Signed => (-extent / 2, max - extent / 2),
                        OffsetKind::Literal(_) => (-max, max),
                        OffsetKind::Add | OffsetKind::Sub
                            if matches!(step, Step::Instruction(Input::Flexible(..), _))
                                && matches!(code, Code::ADR_T2 | Code::ADR_T3) =>
                        {
                            (-max, max)
                        }
                        OffsetKind::Sub => (-max, 0),
                        OffsetKind::AddRotated | OffsetKind::SubRotated => {
                            layout.add(Form::fixed(size as i8));
                            return;
                        }
                        _ => (0, max),
                    };
                    let pc = i64::from(code.isa().pc(0)) + (size - code.byte_len()) as i64;
                    let alignment = if rule.align {
                        4
                    } else {
                        code.isa().alignment()
                    };
                    layout.add(
                        Form::relative(
                            size as i8,
                            lo + pc - if rule.align { 3 } else { 0 },
                            hi + pc,
                            32,
                        )
                        .aligned((alignment.min(1 << rule.shift) - 1) as u16),
                    );
                };
                match *step {
                    Step::Instruction(input, _) => {
                        let inst = input.inst();
                        if let Some((code, len)) = exchange {
                            add(len, Some(code));
                        } else {
                            let mut len = inst.code.byte_len();
                            add(
                                len,
                                (!matches!(input, Input::Offset(_))).then_some(inst.code),
                            );
                            if matches!(input, Input::Flexible(_, None)) {
                                while let Some(code) = inst.wider(len) {
                                    len += 2;
                                    add(len, Some(code));
                                }
                            }
                        }
                    }
                    Step::Raw(raw, _) => add(raw.byte_len(), None),
                    _ => add(0, None),
                }
            }
        }
    }
    layout
        .solve(&|trial| {
            let (node, len, isa, exchange, b, i) = forms[trial.form];
            let p = &plans[b];
            let mut state = if i == 0 {
                p.layout.entry
            } else {
                ItState::from_bits(trial.state)
            };
            let ip = trial.ip as u32;
            let size = if let Step::Align(n) = *node {
                crate::label::padding(ip.into(), n)
            } else {
                if !ip.is_multiple_of(p.block.isa.alignment()) {
                    return Err(trial.fail(Violation::Alignment));
                }
                if let Step::Instruction(input, target) = *node {
                    if input.inst().slot != state.slot() || !state.valid() {
                        return Err(trial.fail(Violation::State));
                    }
                    if let Some(addr) = trial.target() {
                        input
                            .write(
                                ip,
                                target.map(|_| (addr as u32, isa)),
                                exchange,
                                &mut [0; 8][..len],
                            )
                            .map_err(|e| {
                                trial.fail(if e == Error::Alignment {
                                    Violation::Alignment
                                } else {
                                    Violation::Displacement
                                })
                            })?;
                    }
                }
                len
            };
            let occupied = node.advance(&mut state, size);
            trial.exclude(b, occupied)?;
            if i + 1 == p.steps.len() && state.slot() != ItSlot::Outside {
                let end = size + p.data.len() - p.block.fixups[i].offset;
                trial.exclude(b, end..end + 1)?;
            }
            Ok(state.bits())
        })
        .map_err(|e| {
            let (b, i, reason) = layout.location(e);
            plans[b].error(
                b,
                i,
                match reason {
                    Violation::Displacement => BlockErrorKind::Encode(Error::Displacement),
                    Violation::Alignment => BlockErrorKind::Encode(Error::Alignment),
                    Violation::State => BlockErrorKind::ItState,
                },
            )
        })?;
    for (b, p) in plans.iter_mut().enumerate() {
        for (i, step) in p.steps.iter_mut().enumerate() {
            let (node, len, ..) = forms[layout.selected(b, i)];
            *step = (node, len);
        }
        p.measure(b, false)?;
    }
    Ok(())
}

fn emit(plans: &mut [Plan]) -> Result<(), BlockError> {
    for i in 0..plans.len() {
        let plan = &mut plans[i];
        let mut out = match &mut plan.data {
            Cow::Borrowed(_) => vec![0; plan.layout.len],
            Cow::Owned(data) => {
                // Make room for the intervening instructions from the end so unread bytes stay intact.
                let mut out = core::mem::take(data);
                let mut end = out.len();
                let mut growth = plan.layout.len - end;
                out.resize(plan.layout.len, 0);
                for (fixup, (_, len)) in plan.block.fixups.iter().zip(&plan.steps).rev() {
                    out.copy_within(fixup.offset..end, fixup.offset + growth);
                    end = fixup.offset;
                    growth -= len;
                }
                out
            }
        };
        if let Err(e) = plans[i].write(i, plans, &mut out) {
            if matches!(plans[i].data, Cow::Owned(_)) {
                plans[i].data = Cow::Owned(out);
            }
            for p in &mut plans[..=i] {
                if let Cow::Owned(data) = &mut p.data {
                    let mut at = 0;
                    let mut inserted = 0;
                    for (f, (_, len)) in p.block.fixups.iter().zip(&p.steps) {
                        data.copy_within(at + inserted..f.offset + inserted, at);
                        at = f.offset;
                        inserted += len;
                    }
                    data.copy_within(at + inserted.., at);
                    data.truncate(data.len() - inserted);
                }
            }
            return Err(e);
        }
        plans[i].data = Cow::Owned(out);
    }
    Ok(())
}

fn outputs(mut plans: Vec<Plan>) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    place(&mut plans, emit)?;
    Ok(plans
        .into_iter()
        .map(|p| (p.data.into_owned(), p.layout))
        .collect())
}

pub fn encode_blocks(
    blocks: &[(&Block<'_>, u32)],
) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    outputs(blocks.iter().map(|&(b, ip)| Plan::new(b, ip)).collect())
}

/// Rebinds statically known branch targets across streams when the ISA and byte address identify a single entry.
/// Data references, including loads into PC, retain their original addresses.
pub fn relocate_blocks<E: BlockEntry>(
    blocks: &[(&[E], u32)],
) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let mut map = EntryMap::with_capacity(blocks.iter().map(|(entries, _)| entries.len()).sum());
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
    outputs(
        built
            .iter_mut()
            .zip(blocks)
            .map(|(b, (_, ip))| Plan::take(b, *ip))
            .collect(),
    )
}

pub fn relocate(
    entries: &[impl BlockEntry],
    ip: u32,
) -> Result<(Vec<u8>, BlockLayout), BlockError> {
    let mut block = Block::from_entries(entries).0;
    let mut plan = Plan::take(&mut block, ip);
    place(core::slice::from_mut(&mut plan), emit)?;
    Ok((plan.data.into_owned(), plan.layout))
}

pub fn relocate_into(
    entries: &[impl BlockEntry],
    ip: u32,
    output: &mut Vec<u8>,
) -> Result<BlockLayout, BlockError> {
    Block::from_entries(entries).0.encode_into(ip, output)
}
