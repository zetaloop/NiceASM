use alloc::{vec, vec::Vec};
use core::{fmt, mem};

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
    Relative(Code),
    Low12 { start: u8, scale: u8 },
}

#[derive(Clone, Copy)]
enum Site {
    // Assembly templates supply the word at emission. Imported words already occupy four bytes.
    Template(Field, u32),
    InPlace(Code, bool),
}

impl Site {
    fn occupied(self) -> usize {
        match self {
            Self::Template(..) => 0,
            Self::InPlace(..) => 4,
        }
    }

    fn flexible(self) -> Option<Code> {
        match self {
            Self::Template(Field::Relative(code), _) | Self::InPlace(code, true) => Some(code),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Word {
    bits: u32,
    field: Option<Field>,
    address: u64,
}

impl Word {
    const fn new(inst: &Instruction, bits: u32, binding: Option<bool>) -> Result<Self, Error> {
        let (bits, field) = if let Some(true) = binding {
            let Some((start, scale, shift_bit)) = inst.code.page_field() else {
                return Err(Error::Operand);
            };
            (bits & !shift_bit, Some(Field::Low12 { start, scale }))
        } else if inst.code.relative().is_some() {
            (bits, Some(Field::Relative(inst.code)))
        } else if binding.is_some() {
            return Err(Error::Operand);
        } else {
            (bits, None)
        };
        Ok(Self {
            bits,
            field,
            address: inst.target,
        })
    }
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
            Self::Relative(code) => {
                let rule = code.relative().unwrap();
                rule.encode(word, ip, rule.base(address))
            }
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

#[derive(Clone, Copy)]
struct Fixup {
    offset: usize,
    kind: Patch,
}

#[derive(Clone, Copy)]
enum Patch {
    Code,
    Place(Label, u32),
    Align(u32),
    Word(Site, Target),
    Error(BlockErrorKind, Option<Target>),
}

type Select = fn(&dyn cpu::Target, Mnemonic, &[Operand]) -> Result<Instruction, Error>;

#[derive(Default, Clone)]
pub struct Block<'a> {
    cpu: Option<(&'a (dyn cpu::Target + Sync), Select)>,
    data: Vec<u8>,
    fixups: Vec<Fixup>,
    alignment: crate::arm::Alignment,
    labels: u32,
    relaxable: bool,
    sources: crate::text::SourceMap,
}

impl<'a> Block<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_cpu(cpu: &'a (dyn cpu::Target + Sync)) -> Self {
        Self {
            cpu: Some((cpu, |cpu, mnemonic, operands| {
                Instruction::assemble((mnemonic, cpu), operands)
            })),
            ..Self::new()
        }
    }

    pub(crate) fn text_locations(&mut self) -> (usize, &mut crate::text::SourceMap) {
        (self.alignment.source(self.fixups.len()), &mut self.sources)
    }

    #[doc(hidden)]
    #[inline]
    pub fn reserve_assembly(&mut self, fixups: usize, bytes: usize) {
        if fixups != 0 {
            self.fixups
                .reserve(fixups + usize::from(!self.alignment.known && bytes != 0));
        }
        self.data.reserve(bytes);
    }

    /// A block containing only labels is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
            && self
                .fixups
                .iter()
                .all(|f| matches!(f.kind, Patch::Place(..)))
    }

    pub fn clear(&mut self) {
        self.data.clear();
        self.fixups.clear();
        self.alignment = Default::default();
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
    pub const fn template(
        inst: Result<Instruction, Error>,
        binding: Option<bool>,
    ) -> Result<Word, Error> {
        let i = pass!(inst);
        Word::new(&i, i.fields, binding)
    }

    #[doc(hidden)]
    #[inline]
    pub fn select(
        &mut self,
        mnemonic: Mnemonic,
        operands: &[Operand],
        word: &Result<Word, Error>,
        target: Option<(Target, bool)>,
    ) -> &mut Self {
        match self.cpu {
            Some((cpu, select)) => self.prepared(select(cpu, mnemonic, operands), target),
            None => self.append_word(*word, target.map(|(t, _)| t)),
        }
    }

    /// Appends assembly with local labels. A parse error discards the appended statements.
    pub fn append_text(&mut self, source: &str) -> Result<&mut Self, super::text::ParseError> {
        let (fixups, data) = (self.fixups.len(), self.data.len());
        let last = self.fixups.last().copied();
        let (labels, alignment, relaxable) = (self.labels, self.alignment, self.relaxable);
        if let Err(error) = super::text::append(self, source) {
            self.fixups.truncate(fixups);
            // A leading label can extend the preceding run.
            if let Some(last) = last {
                self.fixups[fixups - 1] = last;
            }
            self.data.truncate(data);
            self.labels = labels;
            self.alignment = alignment;
            self.relaxable = relaxable;
            return Err(error);
        }
        Ok(self)
    }

    pub(super) fn assembly_error(&self) -> Option<Error> {
        let last = self.fixups.last()?;
        if last.offset != self.data.len() {
            return None;
        }
        match last.kind {
            Patch::Error(BlockErrorKind::Encode(e), _) => Some(e),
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
        self.reserve_assembly(entries.len(), 4 * entries.len());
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
                self.fixup(Patch::Error(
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

    /// Collects the entire iterator so branches can refer to later entries.
    pub fn extend_entries<E: BlockEntry>(
        &mut self,
        entries: impl IntoIterator<Item = E>,
    ) -> Vec<Label> {
        let entries: Vec<_> = entries.into_iter().collect();
        self.extend_from_slice(&entries)
    }

    /// Rebinds direct branches within this slice. Use [`Self::extend_from_slice`] to get the entry labels.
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

    /// Returns labels in input order. To rebind branches across separate calls, share one [`Self::map_entries`] result with [`Self::push_mapped`].
    pub fn extend_from_slice(&mut self, entries: &[impl BlockEntry]) -> Vec<Label> {
        if let Some(find) = crate::label::ordered(entries, |e| e.entry().0) {
            self.reserve_assembly(entries.len(), 4 * entries.len());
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

    // Consecutive entries have a fixed stride up to the next fixup.
    pub fn place(&mut self, label: Label) -> &mut Self {
        if let Some(Fixup {
            offset,
            kind: Patch::Place(first, count),
        }) = self.fixups.last_mut()
            && first.0.checked_add(*count) == Some(label.0)
            && *offset + 4 * *count as usize == self.data.len()
        {
            *count += 1;
        } else {
            self.fixup(Patch::Place(label, 1));
        }
        self
    }

    fn fixup(&mut self, kind: Patch) {
        self.fixups.push(Fixup {
            offset: self.data.len(),
            kind,
        });
    }

    pub(super) fn fixed(&mut self, word: u32) -> &mut Self {
        if self
            .alignment
            .needs_check(self.data.is_empty() && self.fixups.is_empty())
        {
            self.fixup(Patch::Code);
        }
        self.data.extend_from_slice(&word.to_le_bytes());
        self
    }

    pub fn bytes(&mut self, data: &[u8]) -> &mut Self {
        self.alignment.known &= data.len().is_multiple_of(4);
        self.data.extend_from_slice(data);
        self
    }

    /// Aligns the next byte at its final address, filling aligned words with NOPs.
    pub fn align(&mut self, alignment: u32) -> &mut Self {
        if !alignment.is_power_of_two() {
            self.fixup(Patch::Error(
                BlockErrorKind::InvalidAlignment(alignment),
                None,
            ));
        } else if alignment > 1 {
            self.fixup(Patch::Align(alignment));
            self.alignment.known = alignment >= 4;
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
        self.append_word(
            Self::template(inst, target.map(|(_, lo)| lo)),
            target.map(|(t, _)| t),
        )
    }

    #[inline]
    fn append_word(&mut self, word: Result<Word, Error>, target: Option<Target>) -> &mut Self {
        self.append(word, target, Site::Template)
    }

    #[inline]
    fn append(
        &mut self,
        word: Result<Word, Error>,
        target: Option<Target>,
        bind: impl FnOnce(Field, u32) -> Site,
    ) -> &mut Self {
        match word {
            Ok(Word {
                bits, field: None, ..
            }) => return self.fixed(bits),
            Ok(Word {
                bits,
                field: Some(field),
                address,
            }) => self.append_address(bind(field, bits), bits, address, target),
            Err(e) => self.fixup(Patch::Error(BlockErrorKind::Encode(e), target)),
        }
        self
    }

    #[inline(never)]
    fn append_address(&mut self, site: Site, bits: u32, address: u64, target: Option<Target>) {
        if target.is_none()
            && let Site::InPlace(code, _) | Site::Template(Field::Relative(code), _) = site
            && code.relative().unwrap().base(address) != address
        {
            self.fixup(Patch::Error(
                BlockErrorKind::Encode(Error::Alignment),
                Some(address.into()),
            ));
            return;
        }
        self.fixup(Patch::Word(
            site,
            target.unwrap_or(Target::Address(address)),
        ));
        self.relaxable |= site.flexible().is_some();
        self.alignment.known = true;
        if let Site::InPlace(..) = site {
            self.data.extend_from_slice(&bits.to_le_bytes());
        }
    }

    /// Selection and layout errors are reported by [`Self::encode`].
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
        let operands = &[Operand::Address(0)];
        if let Some(word) = mnemonic.branch_template() {
            return self.select(mnemonic, operands, &word, Some((target, false)));
        }
        let inst = self
            .assemble(mnemonic, operands)
            .and_then(|i| i.branch_target().map(|_| i).ok_or(Error::Operand));
        self.prepared(inst, Some((target, false)))
    }

    fn add(&mut self, input: impl BlockInput, target: Option<Target>, exact: bool) -> &mut Self {
        let inst = input.instruction();
        let record = input.record();
        let word = record.map_or(inst.fields, Record::word);
        self.append(
            Word::new(inst, word, target.map(|_| false)),
            target,
            |_, _| Site::InPlace(inst.code, !exact && record.is_none()),
        )
    }

    /// Binds an ADD immediate or an unsigned load/store offset to the low 12 address bits.
    pub fn push_lo12(&mut self, input: impl BlockInput, target: impl Into<Target>) -> &mut Self {
        let inst = input.instruction();
        let word = input.record().map_or(inst.fields, Record::word);
        self.append_word(Word::new(inst, word, Some(true)), Some(target.into()))
    }

    fn word(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.data[offset..offset + 4].try_into().unwrap())
    }

    fn positions(
        &self,
        ip: u64,
        wide: &[Option<Long>],
        growth: &mut usize,
    ) -> impl Iterator<Item = (usize, &Fixup, usize)> {
        self.fixups.iter().enumerate().map(move |(i, f)| {
            let offset = f.offset + *growth;
            *growth += match f.kind {
                Patch::Word(site, _) => width(wide, i) - site.occupied(),
                Patch::Align(n) => padding(ip.wrapping_add(offset as u64), n),
                _ => 0,
            };
            (i, f, offset)
        })
    }

    fn layout(
        &self,
        block: usize,
        ip: u64,
        wide: &[Option<Long>],
    ) -> Result<BlockLayout, BlockError> {
        if self.alignment.entry && ip & 3 != 0 {
            return Err(BlockError {
                block,
                ip,
                target: None,
                kind: BlockErrorKind::Encode(Error::Alignment),
                location: self.sources.get(0),
            });
        }
        let mut layout = BlockLayout {
            ip,
            len: 0,
            labels: vec![None; self.labels as usize],
        };
        let mut growth = 0;
        for (i, f, offset) in self.positions(ip, wide, &mut growth) {
            let at = ip.wrapping_add(offset as u64);
            let error = |kind, target| BlockError {
                block,
                ip: at,
                target,
                kind,
                location: self.sources.get(self.alignment.source(i)),
            };
            match f.kind {
                Patch::Code | Patch::Word(..) if at & 3 != 0 => {
                    return Err(error(BlockErrorKind::Encode(Error::Alignment), None));
                }
                Patch::Word(..) | Patch::Code | Patch::Align(_) => {}
                Patch::Error(kind, t) => return Err(error(kind, t)),
                Patch::Place(first, count) => {
                    for j in 0..count {
                        let label = Label::new(first.0 + j);
                        let pos = offset + 4 * j as usize;
                        let fail = |kind| BlockError {
                            ip: ip.wrapping_add(pos as u64),
                            ..error(kind, None)
                        };
                        let slot = layout
                            .labels
                            .get_mut(label.0 as usize)
                            .ok_or_else(|| fail(BlockErrorKind::UnboundLabel(label)))?;
                        if slot.replace(pos).is_some() {
                            return Err(fail(BlockErrorKind::DuplicateLabel(label)));
                        }
                    }
                }
            }
        }
        layout.len = self.data.len() + growth;
        Ok(layout)
    }

    fn write(
        &self,
        block: usize,
        placed: &mut [Placed],
        wide: &[Option<Long>],
        out: &mut Vec<u8>,
    ) -> Result<(), BlockError> {
        let layout = &placed[block].1;
        let start = out.len();
        out.reserve(layout.len);
        let result = if layout.len == self.data.len() && wide.is_empty() {
            out.extend_from_slice(&self.data);
            self.emit_words::<true>(block, placed, wide, out, start)
        } else {
            self.emit_words::<false>(block, placed, wide, out, start)
        };
        if result.is_err() {
            out.truncate(start);
        } else {
            placed[block].1.len = out.len() - start;
        }
        result
    }

    fn emit_words<const CONTIGUOUS: bool>(
        &self,
        block: usize,
        placed: &[Placed],
        wide: &[Option<Long>],
        out: &mut Vec<u8>,
        start: usize,
    ) -> Result<(), BlockError> {
        let layout = &placed[block].1;
        let mut cursor = 0;
        for (i, f) in self.fixups.iter().enumerate() {
            match f.kind {
                Patch::Align(n) if !CONTIGUOUS => {
                    out.extend_from_slice(&self.data[cursor..f.offset]);
                    cursor = f.offset;
                    let ip = layout.ip.wrapping_add((out.len() - start) as u64);
                    let pad = padding(ip, n);
                    out.resize(out.len() + pad % 4, 0);
                    for _ in 0..pad / 4 {
                        out.extend_from_slice(&Code::NOP_HI_HINTS.form().value.to_le_bytes());
                    }
                }
                Patch::Word(site, target) => {
                    let at = if CONTIGUOUS {
                        start + f.offset
                    } else {
                        if cursor != f.offset {
                            out.extend_from_slice(&self.data[cursor..f.offset]);
                        }
                        cursor = f.offset + site.occupied();
                        out.len()
                    };
                    let ip = layout.ip.wrapping_add((at - start) as u64);
                    let error = |kind| BlockError {
                        block,
                        ip,
                        target: Some(target),
                        kind,
                        location: self.sources.get(self.alignment.source(i)),
                    };
                    let address = address(placed, block, target).map_err(error)?;
                    let (field, word) = match site {
                        Site::Template(field, word) => (field, word),
                        Site::InPlace(code, _) => {
                            let word = if CONTIGUOUS {
                                u32::from_le_bytes(out[at..at + 4].try_into().unwrap())
                            } else {
                                self.word(f.offset)
                            };
                            (Field::Relative(code), word)
                        }
                    };
                    let long = if CONTIGUOUS {
                        None
                    } else {
                        wide.get(i).copied().flatten()
                    };
                    if long.is_none() {
                        match field.apply(word, ip, address) {
                            Ok(patched) => {
                                if CONTIGUOUS {
                                    out[at..at + 4].copy_from_slice(&patched.to_le_bytes());
                                } else {
                                    out.extend_from_slice(&patched.to_le_bytes());
                                }
                                continue;
                            }
                            // Growing the last fixup cannot move a label or another address field.
                            Err(Error::Displacement)
                                if !CONTIGUOUS && i + 1 == self.fixups.len() => {}
                            Err(e) => return Err(error(BlockErrorKind::Encode(e))),
                        }
                    }
                    let distance = || error(BlockErrorKind::Encode(Error::Displacement));
                    let code = site.flexible().ok_or_else(distance)?;
                    let long = long.or_else(|| code.expansion(word)).ok_or_else(distance)?;
                    long.write(word, code.relative().unwrap(), ip, address, out)
                        .map_err(|e| error(BlockErrorKind::Encode(e)))?;
                }
                _ => {}
            }
        }
        if !CONTIGUOUS && cursor != self.data.len() {
            out.extend_from_slice(&self.data[cursor..]);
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
        if let Err(error) = self.write(0, &mut placed, &[], output) {
            self.relaxed(ip, &mut placed, output, error)?;
        }
        let [(_, layout)] = placed;
        Ok(layout)
    }

    fn relaxed(
        &self,
        ip: u64,
        placed: &mut [Placed; 1],
        output: &mut Vec<u8>,
        error: BlockError,
    ) -> Result<(), BlockError> {
        if !self.relaxable || !error.may_move() {
            return Err(error);
        }
        place(&[(self, ip)], placed, &mut [Vec::new()], |placed, wide| {
            self.write(0, placed, &wide[0], output)
        })
    }

    // Imported entries are contiguous until a branch needs to expand.
    fn patch(&mut self, index: usize, placed: &[Placed]) -> Result<(), BlockError> {
        let mut data = mem::take(&mut self.data);
        let result = self.emit_words::<true>(index, placed, &[], &mut data, 0);
        self.data = data;
        result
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

impl Relative {
    fn limits(&self) -> (i64, i64) {
        let extent = 1i64 << (self.width + self.shift - u8::from(self.signed));
        let first = if self.signed { -extent } else { 0 };
        let last = extent - (1 << self.shift);
        let (lo, hi) = if self.subtract {
            (-last, -first)
        } else {
            (first, last)
        };
        let page = i64::from(self.base_mask);
        (lo - page, hi + page)
    }
}

fn place(
    blocks: &[(&Block<'_>, u64)],
    placed: &mut [Placed],
    wide: &mut [Vec<Option<Long>>],
    mut write: impl FnMut(&mut [Placed], &[Vec<Option<Long>>]) -> Result<(), BlockError>,
) -> Result<(), BlockError> {
    // A local span can lose at most its padding. An addend can also
    // reverse the direction of the transfer, so include possible growth.
    let mut changed = false;
    for (b, &(block, base)) in blocks.iter().enumerate() {
        let slack = core::cell::LazyCell::new(|| {
            let mut pad = placed[b].1.len - block.data.len();
            let mut growth = 0;
            for f in &block.fixups {
                match f.kind {
                    Patch::Word(site, _) => {
                        pad -= 4 - site.occupied();
                        if site.flexible().is_some() {
                            growth += usize::from(Long::Taken.len() - 4);
                        }
                    }
                    Patch::Align(n) => growth += (n - 1) as usize,
                    _ => {}
                }
            }
            (pad, growth)
        });
        let mut growth = 0;
        let mut initial = 0;
        for (i, f) in block.fixups.iter().enumerate() {
            let at = base.wrapping_add(f.offset as u64);
            let ip = at.wrapping_add(growth);
            let original = at.wrapping_add(initial);
            match f.kind {
                Patch::Align(n) => {
                    growth += padding(ip, n) as u64;
                    initial += padding(original, n) as u64;
                }
                Patch::Word(site, target) => {
                    if let Some(code) = site.flexible()
                        && let Ok(dest) = address(placed, b, target)
                        && let Some(long) = code.expansion(match site {
                            Site::Template(_, bits) => bits,
                            Site::InPlace(..) => block.word(f.offset),
                        })
                    {
                        let (lo, hi) = code.relative().unwrap().limits();
                        let outside = match target {
                            Target::Address(_) => {
                                !(lo..=hi).contains(&(dest.wrapping_sub(ip) as i64))
                            }
                            Target::Block(owner, ..) if owner != b => {
                                dest.wrapping_sub(ip) as i64 > hi
                            }
                            Target::Label(_, delta) | Target::Block(_, _, delta) => {
                                let margin = if delta == 0 { slack.0 } else { slack.1 } as i64;
                                !(lo - margin..=hi + margin)
                                    .contains(&(dest.wrapping_sub(original) as i64))
                            }
                        };
                        if outside {
                            wide[b].resize(block.fixups.len(), None);
                            wide[b][i] = Some(long);
                            growth += u64::from(long.len() - 4);
                            changed = true;
                        }
                    }
                    let n = 4 - site.occupied() as u64;
                    initial += n;
                    growth += n;
                }
                _ => {}
            }
        }
    }
    if changed {
        for (b, &(block, ip)) in blocks.iter().enumerate() {
            placed[b].1 = block.layout(b, ip, &wide[b])?;
        }
        match write(placed, wide) {
            Ok(()) => return Ok(()),
            Err(e) if e.may_move() => {}
            Err(e) => return Err(e),
        }
    }
    settle(blocks, placed, wide)?;
    write(placed, wide)
}

fn settle(
    blocks: &[(&Block<'_>, u64)],
    placed: &mut [Placed],
    wide: &mut [Vec<Option<Long>>],
) -> Result<(), BlockError> {
    use crate::label::layout::{Address, Form, Layout, Violation};
    let mut layout = Layout::new(blocks.iter().map(|(b, _)| b.fixups.len()));
    let error = |b: usize, i, kind| {
        let (block, ip) = blocks[b];
        let mut growth = 0;
        let (_, f, offset) = block.positions(ip, &wide[b], &mut growth).nth(i).unwrap();
        BlockError {
            block: b,
            ip: ip.wrapping_add(offset as u64),
            target: match f.kind {
                Patch::Word(_, target) => Some(target),
                _ => None,
            },
            kind,
            location: block.sources.get(block.alignment.source(i)),
        }
    };
    let mut labels = Vec::with_capacity(blocks.len());
    for (b, &(block, base)) in blocks.iter().enumerate() {
        let mut points = vec![None; block.labels as usize];
        for (i, f) in block.fixups.iter().enumerate() {
            if let Patch::Place(first, count) = f.kind {
                for j in 0..count {
                    let ip = base.wrapping_add(f.offset as u64 + 4 * u64::from(j));
                    points[(first.0 + j) as usize] = Some(layout.address(b, i, ip));
                }
            }
        }
        labels.push(points);
    }
    let mut forms = Vec::new();
    for (b, &(block, base)) in blocks.iter().enumerate() {
        for (i, f) in block.fixups.iter().enumerate() {
            let ip = base.wrapping_add(f.offset as u64);
            let Patch::Word(site, target) = f.kind else {
                let align = if let Patch::Align(n) = f.kind { n } else { 1 };
                layout.step(b, ip, 0.into(), align, u64::MAX);
                layout.add(Form::fixed(0));
                forms.push(None);
                continue;
            };
            let dest = target.resolve(
                b,
                |ip| Ok(Address::from(ip)),
                |owner, label, delta| {
                    labels
                        .get(owner)
                        .and_then(|v| v.get(label.0 as usize))
                        .copied()
                        .flatten()
                        .map(|point| point.offset(delta))
                        .ok_or_else(|| error(b, i, BlockErrorKind::UnboundLabel(label)))
                },
            )?;
            layout.step(b, ip, dest, 1, u64::MAX);
            let (field, word) = match site {
                Site::Template(field, word) => (field, word),
                Site::InPlace(code, _) => (Field::Relative(code), block.word(f.offset)),
            };
            let mut add = |field, long: Option<Long>| {
                let len = long.map_or(4, Long::len);
                let size = len as i8 - site.occupied() as i8;
                layout.add(match field {
                    Field::Relative(code) => {
                        let rule = code.relative().unwrap();
                        let (lo, hi) = rule.limits();
                        let pc = i64::from(len - 4);
                        Form::relative(size, lo + pc, hi + pc, 64)
                            .aligned(((1 << rule.shift) - 1) & !rule.base_mask)
                    }
                    Field::Low12 { scale, .. } => Form::fixed(size).aligned((1 << scale) - 1),
                });
                forms.push(Some((field, long)));
            };
            add(field, None);
            if let Some(long) = site.flexible().and_then(|code| code.expansion(word)) {
                add(Field::Relative(Code::B_ONLY_BRANCH_IMM), Some(long));
            }
        }
    }
    layout
        .solve(&|trial| {
            if let (Some((field @ Field::Relative(_), long)), Some(dest)) =
                (forms[trial.form], trial.target())
            {
                let pc = trial
                    .ip
                    .wrapping_add(long.map_or(0, |v| u64::from(v.len() - 4)));
                field.apply(0, pc, dest).map_err(|e| {
                    trial.fail(if e == Error::Alignment {
                        Violation::Alignment
                    } else {
                        Violation::Displacement
                    })
                })?;
            }
            Ok(trial.state)
        })
        .map_err(|e| {
            let (b, i, reason) = layout.location(e);
            error(
                b,
                i,
                BlockErrorKind::Encode(if matches!(reason, Violation::Alignment) {
                    Error::Alignment
                } else {
                    Error::Displacement
                }),
            )
        })?;
    for (b, &(block, ip)) in blocks.iter().enumerate() {
        wide[b].clear();
        for i in 0..block.fixups.len() {
            if let Some((_, Some(long))) = forms[layout.selected(b, i)] {
                wide[b].resize(block.fixups.len(), None);
                wide[b][i] = Some(long);
            }
        }
        placed[b].1 = block.layout(b, ip, &wide[b])?;
    }
    Ok(())
}

pub fn encode_blocks(
    blocks: &[(&Block<'_>, u64)],
) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let mut placed = Vec::with_capacity(blocks.len());
    for (i, &(b, ip)) in blocks.iter().enumerate() {
        placed.push((Vec::new(), b.layout(i, ip, &[])?));
    }
    if let Err(error) = emit(blocks, &mut placed, &[]) {
        relax(blocks, &mut placed, error)?;
    }
    Ok(placed)
}

fn emit(
    blocks: &[(&Block<'_>, u64)],
    placed: &mut [Placed],
    wide: &[Vec<Option<Long>>],
) -> Result<(), BlockError> {
    for (i, &(b, _)) in blocks.iter().enumerate() {
        let mut out = mem::take(&mut placed[i].0);
        out.clear();
        let result = b.write(i, placed, wide.get(i).map_or(&[], Vec::as_slice), &mut out);
        placed[i].0 = out;
        result?;
    }
    Ok(())
}

fn relax(
    blocks: &[(&Block<'_>, u64)],
    placed: &mut [Placed],
    error: BlockError,
) -> Result<(), BlockError> {
    if !error.may_move() || !blocks.iter().any(|(b, _)| b.relaxable) {
        return Err(error);
    }
    let mut wide = vec![Vec::new(); blocks.len()];
    place(blocks, placed, &mut wide, |placed, wide| {
        emit(blocks, placed, wide)
    })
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
            block.reserve_assembly(list.len(), 4 * list.len());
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
    let mut placed = Vec::with_capacity(blocks.len());
    for (i, (b, (_, ip))) in built.iter().zip(blocks).enumerate() {
        placed.push((Vec::new(), b.layout(i, *ip, &[])?));
    }
    for (i, b) in built.iter_mut().enumerate() {
        if let Err(error) = b.patch(i, &placed) {
            let refs: Vec<_> = built
                .iter()
                .zip(blocks)
                .map(|(b, (_, ip))| (b, *ip))
                .collect();
            relax(&refs, &mut placed, error)?;
            return Ok(placed);
        }
    }
    for (out, b) in placed.iter_mut().zip(built) {
        out.0 = b.data;
    }
    Ok(placed)
}

pub fn relocate(
    entries: &[impl BlockEntry],
    ip: u64,
) -> Result<(Vec<u8>, BlockLayout), BlockError> {
    let mut block = Block::from_entries(entries).0;
    let mut placed = [(Vec::new(), block.layout(0, ip, &[])?)];
    let bytes = match block.patch(0, &placed) {
        Ok(()) => block.data,
        Err(error) => {
            let mut out = Vec::new();
            block.relaxed(ip, &mut placed, &mut out, error)?;
            out
        }
    };
    let [(_, layout)] = placed;
    Ok((bytes, layout))
}

/// On error, `output` retains its original contents.
pub fn relocate_into(
    entries: &[impl BlockEntry],
    ip: u64,
    output: &mut Vec<u8>,
) -> Result<BlockLayout, BlockError> {
    Block::from_entries(entries).0.encode_into(ip, output)
}
