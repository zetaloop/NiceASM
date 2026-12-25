use core::ops::Range;

pub(crate) mod convert;
pub(crate) mod permute;
pub(crate) mod shift;

use super::{
    Access, Bitness, Effects, FlagEffects, Register, RegisterClass, RegisterInput, Runs, Snapshot,
    address::Kind,
    generated,
    memory::{Extent, Predicate, Selection},
};

pub(crate) type Inputs<'a> = Snapshot<&'a dyn Fn(RegisterInput) -> Option<u64>>;

/// Selected bit ranges of a named register, from least to most significant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegisterBits {
    mask: core::num::NonZeroU64,
    first: u16,
    unit: u16,
    stride: u16,
}

impl RegisterBits {
    fn range(r: Range<u16>) -> Self {
        Self {
            mask: core::num::NonZeroU64::MIN,
            first: r.start,
            unit: r.end - r.start,
            stride: r.end - r.start,
        }
    }

    fn masked(unit: u16, mask: u64) -> Option<Self> {
        Some(Self {
            mask: core::num::NonZeroU64::new(mask)?,
            first: 0,
            unit,
            stride: unit,
        })
    }

    /// Groups the selected bit intervals by width and stride.
    pub fn runs(self) -> impl Iterator<Item = Runs> {
        Runs::group(self.ranges())
    }

    pub fn ranges(self) -> impl Iterator<Item = Range<u32>> {
        let mut mask = self.mask.get();
        core::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let start = mask.trailing_zeros();
            let len = if self.stride == self.unit {
                let end = (mask | (mask - 1)).wrapping_add(1);
                mask &= end;
                end.trailing_zeros() - start
            } else {
                mask &= mask - 1;
                1
            };
            let first = u32::from(self.first) + start * u32::from(self.stride);
            Some(first..first + len * u32::from(self.unit))
        })
    }
}

/// An access relative to the enclosing register. `bits` is `None` for the entire register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegisterAccess {
    pub register: Register,
    pub access: Access,
    pub bits: Option<RegisterBits>,
}

impl RegisterAccess {
    pub(super) fn whole(register: Register, access: Access) -> Self {
        Self {
            register,
            access,
            bits: None,
        }
    }

    #[inline]
    fn enclosing(mut self, bitness: Bitness) -> Self {
        let register = self.register;
        self.register = register.enclosing(bitness);
        if self.register != register {
            let first = if register.class() == RegisterClass::GPR8H {
                8
            } else {
                0
            };
            if let Some(bits) = &mut self.bits {
                bits.first += first;
            } else {
                self.bits = register
                    .bit_size(bitness)
                    .map(|width| RegisterBits::range(first..first + width));
            }
        }
        self
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Whole,
    Bits(u16, u16),
    Outside(u16, u16),
}

impl Part {
    fn access(self, register: Register, width: u16, access: Access) -> Option<RegisterAccess> {
        let bits = match self {
            Self::Whole => None,
            Self::Bits(a, b) => (a != 0 || b != width).then_some(RegisterBits::range(a..b)),
            Self::Outside(a, b) => {
                let element_bits = b - a;
                let mask = (u64::MAX >> (64 - width / element_bits)) & !(1 << (a / element_bits));
                Some(RegisterBits::masked(element_bits, mask)?)
            }
        };
        Some(RegisterAccess {
            register,
            access,
            bits,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Piece {
    Read,
    Write,
    Upper,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Extension {
    None,
    Write,
    Upper,
}

#[derive(Clone, Copy)]
pub(crate) enum Span {
    Whole,
    Low(u16),
    High(u16),
    Lane(u16),
    Outside(u16),
}

impl Span {
    fn at(self, width: u16, selector: u64) -> Part {
        match self {
            Self::Whole => Part::Whole,
            Self::Low(bits) if bits >= width => Part::Whole,
            Self::Low(bits) => Part::Bits(0, bits),
            Self::High(start) => Part::Bits(start, width),
            Self::Lane(bits) | Self::Outside(bits) => {
                let start = (selector as u16 & (width / bits - 1)) * bits;
                if matches!(self, Self::Lane(_)) {
                    Part::Bits(start, start + bits)
                } else {
                    Part::Outside(start, start + bits)
                }
            }
        }
    }
}

pub(crate) struct FieldLayout {
    pub slot: u8,
    pub member: u8,
    pub count: u8,
    pub bank: Register,
    pub read: Span,
    pub write: Span,
    pub extension: Extension,
    pub merging: bool,
}

impl FieldLayout {
    pub(crate) fn register(&self, i: &super::Instruction) -> Register {
        let r = i.registers[usize::from(self.slot)];
        if self.count == 1 {
            return r;
        }
        let first = r.0 - (r.0 - self.bank.0) % u16::from(self.count);
        Register(first + u16::from(self.member))
    }
}

pub(crate) struct SavedRegister {
    pub register: Register,
    pub components: u32,
    pub bits: Option<Range<u16>>,
}

#[derive(Clone, Copy)]
pub(crate) enum MaskedPart {
    Base,
    Index,
    Segment(u8),
    Vector,
    Scatter(u8),
    ScatterHigh(u8),
    Selected(u8),
    Alternative,
    Destination,
    DataSegment,
    Data(u8),
    Element(u8),
    Merge(u8),
    Input(u8),
    Scalar(u8),
    Group(u8),
    Sign,
    Gather,
}

#[derive(Clone, Copy)]
pub(crate) enum Permutation {
    Index,
    Upper,
    Top,
    Other,
    Last,
}

#[derive(Clone, Copy)]
pub(crate) enum Mapping {
    Copy,
    Even,
    Odd,
    Compress,
    Expand,
}

impl Mapping {
    fn transfer(self, mask: u64) -> (u64, u64) {
        let packed = || !u64::MAX.checked_shl(mask.count_ones()).unwrap_or(0);
        match self {
            Self::Copy => (mask, mask),
            Self::Even => ((mask | (mask >> 1)) & 0x5555_5555_5555_5555, mask),
            Self::Odd => ((mask | (mask << 1)) & 0xaaaa_aaaa_aaaa_aaaa, mask),
            Self::Compress => (mask, packed()),
            Self::Expand => (packed(), mask),
        }
    }

    fn reads(self, selection: &Selection, all: u64, merge: bool, tied: bool) -> (u64, u64) {
        if selection.unknown == 0 {
            let (input, output) = self.transfer(selection.selected);
            let old = all & !output;
            let used = match (merge, tied) {
                (_, true) => input | old,
                (true, _) => old,
                _ => input,
            };
            return (used, used);
        }
        if !tied {
            return (0, if merge { all } else { self.transfer(all).0 });
        }
        // With tied operands, a lane supplied by one side for every mask is a definite input.
        let required = match self {
            Self::Compress => all.isolate_highest_one(),
            Self::Expand => 1,
            _ => self.transfer(all).0,
        };
        (required, all)
    }
}

#[derive(Default)]
enum Cached {
    #[default]
    Empty,
    Flags(FlagEffects),
    Hash(super::memory::HashInput),
    Cipher(super::memory::Cipher),
    Components(u64),
    Far(super::far::Far, u8),
    Selection(Selection),
    Tables(permute::Tables),
    Last(Register, RegisterBits),
    Shuffle(permute::Reads),
    Bits(permute::Bits),
    Shift(shift::Reads),
    Convert(convert::Reads),
}

#[derive(Default)]
struct Resolved {
    cached: Cached,
    base_read: bool,
    index_read: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum VectorInput {
    Shift,
    Convert(u8, u8, convert::Conversion),
    Shuffle(u8, u8, permute::Shuffle),
    BitSelect(u8),
}

// A fixed register occupies the same two payload bytes as a mask rule and its part.
#[derive(Clone, Copy)]
#[repr(Rust, packed)]
pub(crate) struct Fixed(pub Register);

#[derive(Clone, Copy)]
pub(crate) enum Source {
    Operand(u8),
    DataOperand(u8),
    DataReg(Fixed),
    TestBit(u8),
    BytePair(u8),
    Enclosing(u8),
    Field(u8, Piece),
    Base,
    LeaBase(u8),
    Index(u8),
    Segment(u8),
    Masked(u8, u8),
    Permute(Permutation),
    Vector(u8),
    Reg(Fixed),
    Element(u8),
    Upper(Fixed),
    Status(u8),
    RestoreFlags(Fixed),
    Saved(u8),
    When(u8),
    Stack,
    StackBase,
    CallBase,
    StackOperand(u8),
    StackReg(Fixed),
    StackSegment(u8),
    Frame,
    DataSegment,
    Mask,
    Mxcsr,
    Flags,
    Bits(u8),
    Hash(Fixed),
    Cipher(Fixed),
    TlbSync,
    Far,
}

impl Effects<'_> {
    pub(crate) fn address_size(self) -> Bitness {
        self.instruction.address_size().unwrap_or(self.env.code)
    }

    #[inline]
    fn data(
        self,
        data: Register,
        access: Access,
        resolved: &mut Resolved,
    ) -> Option<RegisterAccess> {
        let i = self.instruction;
        let root = data.enclosing(self.env.code);
        let (reg, read) = if i.base.enclosing(self.env.code) == root {
            (i.base, &mut resolved.base_read)
        } else if i.index.enclosing(self.env.code) == root {
            (i.index, &mut resolved.index_read)
        } else {
            return Some(RegisterAccess::whole(data, access));
        };
        // A scaled index loses at most three bits, so a narrower GPR still fits.
        let access = if reg.bit_size(self.env.code) > data.bit_size(self.env.code) {
            match access {
                Access::Read => return None,
                Access::ReadWrite => Access::Write,
                Access::ReadConditionalWrite => Access::ConditionalWrite,
                _ => unreachable!(),
            }
        } else {
            *read = true;
            access
        };
        Some(RegisterAccess::whole(data, access))
    }

    fn index_width(&self, limit: u8) -> (Kind, u16) {
        let i = self.instruction;
        let (kind, size) = i.address_form(self.env.code);
        let width = u16::from(size.bits().min(limit) - i.scale_bits());
        (kind, width)
    }

    #[inline]
    fn index(&self, access: Access, limit: u8, lanes: u64) -> Option<RegisterAccess> {
        let i = self.instruction;
        let register = i.index;
        if register == Register::INVALID || register == i.base || lanes == 0 {
            return None;
        }
        let (kind, width) = self.index_width(limit);
        if kind == Kind::Base {
            return Some(RegisterAccess::whole(register, access));
        }
        if let Kind::Vector(bytes) = kind {
            let stride = u16::from(bytes) * 8;
            let mut bits = RegisterBits::masked(width.min(stride), lanes)?;
            bits.stride = stride;
            return Some(RegisterAccess {
                register,
                access,
                bits: Some(bits),
            });
        }
        Part::Bits(0, width).access(register, register.bit_size(self.env.code)?, access)
    }

    fn field(self, index: u8, piece: Piece, base: Access) -> Option<RegisterAccess> {
        let f = &generated::effects::FIELDS[usize::from(index)];
        let i = self.instruction;
        let register = f.register(i);
        let access = i.access(base, f.merging, false);
        let dest = if f.extension == Extension::None {
            register
        } else {
            register.enclosing(self.env.code)
        };
        let width = register.bit_size(self.env.code).unwrap_or(0);
        let rpart = f.read.at(width, i.values[0]);
        let wpart = f.write.at(width, i.values[0]);
        let merge = access == Access::ReadConditionalWrite && !base.may_read();
        let read = match access {
            _ if merge => Access::ConditionalRead,
            Access::ConditionalRead | Access::ConditionalReadWrite => Access::ConditionalRead,
            _ => Access::Read,
        };
        let write = match access {
            Access::ConditionalWrite | Access::ReadConditionalWrite => Access::ConditionalWrite,
            _ => Access::Write,
        };
        let combined = access.may_read() && dest == register && rpart == wpart && !merge;
        let upper = dest != register
            && f.extension == Extension::Upper
            && write == Access::ConditionalWrite;
        match piece {
            Piece::Read if access.may_read() => {
                rpart.access(register, width, if combined { access } else { read })
            }
            Piece::Write if !combined && access.may_write() => {
                if dest == register || upper {
                    wpart.access(register, width, write)
                } else {
                    Some(RegisterAccess::whole(dest, write))
                }
            }
            Piece::Upper if upper => {
                let end = dest.bit_size(self.env.code)?;
                Part::Bits(width, end).access(dest, end, Access::Write)
            }
            _ => None,
        }
    }

    pub(super) fn status_register(self) -> Register {
        if self.env.code == Bitness::Bits64 {
            Register::RFLAGS
        } else {
            Register::EFLAGS
        }
    }

    pub(crate) fn register_span(
        &self,
        (start, count, bounds): (u16, u8, bool),
        input: Option<&Inputs<'_>>,
    ) -> Range<usize> {
        let start = usize::from(start);
        let count = usize::from(count);
        let end = start + count;
        if !bounds || self.env.mpx == Some(false) || self.instruction.repeat_prefix() == 2 {
            return start..end;
        }
        // SDM vol. 1, table E-4: bit 1 of the active BNDCFGx preserves all four registers.
        match input.and_then(|v| (v.read)(RegisterInput::BoundsConfig)) {
            Some(v) if v & 2 != 0 => start..end,
            Some(_) if self.env.mpx == Some(true) => {
                let start = end + 4;
                start..start + count + 4
            }
            _ => start..end + 4,
        }
    }

    fn element(&self, slot: u8, active: u8) -> Option<(Register, bool)> {
        let regs = &self.instruction.registers;
        let slot = usize::from(slot);
        let reg = regs[slot];
        if regs[..slot].contains(&reg) {
            return None;
        }
        let input = slot != 0
            || regs
                .iter()
                .enumerate()
                .any(|(j, &r)| active & (1 << j) != 0 && reg == r);
        Some((reg, input))
    }

    #[inline(never)]
    fn masked(
        &self,
        test: u8,
        part: MaskedPart,
        access: Access,
        resolved: &mut Resolved,
        read: Option<&dyn Fn(RegisterInput) -> Option<u64>>,
    ) -> Option<RegisterAccess> {
        let i = self.instruction;
        let extent = generated::effects::EXTENTS[usize::from(test)];
        let selection = match resolved.cached {
            Cached::Selection(s) => s,
            _ => {
                let s = extent.selection(i, self.status_register(), read);
                resolved.cached = Cached::Selection(s);
                s
            }
        };
        let lanes = if access == Access::Read {
            selection.selected
        } else {
            selection.unknown
        };
        let register = match part {
            MaskedPart::Element(row) => {
                let (slot, active, span) = &generated::effects::ELEMENTS[usize::from(row)];
                let (reg, input) = self.element(*slot, *active)?;
                let keep = *slot == 0 && !i.zeroing();
                let count = match extent {
                    Extent::Predicated(n) | Extent::Elements(_, _, n, _) => n,
                    _ => unreachable!(),
                };
                let all = u64::MAX >> (64 - count);
                let mask = match (input, keep) {
                    (true, true) => all,
                    (true, false) => selection.selected | selection.unknown,
                    (false, true) => all & !selection.selected,
                    (false, false) => return None,
                };
                let stride = reg.bit_size(self.env.code)? / u16::from(count);
                let range = span.clone().unwrap_or(0..stride);
                let mut bits = RegisterBits::masked(range.end - range.start, mask)?;
                bits.first = range.start;
                bits.stride = stride;
                return Some(RegisterAccess {
                    register: reg,
                    access: if input != keep && selection.unknown != 0 {
                        Access::ConditionalRead
                    } else {
                        Access::Read
                    },
                    bits: (mask != all || span.is_some()).then_some(bits),
                });
            }
            MaskedPart::Selected(n) => {
                let active = selection.active();
                let r = i.registers[usize::from(n)];
                if active == Some(false) || (active.is_none() && n == 2 && i.registers[1] == r) {
                    return None;
                }
                let mut input = self.data(r, Access::Read, resolved)?;
                if active.is_none() {
                    input.access = Access::ConditionalRead;
                }
                return Some(input);
            }
            MaskedPart::Alternative => {
                let r = i.registers[1];
                if let Some(active) = selection.active() {
                    return (!active && access == Access::Read)
                        .then_some(RegisterAccess::whole(r, access));
                }
                // The false input can also supply all or part of the true input's address.
                let bitness = self.env.code;
                let root = r.enclosing(bitness);
                let width = r.bit_size(bitness)?;
                let other = if i.registers[2] == r {
                    width
                } else if i.base.enclosing(bitness) == root {
                    resolved.base_read = true;
                    i.base.bit_size(bitness)?
                } else if i.index.enclosing(bitness) == root {
                    resolved.index_read = true;
                    self.index_width(64).1
                } else {
                    0
                };
                let common = width.min(other);
                let (lo, hi) = if access == Access::Read {
                    (0, common)
                } else {
                    (common, width.max(other))
                };
                if lo == hi {
                    return None;
                }
                return Part::Bits(lo, hi).access(root, root.bit_size(bitness)?, access);
            }
            MaskedPart::Sign => {
                let Extent::Elements(Predicate::Operand(n), bytes, count, _) = extent else {
                    unreachable!()
                };
                let stride = u16::from(bytes) * 8;
                let mut bits = RegisterBits::masked(1, u64::MAX >> (64 - count))?;
                bits.first = stride - 1;
                bits.stride = stride;
                return Some(RegisterAccess {
                    register: i.registers[usize::from(n)],
                    access,
                    bits: Some(bits),
                });
            }
            MaskedPart::Gather => {
                let Extent::Elements(_, bytes, count, _) = extent else {
                    unreachable!()
                };
                let mask = if access == Access::Read {
                    (u64::MAX >> (64 - count)) & !(selection.selected | selection.unknown)
                } else {
                    selection.unknown
                };
                let register = i.registers[0];
                let unit = u16::from(bytes) * 8;
                let bits = RegisterBits::masked(unit, mask)?;
                let whole = mask.trailing_ones() * u32::from(unit)
                    == u32::from(register.bit_size(self.env.code)?);
                return Some(RegisterAccess {
                    register,
                    access,
                    bits: (!whole).then_some(bits),
                });
            }
            MaskedPart::Base if resolved.base_read => return None,
            MaskedPart::Index if resolved.index_read => return None,
            MaskedPart::Base => i.base,
            MaskedPart::Index => i.index,
            MaskedPart::Segment(n) => i.address(n.into(), self.env)?.segment(),
            MaskedPart::Destination => {
                [Register::DI, Register::EDI, Register::RDI][self.address_size() as usize]
            }
            MaskedPart::DataSegment => match i.segment() {
                r @ (Register::FS | Register::GS) => r,
                _ if self.env.code == Bitness::Bits64 => return None,
                Register::INVALID => Register::DS,
                r => r,
            },
            MaskedPart::Vector => return self.index(access, 64, lanes),
            MaskedPart::Scatter(slot) | MaskedPart::ScatterHigh(slot) => {
                let mut index = self.index(access, 64, lanes)?;
                let high = matches!(part, MaskedPart::ScatterHigh(_));
                let data = i.registers[usize::from(slot)];
                if data.enclosing(self.env.code) != i.index.enclosing(self.env.code) {
                    return (!high).then_some(index);
                }
                let Extent::Elements(_, bytes, _, _) = extent else {
                    unreachable!()
                };
                let width = u16::from(bytes) * 8;
                let mut bits = index.bits?;
                if width == bits.stride {
                    return None;
                }
                // Each slice of a wide index belongs to a different data element.
                bits.first = if high { width } else { 0 };
                bits.unit = bits.unit.saturating_sub(bits.first).min(width);
                if bits.unit == 0 {
                    return None;
                }
                let mut remaining = lanes;
                let mut mask = 0;
                while remaining != 0 {
                    let lane = remaining.trailing_zeros() as u16;
                    let element = (lane * bits.stride + bits.first) / width;
                    if lanes & (1 << element) == 0 {
                        mask |= 1 << lane;
                    }
                    remaining &= remaining - 1;
                }
                bits.mask = core::num::NonZeroU64::new(mask)?;
                index.bits = Some(bits);
                return Some(index);
            }
            MaskedPart::Group(row) => {
                let register = generated::effects::FIELDS[usize::from(row)].register(i);
                if register == i.registers[0] {
                    return None;
                }
                let bits = RegisterBits::masked(32, selection.selected | selection.unknown)?;
                return Some(RegisterAccess {
                    register,
                    access: if selection.unknown == 0 {
                        Access::Read
                    } else {
                        Access::ConditionalRead
                    },
                    bits: Some(bits),
                });
            }
            MaskedPart::Scalar(slot) => {
                let slot = usize::from(slot);
                let register = i.registers[slot];
                if i.registers[..slot].contains(&register) {
                    return None;
                }
                let (inputs, upper, low) = generated::effects::scalar(i.code());
                let pass = if register == i.registers[upper] {
                    !low
                } else {
                    0
                };
                let mut on = pass;
                for (bits, &source) in inputs.into_iter().zip(&i.registers) {
                    if source == register {
                        on |= bits;
                    }
                }
                let off = if slot == 0 && !i.zeroing() {
                    pass | low
                } else {
                    pass
                };
                let mask = match (selection.active(), access) {
                    (Some(true), Access::Read) => on,
                    (Some(false), Access::Read) => off,
                    (None, Access::Read) => on & off,
                    (None, _) => on ^ off,
                    _ => return None,
                };
                return Some(RegisterAccess {
                    register,
                    access,
                    bits: Some(RegisterBits::masked(16, mask.into())?),
                });
            }
            MaskedPart::Input(row) | MaskedPart::Merge(row) => {
                let (mapping, unit, count, slot) = generated::effects::MOVES[usize::from(row)];
                let source = i.registers[usize::from(slot)];
                // BLEND takes inactive elements from its first source, moves from the old result.
                let inactive = i.registers[usize::from(slot) - 1];
                let merge = matches!(part, MaskedPart::Merge(_));
                let zeroing = i.zeroing();
                if merge && (source == inactive || zeroing) {
                    return None;
                }
                let all = u64::MAX >> (64 - count);
                let (required, possible) =
                    mapping.reads(&selection, all, merge, source == inactive && !zeroing);
                let mask = if access == Access::Read {
                    required
                } else {
                    possible & !required
                };
                let register = if merge { inactive } else { source };
                let bits = RegisterBits::masked(unit.into(), mask)?;
                return Some(RegisterAccess {
                    register,
                    access,
                    bits: (mask != all || count == 1).then_some(bits),
                });
            }
            MaskedPart::Data(row) => {
                let (slot, stride, unit, block) = generated::effects::SOURCES[usize::from(row)];
                let register = i.registers[usize::from(slot)];
                let mut bits = RegisterBits::masked(unit.into(), lanes)?;
                bits.stride = stride.into();
                // A tied vector mask already reads each sign bit, even for inactive elements.
                if let Extent::Elements(Predicate::Operand(n), _, _, _) = extent
                    && i.registers[usize::from(n)] == register
                {
                    bits.unit -= 1;
                }
                let width = register.bit_size(self.env.code)?;
                bits.first = (i.values[0] as u16).wrapping_mul(block) & (width - 1);
                let whole = bits.stride == bits.unit
                    && lanes.trailing_ones() * u32::from(bits.unit) == u32::from(width);
                return Some(RegisterAccess {
                    register,
                    access,
                    bits: (!whole).then_some(bits),
                });
            }
        };
        let access = match selection.active() {
            // MASKMOV may still perform address checks with no active bytes.
            Some(false) if matches!(part, MaskedPart::Destination | MaskedPart::DataSegment) => {
                Access::ConditionalRead
            }
            Some(false) => return None,
            None => Access::ConditionalRead,
            Some(true) => Access::Read,
        };
        if matches!(part, MaskedPart::Index) {
            return self.index(access, 64, 1);
        }
        (register != Register::INVALID).then(|| RegisterAccess::whole(register, access))
    }

    #[inline(always)]
    fn resolve<V: super::RegisterValues>(
        &self,
        entries: &mut core::slice::Iter<'_, (Source, Access)>,
        resolved: &mut Resolved,
        values: Option<&V>,
    ) -> Option<RegisterAccess> {
        let current = entries.clone();
        let &(s, a) = entries.next()?;
        let i = self.instruction;
        let r = match s {
            Source::Operand(n) => i.registers[usize::from(n)],
            Source::DataOperand(n) => return self.data(i.registers[usize::from(n)], a, resolved),
            Source::DataReg(Fixed(r)) => return self.data(r, a, resolved),
            Source::Enclosing(n) => i.registers[usize::from(n)].enclosing(self.env.code),
            Source::Reg(Fixed(r)) => r,
            Source::Stack => self.stack_register(),
            Source::StackBase
            | Source::CallBase
            | Source::StackOperand(_)
            | Source::StackReg(_)
            | Source::StackSegment(_) => {
                return self.stack_input(s, a);
            }
            Source::Base if resolved.base_read => return None,
            Source::Index(_) if resolved.index_read => return None,
            Source::Base => i.base,
            Source::Index(limit) => return self.index(a, limit, 1),
            Source::Segment(_) | Source::DataSegment if self.env.code == Bitness::Bits64 => {
                match i.segment() {
                    r @ (Register::FS | Register::GS) => r,
                    _ => return None,
                }
            }
            Source::Segment(n) => i.address(usize::from(n), self.env)?.segment(),
            Source::Masked(test, part) => {
                let read = |q| values.and_then(|v| v.read(q));
                let part = generated::effects::PARTS[usize::from(part)];
                return self.masked(test, part, a, resolved, V::PROVIDED.then_some(&read));
            }
            Source::Permute(part) => {
                let read = |q| values.and_then(|v| v.read(q));
                return self.permute(part, a, &mut resolved.cached, V::PROVIDED.then_some(&read));
            }
            Source::Vector(row) => {
                let read = |q| values.and_then(|v| v.read(q));
                let input = V::PROVIDED.then_some(&read as &dyn Fn(_) -> _);
                let cache = &mut resolved.cached;
                if let Cached::Last(register, bits) = *cache {
                    return Some(RegisterAccess {
                        register,
                        access: Access::Read,
                        bits: Some(bits),
                    });
                }
                let access = match generated::effects::VECTORS[usize::from(row)] {
                    VectorInput::Shift => self.shift(cache, input),
                    VectorInput::Convert(from, to, kind) => {
                        self.convert(from, to, kind, cache, input)
                    }
                    VectorInput::Shuffle(unit, first, kind) => {
                        self.shuffle(unit, first, kind, cache, input)
                    }
                    VectorInput::BitSelect(width) => self.bit_select(width, cache, input),
                }?;
                if !matches!(cache, Cached::Empty) {
                    *entries = current;
                }
                return Some(access);
            }
            Source::DataSegment => match i.segment() {
                Register::INVALID => Register::DS,
                r => r,
            },
            Source::Far => {
                let access = self.far_register(&mut resolved.cached)?;
                *entries = current;
                return Some(access);
            }
            Source::Status(mask) => {
                return Some(RegisterAccess {
                    register: self.status_register(),
                    bits: RegisterBits::masked(
                        1,
                        generated::effects::MASKS[usize::from(mask)].into(),
                    ),
                    access: a,
                });
            }
            _ => return self.derived_register(s, a, resolved, values),
        };
        (r != Register::INVALID).then_some(RegisterAccess::whole(r, a))
    }

    #[inline]
    fn derived_register(
        &self,
        s: Source,
        mut a: Access,
        resolved: &mut Resolved,
        values: Option<&impl super::RegisterValues>,
    ) -> Option<RegisterAccess> {
        let i = self.instruction;
        let mut bits = None;
        let r = match s {
            Source::TestBit(width) => {
                let (base, index) = (i.registers[0], i.registers[1]);
                let width = u16::from(width);
                // The index already supplies its low bits when both operands coincide.
                let first = if base == index {
                    width.ilog2() as u16
                } else {
                    0
                };
                let part = match values.and_then(|v| v.read(RegisterInput::Register(index))) {
                    Some(value) => {
                        let bit = value as u16 & (width - 1);
                        if bit < first {
                            return None;
                        }
                        Part::Bits(bit, bit + 1)
                    }
                    None => {
                        a = Access::ConditionalRead;
                        Part::Bits(first, width)
                    }
                };
                return part.access(base, width, a);
            }
            Source::BytePair(n) => {
                return Some(RegisterAccess {
                    register: i.registers[usize::from(n)].enclosing(self.env.code),
                    access: a,
                    bits: Some(RegisterBits::range(0..16)),
                });
            }
            Source::LeaBase(limit) => {
                let width = i.base.bit_size(self.env.code)?;
                return Part::Bits(0, width.min(limit.into())).access(i.base, width, a);
            }
            Source::When(index) => return self.guarded_register(index, a),
            Source::Bits(index) => {
                let (r, first, end) = generated::effects::RANGES[usize::from(index)];
                bits = Some(RegisterBits::range(first.into()..end.into()));
                r
            }
            Source::Cipher(Fixed(r)) => {
                if !matches!(resolved.cached, Cached::Cipher(_)) {
                    resolved.cached = Cached::Cipher(self.cipher(values));
                }
                let Cached::Cipher(c) = resolved.cached else {
                    unreachable!()
                };
                use Register as R;
                let required = match (r, a) {
                    (R::CX | R::ECX | R::RCX, Access::Read) => {
                        return Some(RegisterAccess::whole(r, a));
                    }
                    (R::DX | R::EDX | R::RDX, _) => c.iv(),
                    (R::DI | R::EDI | R::RDI, Access::Write) => c.mac().map(|v| !v),
                    (R::AX | R::EAX | R::RAX, _) => {
                        bits = Some(RegisterBits::masked(1, c.control_bits(a))?);
                        return Some(RegisterAccess {
                            register: r,
                            access: a,
                            bits,
                        });
                    }
                    _ => Some(true),
                };
                match super::environment::and(c.active, required) {
                    Some(false) => return None,
                    None if a == Access::Read => a = Access::ConditionalRead,
                    None => a = Access::ConditionalWrite,
                    Some(true) => (),
                }
                r
            }
            Source::Hash(Fixed(r)) => {
                if !matches!(resolved.cached, Cached::Hash(_)) {
                    resolved.cached = Cached::Hash(self.hash_input(values));
                }
                let Cached::Hash(h) = &resolved.cached else {
                    unreachable!()
                };
                use Register as R;
                let active = match (r, a) {
                    (R::SI | R::ESI | R::RSI, _) => h.data,
                    (R::DI | R::EDI | R::RDI | R::ES, _) => h.digest,
                    (R::CX | R::ECX | R::RCX, Access::Write) => {
                        super::environment::and(h.digest, h.blocks)
                    }
                    (R::AX | R::EAX | R::RAX, Access::Write) if i.code() == super::Code::SM3 => {
                        super::environment::and(h.digest, h.blocks.map(|v| !v))
                    }
                    // Nano preserves the block-mode sentinel; Zhaoxin clears it.
                    (_, Access::Write) if h.blocks != Some(false) && h.digest != Some(false) => {
                        None
                    }
                    (_, Access::Write) => h.digest,
                    _ => Some(true),
                };
                match active {
                    Some(false) => return None,
                    None if a == Access::Read => a = Access::ConditionalRead,
                    None => a = Access::ConditionalWrite,
                    Some(true) => (),
                }
                r
            }
            Source::TlbSync => {
                // AMD APM Vol. 2 §3.1.7: EFER.EnhancedTlbi enables the IOMMU operand.
                match values.and_then(|v| v.read(RegisterInput::Msr(0xc000_0080))) {
                    Some(efer) if efer & (1 << 24) == 0 => return None,
                    None => a = Access::ConditionalRead,
                    _ => {}
                }
                bits = Some(RegisterBits::range(0..1));
                Register::AL
            }
            Source::RestoreFlags(Fixed(r)) => {
                bits = Some(RegisterBits::masked(
                    1,
                    self.flag_effects(values).written.into(),
                )?);
                r
            }
            Source::Upper(Fixed(r)) => {
                let register = r.enclosing(self.env.code);
                return Some(RegisterAccess {
                    register,
                    access: a,
                    bits: Some(RegisterBits::range(
                        r.bit_size(self.env.code).unwrap()
                            ..register.bit_size(self.env.code).unwrap(),
                    )),
                });
            }
            Source::Frame => [Register::BP, Register::EBP, Register::RBP][self.env.stack as usize],
            Source::Mask => {
                let register = i.opmask()?;
                if a == Access::Read {
                    let width = u16::from(generated::effects::lane_count(i.code()));
                    bits = (width < 64).then(|| RegisterBits::range(0..width));
                }
                register
            }
            Source::Mxcsr => {
                if i.suppress_exceptions() {
                    a = Access::Read
                }
                Register::MXCSR
            }
            Source::Element(row) => {
                let &(slot, active, _) = &generated::effects::ELEMENTS[usize::from(row)];
                let (register, input) = self.element(slot, active)?;
                if !input {
                    return None;
                }
                register
            }
            Source::Field(row, piece) => return self.field(row, piece, a),
            Source::Saved(n) => {
                let components = match resolved.cached {
                    Cached::Components(mask) => mask,
                    _ => {
                        let mask = values.map_or(u64::MAX, |v| self.selected_components(v));
                        resolved.cached = Cached::Components(mask);
                        mask
                    }
                };
                return Self::component(n, a, components);
            }
            Source::Flags => {
                let f = match resolved.cached {
                    Cached::Flags(f) => f,
                    _ => {
                        let f = self.flag_effects(values);
                        resolved.cached = Cached::Flags(f);
                        f
                    }
                };
                let mask = match a {
                    Access::Read => f.read,
                    Access::Write => f.modified() & !f.conditional,
                    Access::ConditionalWrite => f.conditional,
                    _ => unreachable!(),
                };
                return Some(RegisterAccess {
                    register: self.status_register(),
                    access: a,
                    bits: Some(RegisterBits::masked(1, mask.into())?),
                });
            }
            _ => unreachable!(),
        };
        (r != Register::INVALID).then_some(RegisterAccess {
            register: r,
            access: a,
            bits,
        })
    }

    #[inline(never)]
    fn far_register(self, cache: &mut Cached) -> Option<RegisterAccess> {
        use super::far::Shadow;
        use Access::{ConditionalRead, Read};
        use Register as R;
        if !matches!(cache, Cached::Far(..)) {
            *cache = Cached::Far(self.far(), 0);
        }
        let Cached::Far(far, next) = cache else {
            unreachable!()
        };
        let long = self.env.code == Bitness::Bits64;
        let ip = if long { R::RIP } else { R::EIP };
        // The address of an indirect operand can already consume part of the return IP.
        let base = match self.instruction.base {
            R::RIP => 8,
            R::EIP => 4,
            _ => 0,
        };
        let width = if long { 8 } else { 4 };
        loop {
            let n = *next;
            *next += 1;
            let (register, access) = match n {
                0 | 1 => {
                    let low = if n == 0 { base } else { base.max(far.ip.min) };
                    let high = if n == 0 { far.ip.min } else { far.ip.max }.min(width);
                    if low >= high {
                        continue;
                    }
                    let access = if n == 0 { Read } else { ConditionalRead };
                    return Part::Bits(u16::from(low) * 8, u16::from(high) * 8).access(
                        ip,
                        u16::from(width) * 8,
                        access,
                    );
                }
                2 if far.ip.max != 0
                    && (long
                        || !self.instruction.memory_operand(0)
                        || self.instruction.segment() != R::CS) =>
                {
                    (R::CS, far.ip.read())
                }
                3 if far.switched.max != 0 && long => (R::SS, far.switched.read()),
                4 if far.switched.max != 0 => (R::SS, far.switched.write()),
                5 if far.possible_tss != 0 || far.task.max != 0 => (
                    R::TR,
                    if far.switched.min != 0 || far.task.min != 0 {
                        Read
                    } else {
                        ConditionalRead
                    },
                ),
                6 | 7 => {
                    let effect =
                        far.shadow
                            .effect(if n == 6 { Shadow::READ } else { Shadow::WRITE });
                    if effect.max == 0 {
                        continue;
                    }
                    (
                        R::SSP,
                        if n == 6 {
                            effect.read()
                        } else {
                            effect.write()
                        },
                    )
                }
                0..=5 => continue,
                _ => return None,
            };
            return Some(RegisterAccess::whole(register, access));
        }
    }

    fn guarded_register(self, index: u8, access: Access) -> Option<RegisterAccess> {
        let (source, tests) = generated::effects::GUARDED[usize::from(index)];
        let access = self.qualify(tests, access)?;
        let r = match source {
            Source::Operand(n) => self.instruction.registers[usize::from(n)],
            Source::Enclosing(n) => {
                self.instruction.registers[usize::from(n)].enclosing(self.env.code)
            }
            Source::Reg(Fixed(r)) => r,
            Source::Stack => self.stack_register(),
            Source::Flags => {
                return Some(RegisterAccess {
                    register: self.status_register(),
                    access,
                    bits: Some(RegisterBits::masked(1, self.flags().read.into())?),
                });
            }
            _ => unreachable!(),
        };
        (r != Register::INVALID).then(|| RegisterAccess::whole(r, access))
    }

    fn stack_register(self) -> Register {
        [Register::SP, Register::ESP, Register::RSP][self.env.stack as usize]
    }

    fn stack_input(self, source: Source, access: Access) -> Option<RegisterAccess> {
        let i = self.instruction;
        let r = match source {
            Source::StackSegment(n) => {
                let seg = i.address(n.into(), self.env)?.segment();
                if seg == Register::SS {
                    return None;
                }
                seg
            }
            Source::CallBase if matches!(i.base, Register::RIP | Register::EIP) => return None,
            Source::StackBase | Source::CallBase => i.base,
            Source::StackOperand(n) => i.registers[usize::from(n)],
            Source::StackReg(Fixed(r)) => r,
            _ => unreachable!(),
        };
        if r.enclosing(Bitness::Bits64) == Register::RSP {
            let start = self.env.stack.bits().into();
            let end = r.bit_size(self.env.code)?;
            return (start < end).then(|| RegisterAccess {
                register: r,
                access,
                bits: Some(RegisterBits::range(start..end)),
            });
        }
        (r != Register::INVALID).then(|| RegisterAccess::whole(r, access))
    }

    fn component(index: u8, access: Access, mask: u64) -> Option<RegisterAccess> {
        let saved = &generated::effects::SAVED[usize::from(index)];
        (mask & u64::from(saved.components) != 0).then(|| RegisterAccess {
            register: saved.register,
            access,
            bits: saved.bits.clone().map(RegisterBits::range),
        })
    }

    fn selected_components(self, values: &impl super::RegisterValues) -> u64 {
        match self.saved_state().map(|s| s.resource) {
            Some(super::StateResource::ExtendedState(m)) => m.selection(values).1,
            _ => 0,
        }
    }
}

impl<V: super::RegisterValues> Effects<'_, V> {
    /// Explicit and implicit accesses, including address inputs, relative to [`Register::enclosing`].
    #[inline]
    pub fn registers(&self) -> impl Iterator<Item = RegisterAccess> {
        let e = self.context();
        let values = V::PROVIDED.then_some(&self.values);
        let mut resolved = Resolved::default();
        let read = |input| self.values.read(input);
        let input = values.map(|v| Inputs {
            read: &read,
            selector: v.selector(),
        });
        let mut entries = generated::effects::registers(e, input.as_ref()).iter();
        core::iter::from_fn(move || {
            while entries.len() != 0 {
                if let Some(r) = e.resolve(&mut entries, &mut resolved, values) {
                    return Some(r);
                }
            }
            None
        })
        .map(move |r| r.enclosing(e.env.code))
    }

    /// Named registers in selected save/restore components. Component numbers follow CPUID leaf 0DH.
    pub fn saved_registers(&self, components: u64) -> impl Iterator<Item = RegisterAccess> {
        let e = self.context();
        let components = if V::PROVIDED {
            components & e.selected_components(&self.values)
        } else {
            components
        };
        generated::effects::registers(e, None)
            .iter()
            .filter_map(move |&(s, a)| match s {
                Source::Saved(n) => Effects::component(n, a, components),
                _ => None,
            })
            .map(move |a| a.enclosing(e.env.code))
    }
}
