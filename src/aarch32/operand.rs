use super::{AddressForm, Error, FloatImm, Imm, Instruction, ItState, Memory, SysReg, Writeback};
use core::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Register {
    R0,
    R1,
    R2,
    R3,
    R4,
    R5,
    R6,
    R7,
    R8,
    R9,
    R10,
    R11,
    R12,
    SP,
    LR,
    PC,
}

impl Register {
    pub const fn from_name(name: &str) -> Option<Self> {
        let index = match name.as_bytes() {
            [b'r' | b'R', n @ b'0'..=b'9'] => *n - b'0',
            [b'r' | b'R', b'1', n @ b'0'..=b'5'] => 10 + *n - b'0',
            _ if name.eq_ignore_ascii_case("sp") => 13,
            _ if name.eq_ignore_ascii_case("lr") => 14,
            _ if name.eq_ignore_ascii_case("pc") => 15,
            _ => return None,
        };
        Some(Self::ALL[index as usize])
    }

    /// Marks the base of a multiple transfer for writeback (`Rn!`).
    pub const fn writeback(self) -> Operand {
        Operand::Writeback(self)
    }

    pub const ALL: [Self; 16] = [
        Self::R0,
        Self::R1,
        Self::R2,
        Self::R3,
        Self::R4,
        Self::R5,
        Self::R6,
        Self::R7,
        Self::R8,
        Self::R9,
        Self::R10,
        Self::R11,
        Self::R12,
        Self::SP,
        Self::LR,
        Self::PC,
    ];

    pub const fn name(self) -> &'static str {
        [
            "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp",
            "lr", "pc",
        ][self as usize]
    }

    pub fn all() -> impl ExactSizeIterator<Item = Self> {
        Self::ALL.into_iter()
    }
}

impl fmt::Display for Register {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

impl ShiftKind {
    pub const fn from_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("lsl") {
            Some(Self::Lsl)
        } else if name.eq_ignore_ascii_case("lsr") {
            Some(Self::Lsr)
        } else if name.eq_ignore_ascii_case("asr") {
            Some(Self::Asr)
        } else if name.eq_ignore_ascii_case("ror") {
            Some(Self::Ror)
        } else {
            None
        }
    }

    pub(super) const ALL: [Self; 4] = [Self::Lsl, Self::Lsr, Self::Asr, Self::Ror];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Shift {
    Immediate(ShiftKind, u8),
    Register(ShiftKind, Register),
    Rrx,
}

impl Shift {
    pub(super) fn decode(kind: ShiftKind, amount: u8) -> Self {
        match (kind, amount) {
            (ShiftKind::Ror, 0) => Self::Rrx,
            (ShiftKind::Lsr | ShiftKind::Asr, 0) => Self::Immediate(kind, 32),
            _ => Self::Immediate(kind, amount),
        }
    }

    pub(super) fn immediate(self) -> Result<(ShiftKind, u8), Error> {
        match self {
            Self::Rrx => Ok((ShiftKind::Ror, 0)),
            Self::Immediate(k, n) if Self::decode(k, n & 31) == self => Ok((k, n & 31)),
            _ => Err(Error::Operand),
        }
    }

    pub(super) fn write(&self, f: &mut impl fmt::Write) -> fmt::Result {
        let (Self::Immediate(kind, _) | Self::Register(kind, _)) = self else {
            return f.write_str("rrx");
        };
        f.write_str(["lsl ", "lsr ", "asr ", "ror "][*kind as usize])?;
        match self {
            Self::Register(_, r) => f.write_str(r.name()),
            Self::Immediate(_, n) => write!(f, "#{n}"),
            Self::Rrx => unreachable!(),
        }
    }
}

impl fmt::Display for Shift {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(f)
    }
}

impl From<Shift> for Operand {
    fn from(s: Shift) -> Self {
        Self::Shift(s)
    }
}

/// Inclusive endpoints of a bit field in a general-purpose register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BitRange {
    pub lsb: u8,
    pub msb: u8,
}

impl BitRange {
    pub const fn valid(self) -> bool {
        self.lsb <= self.msb && self.msb < 32
    }
}

impl From<BitRange> for Operand {
    fn from(bits: BitRange) -> Self {
        Self::Bits(bits)
    }
}

/// Scope and access types selected by a data barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Barrier(pub(super) u8);

impl Barrier {
    pub const fn bits(self) -> u8 {
        self.0
    }
}

impl From<Barrier> for Operand {
    fn from(value: Barrier) -> Self {
        Self::Barrier(value)
    }
}

/// Current or saved program status register, with a field mask for MSR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Psr {
    pub saved: bool,
    pub mask: Option<u8>,
}

impl Psr {
    pub const CPSR: Self = Self {
        saved: false,
        mask: None,
    };
    pub const SPSR: Self = Self {
        saved: true,
        mask: None,
    };
    pub const APSR_NZCVQ: Self = Self::CPSR_F;
    pub const APSR_G: Self = Self::CPSR_S;
    pub const APSR_NZCVQG: Self = Self::CPSR_FS;

    /// Select the f, s, x and c fields with bits 3 through 0.
    pub const fn fields(self, mask: u8) -> Self {
        Self {
            mask: Some(mask),
            ..self
        }
    }

    pub(super) fn write(self, f: &mut impl fmt::Write) -> fmt::Result {
        match self {
            Self::APSR_NZCVQ => return f.write_str("apsr_nzcvq"),
            Self::APSR_G => return f.write_str("apsr_g"),
            Self::APSR_NZCVQG => return f.write_str("apsr_nzcvqg"),
            _ => {}
        }
        f.write_str(if self.saved { "spsr" } else { "cpsr" })?;
        if let Some(mask) = self.mask {
            f.write_str("_")?;
            for (bit, name) in [(8, "f"), (4, "s"), (2, "x"), (1, "c")] {
                if mask & bit != 0 {
                    f.write_str(name)?;
                }
            }
        }
        Ok(())
    }
}

impl From<Psr> for Operand {
    fn from(value: Psr) -> Self {
        Self::Psr(value)
    }
}

/// Banked MRS and MSR selector in R:M:M1 order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BankedReg(pub(super) u8);

impl BankedReg {
    pub const fn bits(self) -> u8 {
        self.0
    }
}

impl From<BankedReg> for Operand {
    fn from(value: BankedReg) -> Self {
        Self::Banked(value)
    }
}

/// Scalar or vector register view in the AArch32 floating-point register bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VReg(pub(super) u8);

impl fmt::Display for VReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl VReg {
    pub const fn number(self) -> u8 {
        self.0 & 31
    }

    pub const fn bits(self) -> u8 {
        32 << (self.0 >> 5)
    }

    pub const fn lane(self, index: u8) -> Operand {
        Operand::Lane(self, index)
    }

    fn advance(self, delta: u16) -> Option<Self> {
        let limit = if self.bits() == 128 { 16 } else { 32 };
        (u16::from(self.number()) + delta < limit).then(|| Self(self.0 + delta as u8))
    }

    pub(super) fn next_single(self) -> Option<Self> {
        self.advance(1).filter(|r| r.bits() == 32)
    }
}

/// An ordered register list within one S, D or Q bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegList {
    pub first: VReg,
    pub count: u8,
    pub stride: u8,
}

impl RegList {
    pub const fn lane(self, index: u8) -> Operand {
        Operand::Lanes(self, index)
    }

    pub const fn broadcast(self) -> Operand {
        Operand::Broadcast(self)
    }

    pub const fn new(first: VReg, count: u8) -> Self {
        Self {
            first,
            count,
            stride: 1,
        }
    }

    /// Returns `None` if the final register would be outside the bank.
    pub fn registers(self) -> Option<impl ExactSizeIterator<Item = VReg>> {
        self.first
            .advance(u16::from(self.count.saturating_sub(1)) * u16::from(self.stride))?;
        Some((0..self.count).map(move |i| VReg(self.first.0 + i * self.stride)))
    }
}

impl From<RegList> for Operand {
    fn from(list: RegList) -> Self {
        Self::Vectors(list)
    }
}

impl From<VReg> for Operand {
    fn from(r: VReg) -> Self {
        Self::Vector(r)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operand {
    Register(Register),
    Vector(VReg),
    Lane(VReg, u8),
    Vectors(RegList),
    Lanes(RegList, u8),
    Broadcast(RegList),
    Writeback(Register),
    Barrier(Barrier),
    Psr(Psr),
    Banked(BankedReg),
    System(SysReg),
    ApsrNzcv,
    Coprocessor(u8),
    CpRegister(u8),
    Bits(BitRange),
    Shift(Shift),
    Memory(Memory),
    BigEndian(bool),
    Interrupts(u8),
    List(u16),
    /// Transfer the user-mode register bank using the current mode's base.
    UserList(u16),
    /// Restore the current register bank and CPSR. Bit 15 includes the PC.
    ExceptionReturn(u16),
    Immediate(Imm),
    Float(FloatImm),
    /// Expanded value with nonzero rotation, clearing C instead of preserving it.
    RotatedImmediate(u8),
    Address(u32),
    It(ItState),
}

impl Operand {
    /// Combines register ranges and individual members into one assembly list.
    pub const fn register_list(parts: &[(Self, Option<Self>)]) -> Option<Self> {
        let mut mask = 0u16;
        let mut vectors = None::<RegList>;
        let mut i = 0;
        while i < parts.len() {
            let (start, end) = parts[i];
            let end = match end {
                Some(r) => r,
                None => start,
            };
            match (start, end) {
                (Self::Register(a), Self::Register(b)) if vectors.is_none() => {
                    if a as u8 > b as u8 {
                        return None;
                    }
                    let bits = (u16::MAX << a as u8) & (u16::MAX >> (15 - b as u8));
                    if mask & bits != 0 {
                        return None;
                    }
                    mask |= bits;
                }
                (Self::Vector(a), Self::Vector(b)) if mask == 0 && a.bits() == b.bits() => {
                    if a.number() > b.number() {
                        return None;
                    }
                    let length = b.number() - a.number() + 1;
                    let mut list = match vectors {
                        Some(list) => list,
                        None => RegList::new(a, 0),
                    };
                    if list.first.bits() != a.bits() || a.number() < list.first.number() {
                        return None;
                    }
                    let delta = a.number() - list.first.number();
                    if list.count == 1 {
                        list.stride = delta;
                    }
                    if list.stride == 0
                        || delta != list.count * list.stride
                        || length > 1 && list.stride != 1
                    {
                        return None;
                    }
                    list.count += length;
                    vectors = Some(list);
                }
                _ => return None,
            }
            i += 1;
        }
        match vectors {
            Some(list) => Some(Self::Vectors(list)),
            None if mask != 0 => Some(Self::List(mask)),
            None => None,
        }
    }

    pub const fn from_name(name: &str) -> Option<Self> {
        if let Some(register) = Register::from_name(name) {
            return Some(Self::Register(register));
        }
        if let Some(register) = VReg::from_name(name) {
            return Some(Self::Vector(register));
        }
        if let Some(scope) = Barrier::from_name(name) {
            return Some(Self::Barrier(scope));
        }
        if let Some(r) = BankedReg::from_name(name) {
            return Some(Self::Banked(r));
        }
        if let Some(r) = SysReg::from_name(name) {
            return Some(Self::System(r));
        }
        if name.eq_ignore_ascii_case("rrx") {
            return Some(Self::Shift(Shift::Rrx));
        }
        if name.eq_ignore_ascii_case("apsr_nzcv") {
            return Some(Self::ApsrNzcv);
        }
        let (letter, index) = match name.as_bytes() {
            [c, n @ b'0'..=b'9'] => (*c, *n - b'0'),
            [c, b'1', n @ b'0'..=b'5'] => (*c, 10 + *n - b'0'),
            _ => return None,
        };
        match letter.to_ascii_lowercase() {
            b'p' => Some(Self::Coprocessor(index)),
            b'c' => Some(Self::CpRegister(index)),
            _ => None,
        }
    }
}

impl From<Memory> for Operand {
    fn from(m: Memory) -> Self {
        Self::Memory(m)
    }
}

impl From<Register> for Operand {
    fn from(r: Register) -> Self {
        Self::Register(r)
    }
}

crate::macros::immediates!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

pub(super) type Wire = &'static [(u8, u8)];

pub(super) fn read(wire: Wire, word: u32) -> u32 {
    wire.iter()
        .fold(0, |v, &(pos, n)| (v << n) | (word >> pos & ((1 << n) - 1)))
}

pub(super) fn write(wire: Wire, mut value: u32) -> Result<u32, Error> {
    let mut bits = 0;
    for &(pos, n) in wire.iter().rev() {
        bits |= (value & ((1 << n) - 1)) << pos;
        value >>= n;
    }
    if value != 0 {
        Err(Error::Operand)
    } else {
        Ok(bits)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Base {
    Always,
    UnlessListed,
    Register,
    Updated,
    Stack,
}

impl Base {
    pub(super) fn read(self, word: u32) -> Operand {
        let reg = match self {
            Self::Always | Self::UnlessListed => Register::ALL[(word >> 8 & 7) as usize],
            Self::Register | Self::Updated => Register::ALL[(word >> 16 & 15) as usize],
            Self::Stack => Register::SP,
        };
        let writeback = match self {
            Self::Always | Self::Updated => true,
            Self::UnlessListed => word & (1 << reg as u8) == 0,
            Self::Register | Self::Stack => word & (1 << 21) != 0,
        };
        if writeback {
            reg.writeback()
        } else {
            reg.into()
        }
    }

    fn encode(self, op: Operand) -> Result<u32, Error> {
        let (r, wb) = match op {
            Operand::Register(r) => (r, 0),
            Operand::Writeback(r) => (r, 1 << 21),
            _ => return Err(Error::Operand),
        };
        match self {
            Self::Always if wb == 0 => Err(Error::Operand),
            Self::Always | Self::UnlessListed if (r as u8) < 8 => Ok((r as u32) << 8),
            Self::Register => Ok((r as u32) << 16 | wb),
            Self::Updated if wb != 0 => Ok((r as u32) << 16 | wb),
            Self::Stack if r == Register::SP => Ok(wb),
            _ => Err(Error::Operand),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Structure {
    Whole,
    Lane(u8),
    Broadcast,
}

impl Structure {
    fn read(self, word: u32, count: u8, extra: u32) -> Operand {
        let first = VReg(VReg::D0.0 + ((word >> 18 & 16) | (word >> 12 & 15)) as u8);
        let mut list = RegList::new(first, count);
        if word & extra != 0 {
            if count == 1 {
                list.count = 2;
            } else {
                list.stride = 2;
            }
        }
        match self {
            Self::Whole => list.into(),
            Self::Broadcast => list.broadcast(),
            Self::Lane(pos) => list.lane((word as u8) >> pos),
        }
    }

    fn encode(self, op: Operand, count: u8, extra: u32) -> Result<u32, Error> {
        let (list, lane) = match (self, op) {
            (Self::Whole, Operand::Vectors(list)) | (Self::Broadcast, Operand::Broadcast(list)) => {
                (list, 0)
            }
            (Self::Lane(pos), Operand::Lanes(list, index)) if index < 1 << (8 - pos) => {
                (list, u32::from(index) << pos)
            }
            _ => return Err(Error::Operand),
        };
        if list.first.bits() != 64 {
            return Err(Error::Operand);
        }
        let spacing = match (list.count, list.stride) {
            (n, 1) if n == count => 0,
            (2, 1) if count == 1 && extra != 0 => extra,
            (n, 2) if n == count && count > 1 && extra != 0 => extra,
            _ => return Err(Error::Operand),
        };
        let d = u32::from(list.first.number());
        Ok((d & 15) << 12 | (d >> 4) << 22 | spacing | lane)
    }
}

pub(super) enum Alias {
    Direct,
    CoprocessorMemory,
    Coprocessor,
    VectorStack,
    Stack,
    Single,
    Move,
    Multiply,
    Bits,
    Shift,
    Repeated,
    Singles,
    Pair,
}

pub(super) struct Layout {
    start: u16,
    count: u8,
    pub alias: Alias,
}

impl Layout {
    pub(super) const fn new(start: u16, count: u8, alias: Alias) -> Self {
        use super::generated::{FIELDS, SLOTS};
        let alias = if count == 0 {
            alias
        } else {
            let last = FIELDS[start as usize + count as usize - 1];
            match SLOTS[last.0 as usize] {
                Slot::Bits { .. } => Alias::Bits,
                Slot::Shift(..)
                | Slot::FixedShift(..)
                | Slot::Rotate(..)
                | Slot::Variable(..)
                | Slot::RegShift(_) => Alias::Shift,
                _ => alias,
            }
        };
        Self {
            start,
            count,
            alias,
        }
    }

    pub(super) fn fields(&self) -> &'static [Field] {
        let start = usize::from(self.start);
        &super::generated::FIELDS[start..start + usize::from(self.count)]
    }
}

#[derive(Clone, Copy)]
pub(super) struct Field(pub u8);

impl Field {
    pub(super) fn slot(&self) -> &'static Slot {
        &super::generated::SLOTS[usize::from(self.0)]
    }

    pub(super) fn read(self, inst: &Instruction) -> Operand {
        super::generated::READERS[usize::from(self.0)](inst)
    }

    pub(super) fn extract<const I: usize>(inst: &Instruction) -> Operand {
        super::generated::SLOTS[I].read(inst)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Slot {
    Structure(Structure, u8, u32),
    Base(Base),
    Registers(u16),
    UserList(Wire),
    ExceptionReturn,
    Reg(Wire),
    Vector(VReg, Wire),
    Lane(VReg, Wire, Wire),
    Vectors {
        base: VReg,
        first: Wire,
        count: Wire,
        bias: u8,
    },
    Angle(Wire),
    Fraction(Wire, u8),
    Constant(u32),
    RegShift(ShiftKind),
    Shift(u8, Wire),
    FixedShift(ShiftKind, Wire),
    Rotate(u8),
    Saturation(Wire, u8),
    Bits {
        lsb: Wire,
        end: u8,
        width: bool,
    },
    Variable(u8, u8),
    Fixed(Register),
    Barrier(bool),
    Psr(u8, Option<u8>),
    Banked(Wire),
    System(Wire, u16),
    FlagsOrReg,
    Modified,
    Float(Wire),
    ByteMask(Wire),
    Byte(Wire),
    StackList(u8),
    Memory(AddressForm, Writeback),
    Endian(u8),
    Interrupts(u8),
    Imm(Wire, u8),
    Address,
    It,
}

impl Slot {
    // Each field reader specializes this match for one constant slot.
    #[inline(always)]
    pub(super) fn read(&self, inst: &Instruction) -> Operand {
        let w = inst.fields;
        match *self {
            Self::Structure(kind, count, extra) => kind.read(w, count, extra),
            Self::Base(base) => base.read(w),
            Self::Registers(mask) => Operand::List(w as u16 & mask),
            Self::UserList(wire) => Operand::UserList(read(wire, w) as u16),
            Self::ExceptionReturn => Operand::ExceptionReturn(w as u16),
            Self::Reg(wire) => Register::ALL[read(wire, w) as usize].into(),
            Self::Vector(base, wire) => VReg(base.0 + read(wire, w) as u8).into(),
            Self::Lane(base, wire, idx) => {
                VReg(base.0 + read(wire, w) as u8).lane(read(idx, w) as u8)
            }
            Self::Vectors {
                base,
                first,
                count,
                bias,
            } => RegList::new(
                VReg(base.0 + read(first, w) as u8),
                read(count, w) as u8 + bias,
            )
            .into(),
            Self::Constant(n) => n.into(),
            Self::Fraction(wire, width) => (i32::from(width) - read(wire, w) as i32).into(),
            Self::Angle(wire) => {
                let n = read(wire, w);
                (90 * if wire[0].1 == 1 { 2 * n + 1 } else { n }).into()
            }
            Self::RegShift(kind) => {
                Shift::Register(kind, Register::ALL[(w >> 3 & 7) as usize]).into()
            }
            Self::Variable(kind, rs) => Shift::Register(
                ShiftKind::ALL[(w >> kind & 3) as usize],
                Register::ALL[(w >> rs & 15) as usize],
            )
            .into(),
            Self::Bits { lsb, end, width } => {
                let lsb = read(lsb, w) as u8;
                let last = (w >> end & 31) as u8;
                BitRange {
                    lsb,
                    msb: if width { lsb + last } else { last },
                }
                .into()
            }
            Self::Saturation(wire, bias) => (read(wire, w) + u32::from(bias)).into(),
            Self::Rotate(pos) => Shift::Immediate(ShiftKind::Ror, (w >> pos & 3) as u8 * 8).into(),
            Self::Shift(pos, wire) => {
                Shift::decode(ShiftKind::ALL[(w >> pos & 3) as usize], read(wire, w) as u8).into()
            }
            Self::FixedShift(kind, wire) => Shift::decode(kind, read(wire, w) as u8).into(),
            Self::Fixed(reg) => reg.into(),
            Self::Psr(r, mask) => Psr {
                saved: w >> r & 1 != 0,
                mask: mask.map(|pos| (w >> pos & 15) as u8),
            }
            .into(),
            Self::Banked(wire) => BankedReg(read(wire, w) as u8).into(),
            Self::System(wire, tag) => {
                SysReg::decode(read(wire, w) as u16, tag, w & (1 << 20) == 0).into()
            }
            Self::FlagsOrReg => match Register::ALL[(w >> 12 & 15) as usize] {
                Register::PC => Operand::ApsrNzcv,
                reg => reg.into(),
            },
            Self::Barrier(isb) => {
                let option = Barrier((w & 15) as u8);
                if option == Barrier::SY || !isb && option.name().is_some() {
                    option.into()
                } else {
                    (w & 15).into()
                }
            }
            Self::Modified => inst.code.expansion().unwrap().read(inst, w),
            Self::Float(wire) => Operand::Float(FloatImm::expand(read(wire, w) as u8)),
            Self::ByteMask(wire) => crate::arm::expand_bytes(read(wire, w) as u8).into(),
            Self::Byte(wire) => read(wire, w).into(),
            Self::StackList(extra) => {
                Operand::List((w as u16 & 255) | ((w as u16 >> 8) & 1) << extra)
            }
            Self::Memory(form, writeback) => Memory {
                writeback,
                ..form.read(w)
            }
            .into(),
            Self::Endian(pos) => Operand::BigEndian(w >> pos & 1 != 0),
            Self::Interrupts(pos) => Operand::Interrupts((w >> pos & 7) as u8),
            Self::Imm(wire, shift) => (read(wire, w) << shift).into(),
            Self::Address => Operand::Address(inst.target),
            Self::It => Operand::It(ItState(w as u8)),
        }
    }

    pub(super) fn put(self, inst: &mut Instruction, op: Operand) -> Result<(), Error> {
        let op = match op {
            Operand::RotatedImmediate(v) if !inst.code.uses_carry(inst) => v.into(),
            _ => op,
        };
        inst.fields |= match (self, op) {
            (Self::Structure(kind, count, extra), op) => kind.encode(op, count, extra)?,
            (Self::Base(base), _) => base.encode(op)?,
            (Self::Registers(mask), Operand::List(bits)) if bits & !mask == 0 => u32::from(bits),
            (Self::UserList(wire), Operand::UserList(bits)) => write(wire, bits.into())?,
            (Self::ExceptionReturn, Operand::ExceptionReturn(bits)) if bits & 0x8000 != 0 => {
                u32::from(bits)
            }
            (Self::Reg(wire), Operand::Register(r)) => write(wire, r as u32)?,
            (Self::Constant(n), Operand::Immediate(v)) if v.value() == u64::from(n) => 0,
            (Self::Vector(base, wire), Operand::Vector(r)) if r.bits() == base.bits() => {
                write(wire, r.number().into())?
            }
            (Self::Lane(base, wire, idx), Operand::Lane(r, n)) if r.bits() == base.bits() => {
                write(wire, r.number().into())? | write(idx, n.into())?
            }
            (
                Self::Vectors {
                    base,
                    first,
                    count,
                    bias,
                },
                Operand::Vectors(list),
            ) if list.first.bits() == base.bits() && list.stride == 1 => {
                write(first, list.first.number().into())?
                    | write(
                        count,
                        list.count.checked_sub(bias).ok_or(Error::Operand)?.into(),
                    )?
            }
            (Self::Fraction(wire, width), Operand::Immediate(v)) => {
                let raw = u64::from(width).wrapping_sub(v.value());
                write(wire, raw.try_into().map_err(|_| Error::Operand)?)?
            }
            (Self::Angle(wire), Operand::Immediate(v))
                if v.value() < 360 && v.value().is_multiple_of(90) =>
            {
                let n = v.value() as u32 / 90;
                if wire[0].1 == 1 && n & 1 == 0 {
                    return Err(Error::Operand);
                }
                write(wire, if wire[0].1 == 1 { n >> 1 } else { n })?
            }
            (Self::RegShift(k), Operand::Shift(Shift::Register(kind, r)))
                if k == kind && (r as u32) < 8 =>
            {
                (r as u32) << 3
            }
            (Self::Variable(pos, rs), Operand::Shift(Shift::Register(kind, r))) => {
                (kind as u32) << pos | (r as u32) << rs
            }
            (Self::Bits { lsb, end, width }, Operand::Bits(b)) => {
                let last = if width {
                    b.msb.checked_sub(b.lsb).ok_or(Error::Operand)?
                } else {
                    b.msb
                };
                if last > 31 {
                    return Err(Error::Operand);
                }
                write(lsb, u32::from(b.lsb))? | u32::from(last) << end
            }
            (Self::Saturation(wire, bias), Operand::Immediate(n)) => {
                let n = u32::try_from(n.value()).map_err(|_| Error::Operand)?;
                write(wire, n.checked_sub(bias.into()).ok_or(Error::Operand)?)?
            }
            (Self::Rotate(pos), Operand::Shift(Shift::Immediate(ShiftKind::Ror, n)))
                if n < 32 && n % 8 == 0 =>
            {
                u32::from(n / 8) << pos
            }
            (Self::Shift(_, wire) | Self::FixedShift(_, wire), Operand::Shift(shift)) => {
                let (kind, n) = shift.immediate()?;
                let bits = write(wire, u32::from(n))?;
                match self {
                    Self::FixedShift(k, _) if k == kind => bits,
                    Self::Shift(pos, _) if (inst.fields >> pos & 3) & !(kind as u32) == 0 => {
                        bits | (kind as u32) << pos
                    }
                    _ => return Err(Error::Operand),
                }
            }
            (Self::Fixed(reg), Operand::Register(r)) if r == reg => 0,
            (Self::Psr(r, pos), Operand::Psr(psr)) => {
                let fields = match (pos, psr.mask) {
                    (None, None) => 0,
                    (Some(p), Some(mask)) if mask < 16 => u32::from(mask) << p,
                    _ => return Err(Error::Operand),
                };
                fields | u32::from(psr.saved) << r
            }
            (Self::Banked(wire), Operand::Banked(reg)) => write(wire, reg.bits().into())?,
            (Self::System(wire, tag), Operand::System(reg)) => {
                let raw = reg.encode(tag, inst.fields & (1 << 20) == 0)?;
                write(wire, raw.into())?
            }
            (Self::FlagsOrReg, Operand::ApsrNzcv) => 15 << 12,
            (Self::FlagsOrReg, Operand::Register(r)) if r != Register::PC => (r as u32) << 12,
            (Self::Barrier(isb), Operand::Barrier(opt)) if !isb || opt == Barrier::SY => {
                u32::from(opt.bits())
            }
            (Self::Barrier(_), Operand::Immediate(n)) if n.value() < 16 => n.value() as u32,
            (Self::Modified, op) => inst.code.expansion().unwrap().encode(inst, op)?,
            (Self::Float(wire), Operand::Float(v)) => {
                write(wire, u32::from(v.encode().ok_or(Error::Operand)?))?
            }
            (Self::ByteMask(wire), Operand::Immediate(v)) => write(
                wire,
                u32::from(crate::arm::byte_mask(v.value()).ok_or(Error::Operand)?),
            )?,
            (Self::Byte(wire), Operand::Immediate(v)) => write(wire, v.sized(8)? as u32)?,
            (Self::StackList(extra), Operand::List(bits)) if bits & !(255 | 1 << extra) == 0 => {
                u32::from(bits & 255) | u32::from(bits >> extra) << 8
            }
            (Self::Memory(form, wb), Operand::Memory(m)) if m.writeback == wb => form.encode(m)?,
            (Self::Endian(pos), Operand::BigEndian(big)) => u32::from(big) << pos,
            (Self::Interrupts(pos), Operand::Interrupts(mask)) if mask < 8 => {
                u32::from(mask) << pos
            }
            (Self::Imm(wire, shift), Operand::Immediate(v))
                if v.value() & ((1 << shift) - 1) == 0 =>
            {
                write(
                    wire,
                    (v.value() >> shift)
                        .try_into()
                        .map_err(|_| Error::Operand)?,
                )?
            }
            (Self::Address, Operand::Address(v)) => {
                inst.target = v;
                0
            }
            (Self::It, Operand::It(state)) => u32::from(state.bits()),
            _ => return Err(Error::Operand),
        };
        Ok(())
    }
}
