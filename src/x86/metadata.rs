use super::Broadcast;
use super::generated::{self, Code, IsaSet, Mnemonic, Register, RegisterClass};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bitness {
    Bits16,
    Bits32,
    Bits64,
}

impl Bitness {
    pub const fn bits(self) -> u8 {
        16 << self as u8
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodeMode {
    Bits16,
    /// 16-bit code with 32-bit instruction offsets.
    Bits16Wide,
    Bits32,
    Bits64,
}

impl From<Bitness> for CodeMode {
    fn from(bits: Bitness) -> Self {
        match bits {
            Bitness::Bits16 => Self::Bits16,
            Bitness::Bits32 => Self::Bits32,
            Bitness::Bits64 => Self::Bits64,
        }
    }
}

impl CodeMode {
    pub const fn bitness(self) -> Bitness {
        match self {
            Self::Bits16 | Self::Bits16Wide => Bitness::Bits16,
            Self::Bits32 => Bitness::Bits32,
            Self::Bits64 => Bitness::Bits64,
        }
    }

    pub(super) const fn ip_mask(self) -> u64 {
        match self {
            Self::Bits16 => u16::MAX as u64,
            Self::Bits16Wide | Self::Bits32 => u32::MAX as u64,
            Self::Bits64 => u64::MAX,
        }
    }
}

/// The 4-bit x86 architectural condition code (`0..=15`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Condition {
    Overflow = 0,
    NoOverflow = 1,
    Below = 2,
    AboveOrEqual = 3,
    Equal = 4,
    NotEqual = 5,
    BelowOrEqual = 6,
    Above = 7,
    Sign = 8,
    NoSign = 9,
    Parity = 10,
    NoParity = 11,
    Less = 12,
    GreaterOrEqual = 13,
    LessOrEqual = 14,
    Greater = 15,
}

impl Condition {
    pub const O: Self = Self::Overflow;
    pub const NO: Self = Self::NoOverflow;
    pub const B: Self = Self::Below;
    pub const C: Self = Self::Below;
    pub const NAE: Self = Self::Below;
    pub const NB: Self = Self::AboveOrEqual;
    pub const NC: Self = Self::AboveOrEqual;
    pub const AE: Self = Self::AboveOrEqual;
    pub const Z: Self = Self::Equal;
    pub const E: Self = Self::Equal;
    pub const NZ: Self = Self::NotEqual;
    pub const NE: Self = Self::NotEqual;
    pub const BE: Self = Self::BelowOrEqual;
    pub const NA: Self = Self::BelowOrEqual;
    pub const NBE: Self = Self::Above;
    pub const A: Self = Self::Above;
    pub const S: Self = Self::Sign;
    pub const NS: Self = Self::NoSign;
    pub const P: Self = Self::Parity;
    pub const PE: Self = Self::Parity;
    pub const NP: Self = Self::NoParity;
    pub const PO: Self = Self::NoParity;
    pub const L: Self = Self::Less;
    pub const NGE: Self = Self::Less;
    pub const NL: Self = Self::GreaterOrEqual;
    pub const GE: Self = Self::GreaterOrEqual;
    pub const LE: Self = Self::LessOrEqual;
    pub const NG: Self = Self::LessOrEqual;
    pub const NLE: Self = Self::Greater;
    pub const G: Self = Self::Greater;

    pub const ALL: [Self; 16] = [
        Self::Overflow,
        Self::NoOverflow,
        Self::Below,
        Self::AboveOrEqual,
        Self::Equal,
        Self::NotEqual,
        Self::BelowOrEqual,
        Self::Above,
        Self::Sign,
        Self::NoSign,
        Self::Parity,
        Self::NoParity,
        Self::Less,
        Self::GreaterOrEqual,
        Self::LessOrEqual,
        Self::Greater,
    ];

    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn invert(self) -> Self {
        Self::ALL[(self as usize) ^ 1]
    }

    pub const fn test(self, flags: u32) -> bool {
        use super::FlagEffects as F;
        let z = flags & F::ZF != 0;
        let c = flags & F::CF != 0;
        let s = flags & F::SF != 0;
        let o = flags & F::OF != 0;
        let value = match self.code() / 2 {
            0 => o,
            1 => c,
            2 => z,
            3 => c || z,
            4 => s,
            5 => flags & F::PF != 0,
            6 => s != o,
            _ => z || s != o,
        };
        value != (self.code() & 1 != 0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Encoding {
    Legacy,
    Vex,
    Evex,
    Xop,
}

/// The control operation of an encoding, excluding incidental faults and asynchronous events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlowControl {
    /// The [`Code::INVALID`] sentinel.
    Invalid,
    Next,
    /// A jump with an encoded near or far target.
    UnconditionalBranch,
    ConditionalBranch,
    /// A jump through a register or memory operand.
    IndirectBranch,
    /// A direct call or explicit entry to a system service or guest.
    Call,
    /// A call through a register or memory operand.
    IndirectCall,
    Return,
    Interrupt,
    /// An instruction defined to fault, such as `UD2`.
    Exception,
    /// An explicit conditional exception, such as `INTO` or a bounds check.
    ConditionalException,
    /// `XBEGIN`; the encoded target is the fallback address.
    TransactionBegin,
    /// `XEND`; an unsuccessful commit resumes at the outer transaction's fallback address.
    TransactionEnd,
    /// `XABORT`; an active transaction resumes at its fallback address.
    TransactionAbort,
    /// A transfer to a different execution context, possibly selected by a register (`ENCLU`, `GETSEC`).
    ContextSwitch,
    Halt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Opcode {
    pub encoding: Encoding,
    pub map: u8,
    pub byte: u8,
    /// Mask of opcode bits supplied by the operand (e.g. `B8+rd`).
    pub variable_bits: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperandKind {
    Register,
    Memory,
    Address,
    Immediate,
    Branch,
    FarBranch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Access {
    None,
    Read,
    Write,
    ReadWrite,
    ConditionalRead,
    ConditionalWrite,
    ReadConditionalWrite,
    ConditionalReadWrite,
}

impl Access {
    pub const fn may_read(self) -> bool {
        !matches!(self, Self::None | Self::Write | Self::ConditionalWrite)
    }

    pub const fn may_write(self) -> bool {
        !matches!(self, Self::None | Self::Read | Self::ConditionalRead)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OperandInfo {
    pub(crate) kind: OperandKind,
    pub(crate) access: Access,
    pub(crate) bit_size: u16,
    pub(crate) element_size: u16,
    pub(crate) register_set: u16,
    pub(crate) constant: u16,
    pub(crate) register_count: u8,
    pub(crate) merging: bool,
}

impl OperandInfo {
    pub const fn kind(&self) -> OperandKind {
        self.kind
    }

    pub const fn access(&self) -> Access {
        self.access
    }

    pub const fn bit_size(&self) -> Option<u16> {
        if self.bit_size == 0 {
            None
        } else {
            Some(self.bit_size)
        }
    }

    pub const fn element_size(&self) -> Option<u16> {
        if self.element_size == 0 {
            None
        } else {
            Some(self.element_size)
        }
    }

    pub const fn register_count(&self) -> u8 {
        self.register_count
    }

    pub fn registers(&self) -> impl Iterator<Item = Register> + '_ {
        Register::all().filter(|&register| self.contains_register(register))
    }

    pub fn contains_register(&self, register: Register) -> bool {
        let index = register.0 as usize;
        generated::REGISTER_SETS[self.register_set as usize][index / 64] & (1 << (index % 64)) != 0
    }

    pub fn constant(&self) -> Option<u64> {
        self.constant
            .checked_sub(1)
            .map(|index| generated::CONSTANTS[index as usize])
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) enum Slot {
    #[default]
    Register,
    Memory,
    Immediate,
    Immediate2,
    Branch,
    FarBranch,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct OperandLayout {
    pub slots: [Slot; generated::OPERAND_SLOTS],
    pub count: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OperandSpec {
    pub(crate) first: u16,
    pub(crate) count: u8,
}

impl OperandSpec {
    pub fn alternatives(&self) -> &'static [OperandInfo] {
        let first = usize::from(self.first);
        &generated::OPERANDS[first..first + usize::from(self.count)]
    }
}

impl Mnemonic {
    #[inline]
    pub fn codes(self) -> impl ExactSizeIterator<Item = Code> {
        let index = self.0 as usize;
        let start = generated::MNEMONIC_OFFSETS[index];
        let end = generated::MNEMONIC_OFFSETS[index + 1];
        (start..end).map(Code)
    }
}

impl Code {
    #[inline]
    pub(crate) const fn forms(self) -> &'static [OperandLayout; 2] {
        &generated::OPERAND_FORMS[generated::FORM_IDS[self.0 as usize] as usize]
    }

    #[inline]
    pub(super) const fn memory_form(self) -> usize {
        generated::MEMORY_FORMS[self.0 as usize] as usize
    }

    #[inline]
    pub(crate) const fn memory_sizes(self) -> (u16, u16) {
        generated::MEMORY_SIZE_PAIRS[self.memory_form()]
    }

    #[inline]
    pub(crate) const fn memory_shape(self, broadcast: bool) -> (u16, Option<Broadcast>) {
        let (normal, element) = self.memory_sizes();
        if broadcast && element != 0 {
            (element, Broadcast::from_count((normal / element) as u8))
        } else {
            (normal, None)
        }
    }

    pub const fn mnemonic(self) -> Mnemonic {
        generated::MNEMONICS[self.0 as usize]
    }

    pub const fn condition(self) -> Option<Condition> {
        self.mnemonic().condition()
    }

    pub const fn isa_set(self) -> IsaSet {
        generated::ISA_SETS[self.0 as usize]
    }

    pub const fn encoding(self) -> Encoding {
        self.opcode().encoding
    }

    pub const fn opcode(self) -> Opcode {
        generated::OPCODES[self.0 as usize]
    }

    pub const fn flow_control(self) -> FlowControl {
        generated::FLOWS[self.0 as usize]
    }

    pub const fn supports_bitness(self, bitness: Bitness) -> bool {
        generated::MODES[self.0 as usize] & (1 << bitness as u8) != 0
    }

    pub fn operands(self) -> &'static [OperandSpec] {
        let (start, count) = generated::OPERAND_LISTS[self.0 as usize];
        let start = usize::from(start);
        &generated::OPERAND_SPECS[start..start + usize::from(count)]
    }
}

impl Register {
    pub const fn class(self) -> RegisterClass {
        generated::REGISTER_CLASSES[self.0 as usize]
    }

    /// Zero-based index within the register class, e.g. 0 for `AH` in `GPR8H` and 4 for `SPL` in `GPR8`.
    pub const fn index(self) -> usize {
        generated::REGISTER_INDICES[self.0 as usize] as usize
    }

    pub fn bit_size(self, bitness: Bitness) -> Option<u16> {
        let width = generated::REGISTER_WIDTHS[self.0 as usize][bitness as usize];
        (width != 0).then_some(width)
    }

    pub fn enclosing(self, bitness: Bitness) -> Self {
        generated::REGISTER_ENCLOSING[self.0 as usize][usize::from(bitness == Bitness::Bits64)]
    }

    pub(super) const fn vector_root(self) -> Self {
        let mut banks: &[Self] = &[Self::XMM0, Self::YMM0];
        while let Some((&bank, tail)) = banks.split_first() {
            banks = tail;
            let n = self.0.wrapping_sub(bank.0);
            if n < 32 {
                return Self(Self::ZMM0.0 + n);
            }
        }
        self
    }
}
