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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OperandInfo {
    pub(crate) kind: OperandKind,
    pub(crate) access: Access,
    pub(crate) bit_size: u16,
    pub(crate) element_size: u16,
    pub(crate) register_set: u16,
    pub(crate) constant: u16,
    pub(crate) register_count: u8,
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

pub(crate) struct CodeData {
    pub mnemonic: Mnemonic,
    pub isa_set: IsaSet,
    pub operands: u16,
    pub operand_count: u8,
    pub opcode: Opcode,
    pub modes: u8,
    pub encoder: u16,
    pub flow: FlowControl,
}

pub(crate) struct RegisterData {
    pub class: RegisterClass,
    pub widths: [u16; 3],
    pub enclosing: [Register; 2],
}

impl Code {
    #[inline]
    pub(crate) fn forms(self) -> &'static [OperandLayout; 2] {
        &generated::OPERAND_FORMS[usize::from(generated::FORM_IDS[self.0 as usize])]
    }

    pub fn mnemonic(self) -> Mnemonic {
        self.data().mnemonic
    }

    pub fn isa_set(self) -> IsaSet {
        self.data().isa_set
    }

    pub fn encoding(self) -> Encoding {
        self.data().opcode.encoding
    }

    pub fn opcode(self) -> Opcode {
        self.data().opcode
    }

    pub fn flow_control(self) -> FlowControl {
        self.data().flow
    }

    pub fn supports_bitness(self, bitness: Bitness) -> bool {
        self.data().modes & (1 << bitness as u8) != 0
    }

    pub fn operands(self) -> &'static [OperandSpec] {
        let data = self.data();
        let start = usize::from(data.operands);
        &generated::OPERAND_SPECS[start..start + usize::from(data.operand_count)]
    }

    #[inline]
    pub(crate) fn data(self) -> &'static CodeData {
        &generated::CODES[self.0 as usize]
    }
}

impl Register {
    pub fn class(self) -> RegisterClass {
        self.data().class
    }

    pub fn bit_size(self, bitness: Bitness) -> Option<u16> {
        let width = self.data().widths[bitness as usize];
        (width != 0).then_some(width)
    }

    pub fn enclosing(self, bitness: Bitness) -> Self {
        self.data().enclosing[usize::from(bitness == Bitness::Bits64)]
    }

    fn data(self) -> &'static RegisterData {
        &generated::REGISTERS[self.0 as usize]
    }
}
