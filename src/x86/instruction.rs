use core::fmt;

use super::assembler::{self, AssembleError, Assembly, AssemblyTarget};
use super::far::Transfer;
use super::generated::{REGISTER_SLOTS, VALUE_SLOTS};
use super::metadata::{OperandLayout, Slot};
use super::{Access, Bitness, Code, Condition, Environment, Mnemonic, OperandKind, Register};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Repeat {
    #[default]
    None,
    Rep,
    Repne,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rounding {
    Nearest,
    Down,
    Up,
    Zero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Broadcast {
    Auto,
    OneTo2,
    OneTo4,
    OneTo8,
    OneTo16,
    OneTo32,
}

impl Broadcast {
    #[inline]
    pub const fn count(self) -> Option<u8> {
        match self {
            Self::Auto => None,
            Self::OneTo2 => Some(2),
            Self::OneTo4 => Some(4),
            Self::OneTo8 => Some(8),
            Self::OneTo16 => Some(16),
            Self::OneTo32 => Some(32),
        }
    }

    #[inline]
    pub(crate) const fn from_count(count: u8) -> Option<Self> {
        match count {
            2 => Some(Self::OneTo2),
            4 => Some(Self::OneTo4),
            8 => Some(Self::OneTo8),
            16 => Some(Self::OneTo16),
            32 => Some(Self::OneTo32),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Modifiers {
    /// Segment and address width for instructions without an explicit memory operand.
    pub segment: Register,
    pub address_size: Option<Bitness>,
    /// Requests the no-track prefix on a near indirect call or jump.
    pub notrack: bool,
    pub lock: bool,
    pub repeat: Repeat,
    pub mask: Option<Register>,
    pub zeroing: bool,
    pub suppress_exceptions: bool,
    pub rounding: Option<Rounding>,
    pub no_flags: bool,
    pub default_flags: u8,
}

impl Modifiers {
    #[inline]
    pub const fn new() -> Self {
        Self {
            segment: Register::INVALID,
            address_size: None,
            notrack: false,
            lock: false,
            repeat: Repeat::None,
            mask: None,
            zeroing: false,
            suppress_exceptions: false,
            rounding: None,
            no_flags: false,
            default_flags: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Memory {
    pub base: Register,
    pub index: Register,
    pub scale: u8,
    /// RIP/EIP-relative operands store the absolute target.
    pub displacement: i64,
    pub segment: Register,
    pub address_size: Option<Bitness>,
    pub displacement_size: u8,
    /// Accessed memory width in bytes, or `0` to infer from the instruction.
    pub size: u16,
    pub broadcast: Option<Broadcast>,
}

impl From<Register> for Memory {
    fn from(base: Register) -> Self {
        Self::new(base, 0)
    }
}

impl Default for Memory {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// An unscaled register or byte displacement in an address expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressTerm {
    Register(Register),
    Displacement(i128),
}

impl From<Register> for AddressTerm {
    fn from(r: Register) -> Self {
        Self::Register(r)
    }
}

macro_rules! displacements {
    ($($ty:ty),*) => {
        $(impl From<$ty> for AddressTerm {
            fn from(d: $ty) -> Self { Self::Displacement(d as i128) }
        })*
    };
}

displacements!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

impl AddressTerm {
    pub fn memory(self, base: Register) -> Option<Memory> {
        match self {
            Self::Register(r) if base == Register::INVALID => Some(Memory::new(r, 0)),
            Self::Register(r) => Some(Memory::indexed(base, r, 1, 0)),
            Self::Displacement(d) if base == Register::INVALID => Some(Memory::absolute(d as u64)),
            Self::Displacement(d) => Some(Memory::new(base, d.try_into().ok()?)),
        }
    }
}

impl Memory {
    const EMPTY: Self = Self {
        base: Register::INVALID,
        index: Register::INVALID,
        scale: 1,
        displacement: 0,
        segment: Register::INVALID,
        address_size: None,
        displacement_size: 0,
        size: 0,
        broadcast: None,
    };

    #[inline]
    pub const fn new(base: Register, displacement: i64) -> Self {
        Self {
            base,
            displacement,
            ..Self::EMPTY
        }
    }

    #[inline]
    pub const fn indexed(base: Register, index: Register, scale: u8, displacement: i64) -> Self {
        Self {
            base,
            index,
            scale,
            displacement,
            ..Self::EMPTY
        }
    }

    #[inline]
    pub const fn absolute(address: u64) -> Self {
        Self {
            displacement: address as i64,
            ..Self::EMPTY
        }
    }

    #[inline]
    pub const fn rip(address: u64) -> Self {
        Self {
            base: Register::RIP,
            displacement: address as i64,
            ..Self::EMPTY
        }
    }

    #[inline]
    pub const fn eip(address: u32) -> Self {
        Self {
            base: Register::EIP,
            displacement: address as i64,
            ..Self::EMPTY
        }
    }

    #[inline]
    pub const fn with_index(mut self, index: Register, scale: u8) -> Self {
        self.index = index;
        self.scale = scale;
        self
    }

    #[inline]
    pub const fn with_segment(mut self, segment: Register) -> Self {
        self.segment = segment;
        self
    }

    #[inline]
    pub const fn with_address_size(mut self, address_size: Option<Bitness>) -> Self {
        self.address_size = address_size;
        self
    }

    #[inline]
    pub const fn with_displacement_size(mut self, displacement_size: u8) -> Self {
        self.displacement_size = displacement_size;
        self
    }

    #[inline]
    pub const fn with_size(mut self, size: u16) -> Self {
        self.size = size;
        self
    }

    #[inline]
    pub const fn with_broadcast(mut self, broadcast: Broadcast) -> Self {
        self.broadcast = Some(broadcast);
        self
    }

    pub(super) const fn shape(self, code: Code) -> Result<(u16, Option<Broadcast>), Error> {
        let shape = code.memory_shape(self.broadcast.is_some());
        if let Some(request) = self.broadcast {
            let Some(actual) = shape.1 else {
                return Err(Error::Broadcast);
            };
            if !matches!(request, Broadcast::Auto) && request as u8 != actual as u8 {
                return Err(Error::Broadcast);
            }
        }
        if self.size != 0 && self.size != shape.0 {
            return Err(Error::MemorySize);
        }
        Ok(shape)
    }

    #[inline]
    pub const fn byte(base: Register, displacement: i64) -> Self {
        Self::new(base, displacement).with_size(1)
    }

    #[inline]
    pub const fn word(base: Register, displacement: i64) -> Self {
        Self::new(base, displacement).with_size(2)
    }

    #[inline]
    pub const fn dword(base: Register, displacement: i64) -> Self {
        Self::new(base, displacement).with_size(4)
    }

    #[inline]
    pub const fn fword(base: Register, displacement: i64) -> Self {
        Self::new(base, displacement).with_size(6)
    }

    #[inline]
    pub const fn qword(base: Register, displacement: i64) -> Self {
        Self::new(base, displacement).with_size(8)
    }

    #[inline]
    pub const fn tbyte(base: Register, displacement: i64) -> Self {
        Self::new(base, displacement).with_size(10)
    }

    #[inline]
    pub const fn xmmword(base: Register, displacement: i64) -> Self {
        Self::new(base, displacement).with_size(16)
    }

    #[inline]
    pub const fn ymmword(base: Register, displacement: i64) -> Self {
        Self::new(base, displacement).with_size(32)
    }

    #[inline]
    pub const fn zmmword(base: Register, displacement: i64) -> Self {
        Self::new(base, displacement).with_size(64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operand {
    Register(Register),
    Memory(Memory),
    Immediate(u64),
    Branch(u64),
    FarBranch { segment: u16, offset: u32 },
}

impl Operand {
    #[inline]
    pub const fn kind(self) -> OperandKind {
        match self {
            Self::Register(_) => OperandKind::Register,
            Self::Memory(_) => OperandKind::Memory,
            Self::Immediate(_) => OperandKind::Immediate,
            Self::Branch(_) => OperandKind::Branch,
            Self::FarBranch { .. } => OperandKind::FarBranch,
        }
    }
}

impl From<Register> for Operand {
    fn from(value: Register) -> Self {
        Self::Register(value)
    }
}

impl From<Memory> for Operand {
    fn from(value: Memory) -> Self {
        Self::Memory(value)
    }
}

crate::macros::immediates!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    OperandCount,
    OperandIndex,
    OperandKind,
    MemorySize,
    Broadcast,
    Scale,
    DisplacementSize,
    Segment,
    AddressConflict,
    Mask,
    DefaultFlags,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::OperandCount => "incorrect operand count",
            Self::OperandIndex => "operand index out of bounds",
            Self::OperandKind => "incorrect operand kind",
            Self::MemorySize => "incorrect memory operand size",
            Self::Broadcast => "incorrect memory broadcast",
            Self::Scale => "invalid index scale",
            Self::DisplacementSize => "invalid displacement size",
            Self::AddressConflict => "explicit memory operand owns the segment and address size",
            Self::Segment => "invalid segment register",
            Self::Mask => "invalid mask register",
            Self::DefaultFlags => "default flags exceed four bits",
        })
    }
}

impl core::error::Error for Error {}

const LOCK: u32 = 1;
const REPEAT: u32 = 1;
pub(super) const MASK: u32 = 3;
pub(super) const ZEROING: u32 = 7;
pub(super) const BROADCAST: u32 = 8;
pub(super) const SAE: u32 = 9;
pub(super) const ROUNDING: u32 = 10;
pub(super) const NO_FLAGS: u32 = 13;
pub(super) const DEFAULT_FLAGS: u32 = 14;
const SCALE: u32 = 18;
const ADDRESS_SIZE: u32 = 20;
const DISPLACEMENT_SIZE: u32 = 22;
const SEGMENT: u32 = 26;
const NOTRACK: u32 = 1 << 29;
const ADDRESS_FLAGS: u32 = (7 << SEGMENT) | (3 << ADDRESS_SIZE);
const MEMORY_FLAGS: u32 = 0x1ffc_0000 | (1 << BROADCAST);
pub(super) const MEMORY_SLOT: usize = VALUE_SLOTS - 1;
const SEGMENTS: [Register; 7] = [
    Register::INVALID,
    Register::CS,
    Register::DS,
    Register::ES,
    Register::FS,
    Register::GS,
    Register::SS,
];
const MASKS: [Register; 7] = [
    Register::K1,
    Register::K2,
    Register::K3,
    Register::K4,
    Register::K5,
    Register::K6,
    Register::K7,
];

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct Header {
    pub code: Code,
    pub layout: OperandLayout,
}

/// `Display` uses 64-bit Intel syntax. For 16- or 32-bit code, use [`Formatter::intel`](super::Formatter::intel) with the decoder's [`bitness`](super::Decoder::bitness) so operand size overrides appear where needed. For AT&T syntax, use [`Formatter::att`](super::Formatter::att).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Instruction {
    pub(super) values: [u64; VALUE_SLOTS],
    pub(super) registers: [Register; REGISTER_SLOTS],
    pub(super) base: Register,
    pub(super) index: Register,
    flags: u32,
    pub(super) header: Header,
}

/// Architectural effects in the supplied execution environment.
/// Unknown or unlisted operation selectors summarize the alternatives described by the instruction tables.
#[derive(Debug, Clone, Copy)]
pub struct Effects<'a, V = ()> {
    pub(crate) instruction: &'a Instruction,
    pub(crate) env: Environment,
    pub(super) transfer: Transfer,
    pub(crate) values: V,
}

/// A value from the state before the instruction, requested by an effects or address query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegisterInput {
    Register(Register),
    SegmentBase(Register),
    /// Linear base of a descriptor table, or cached base of the task register.
    TableBase(Register),
    Msr(u32),
    /// Active BNDCFGU or IA32_BNDCFGS, selected by the current privilege level.
    BoundsConfig,
    /// Active MPX address-width adjustment (MAWAU in user mode, zero in supervisor mode).
    BoundsWidthAdjust,
    VectorElement {
        register: Register,
        index: usize,
        bytes: u8,
    },
}

pub trait RegisterValues {
    fn read(&self, input: RegisterInput) -> Option<u64>;

    #[doc(hidden)]
    const PROVIDED: bool = true;

    #[doc(hidden)]
    fn selector(&self) -> Option<u64> {
        None
    }
}

impl RegisterValues for () {
    const PROVIDED: bool = false;

    #[inline]
    fn read(&self, _: RegisterInput) -> Option<u64> {
        None
    }
}

#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct Snapshot<F> {
    pub(super) read: F,
    pub(super) selector: Option<u64>,
}

impl<F: Fn(RegisterInput) -> Option<u64>> RegisterValues for Snapshot<F> {
    #[inline]
    fn selector(&self) -> Option<u64> {
        self.selector
    }

    #[inline]
    fn read(&self, input: RegisterInput) -> Option<u64> {
        (self.read)(input)
    }
}

impl<'a, V> Effects<'a, V> {
    #[inline]
    pub(crate) fn context(&self) -> Effects<'a> {
        Effects {
            instruction: self.instruction,
            env: self.env,
            transfer: self.transfer,
            values: (),
        }
    }

    /// Borrows the register values from before the instruction executes.
    pub fn with_snapshot<'b, R: RegisterValues + ?Sized>(
        self,
        values: &'b R,
    ) -> Effects<'a, Snapshot<impl Fn(RegisterInput) -> Option<u64> + Copy + 'b>> {
        self.with_registers(move |input| values.read(input))
    }

    /// Supplies known pre-instruction values. Unknown inputs retain their possible effects.
    #[inline]
    pub fn with_registers<F: Fn(RegisterInput) -> Option<u64>>(
        self,
        read: F,
    ) -> Effects<'a, Snapshot<F>> {
        let selector = super::generated::effects::selector(self.context()).and_then(|r| {
            let v = read(RegisterInput::Register(r))?;
            Some(match r {
                Register::DX | Register::EDX | Register::RDX => v & 63,
                Register::EAX | Register::ECX => u64::from(v as u32),
                Register::CX => u64::from(v as u16),
                _ => v,
            })
        });
        Effects {
            instruction: self.instruction,
            env: self.env,
            transfer: self.transfer,
            values: Snapshot { read, selector },
        }
    }

    /// Supplies the original continuation address when a relative transfer depends on its encoded displacement.
    pub const fn with_next_ip(mut self, next_ip: u64) -> Self {
        if let Some(target) = self.instruction.near_branch_target() {
            self.transfer = Transfer::Near((target ^ next_ip).trailing_zeros() as u8);
        }
        self
    }
}

impl Default for Instruction {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Instruction {
    pub(super) const EMPTY: Self = Self {
        values: [0; VALUE_SLOTS],
        registers: [Register::INVALID; REGISTER_SLOTS],
        base: Register::INVALID,
        index: Register::INVALID,
        flags: 0,
        header: Header {
            code: Code::INVALID,
            layout: OperandLayout::EMPTY,
        },
    };

    #[inline]
    pub(super) fn decoded(&mut self, code: Code, layout: OperandLayout, flags: u32) {
        self.header = Header { code, layout };
        self.flags |= flags;
    }

    #[inline]
    pub(super) const fn memory_operand(&self, index: usize) -> bool {
        matches!(self.header.layout.slots[index], Slot::Memory)
    }

    #[inline]
    pub(super) fn set_memory_operand(&mut self, index: usize, memory: bool) {
        self.header.layout.slots[index] = if memory { Slot::Memory } else { Slot::Register };
    }

    #[inline]
    pub(super) fn decoded_address(
        &mut self,
        base: Register,
        index: Register,
        scale: u8,
        bytes: u8,
        displacement: i64,
    ) {
        self.base = base;
        self.index = index;
        self.values[MEMORY_SLOT] = displacement as u64;
        self.flags |= (u32::from(scale) << SCALE) | (u32::from(bytes) << DISPLACEMENT_SIZE);
    }

    #[inline]
    #[cfg(feature = "alloc")]
    pub(super) fn branch(code: Code) -> Self {
        Self {
            header: Header {
                code,
                layout: OperandLayout::B,
            },
            ..Self::default()
        }
    }

    /// Constructs a fixed encoding form from its explicit operands.
    #[inline]
    pub fn new(code: Code, operands: &[Operand]) -> Result<Self, Error> {
        super::generated::construct(code, operands)
    }

    /// Constructs a fixed encoding form with its operands and modifiers.
    #[inline]
    pub fn with_modifiers(
        code: Code,
        operands: &[Operand],
        modifiers: Modifiers,
    ) -> Result<Self, Error> {
        let mut inst = Self::new(code, operands)?;
        inst.set_modifiers(modifiers)?;
        Ok(inst)
    }

    /// Selects a canonical encoding form matching the mnemonic, operands and target.
    #[inline]
    pub fn assemble(
        target: impl AssemblyTarget,
        mnemonic: impl Into<Assembly>,
        operands: &[Operand],
    ) -> Result<Self, AssembleError> {
        assembler::select_into(target, mnemonic.into(), operands, None, &mut [0; 15])
            .map(|(i, _)| i)
    }

    /// Selects a form that can reach the requested addresses from `ip`.
    pub fn assemble_at(
        target: impl AssemblyTarget,
        mnemonic: impl Into<Assembly>,
        operands: &[Operand],
        ip: u64,
    ) -> Result<Self, AssembleError> {
        assembler::select_into(target, mnemonic.into(), operands, Some(ip), &mut [0; 15])
            .map(|(i, _)| i)
    }

    /// Recovers the mnemonic, stack width and modifiers for reassembly.
    pub fn assembly(&self, bits: Bitness) -> Assembly {
        self.code().assembly(bits).with_modifiers(self.modifiers())
    }
    pub const fn code(&self) -> Code {
        self.header.code
    }

    pub const fn mnemonic(&self) -> Mnemonic {
        self.code().mnemonic()
    }

    #[inline]
    pub fn effects(&self, env: impl Into<Environment>) -> Effects<'_> {
        Effects {
            instruction: self,
            env: env.into(),
            transfer: Transfer::Unknown,
            values: (),
        }
    }

    #[inline]
    pub const fn condition(&self) -> Option<Condition> {
        self.header.code.condition()
    }

    /// Returns the target of a direct near branch or call, or the fallback address of `XBEGIN`.
    #[inline]
    pub const fn near_branch_target(&self) -> Option<u64> {
        match self.header.layout.slots[0] {
            Slot::Branch => Some(self.values[0]),
            _ => None,
        }
    }

    /// Returns the effective address of a RIP- or EIP-relative operand, before adding the segment base.
    /// For an indirect branch or call, the operand locates the target pointer.
    #[inline]
    pub const fn ip_relative_memory_address(&self) -> Option<u64> {
        match self.base {
            Register::RIP | Register::EIP => Some(self.values[MEMORY_SLOT]),
            _ => None,
        }
    }

    #[inline]
    pub fn operands(&self) -> impl ExactSizeIterator<Item = Operand> + DoubleEndedIterator + '_ {
        (0..usize::from(self.header.layout.count))
            .map(|i| self.get_operand(i, self.header.layout.slots[i]))
    }

    #[inline]
    fn slot(&self, index: usize) -> Option<Slot> {
        (index < usize::from(self.header.layout.count)).then(|| self.header.layout.slots[index])
    }

    #[inline]
    pub fn operand(&self, index: usize) -> Option<Operand> {
        Some(self.get_operand(index, self.slot(index)?))
    }

    /// The register at this explicit operand position, if any.
    #[inline]
    pub fn register(&self, index: usize) -> Option<Register> {
        (self.slot(index)? == Slot::Register).then(|| self.registers[index])
    }

    /// The immediate at this operand position, including the second immediate of `ENTER`.
    #[inline]
    pub fn immediate(&self, index: usize) -> Option<u64> {
        match self.slot(index)? {
            Slot::Immediate => Some(self.values[0]),
            Slot::Immediate2 => Some(self.values[1]),
            _ => None,
        }
    }

    /// Position of the explicit memory or address-generation operand for [`Self::address`].
    #[inline]
    pub fn memory_operand_index(&self) -> Option<usize> {
        self.header.layout.memory_index()
    }

    /// The architectural role of an explicit operand, including merge masking.
    pub fn operand_access(&self, index: usize) -> Option<Access> {
        let forms = self.code().operands().get(index)?.alternatives();
        let memory = self.memory_operand(index);
        let form = if memory {
            forms.last()?
        } else {
            forms.first()?
        };
        Some(self.access(form.access, form.merging, memory))
    }

    pub(super) fn access(&self, base: Access, merging: bool, memory: bool) -> Access {
        if merging && self.has_mask() && !self.zeroing() {
            if memory && base == Access::Write {
                Access::ConditionalWrite
            } else {
                Access::ReadConditionalWrite
            }
        } else {
            base
        }
    }

    /// Replaces all operands together, including those that share encoding fields.
    pub fn set_operands(&mut self, operands: &[Operand]) -> Result<(), Error> {
        *self = Self::with_modifiers(self.code(), operands, self.modifiers())?;
        Ok(())
    }

    #[inline]
    pub fn set_operand(&mut self, index: usize, operand: Operand) -> Result<(), Error> {
        let slot = self.slot(index).ok_or(Error::OperandIndex)?;
        match (slot, operand) {
            (Slot::Register, Operand::Memory(_)) | (Slot::Memory, Operand::Register(_)) => {
                let memory = matches!(operand, Operand::Memory(_));
                let layout = self.header.code.forms()[usize::from(memory)];
                self.store_operand(index, layout.slots[index], operand)?;
                self.header.layout = layout;
                if memory {
                    self.registers[index] = Register::INVALID;
                } else {
                    self.base = Register::INVALID;
                    self.index = Register::INVALID;
                    self.values[MEMORY_SLOT] = 0;
                    self.flags &= !MEMORY_FLAGS;
                }
                Ok(())
            }
            _ => self.store_operand(index, slot, operand),
        }
    }

    #[inline]
    fn get_operand(&self, index: usize, slot: Slot) -> Operand {
        match slot {
            Slot::Register => Operand::Register(self.registers[index]),
            Slot::Memory => Operand::Memory(self.memory()),
            Slot::Immediate => Operand::Immediate(self.values[0]),
            Slot::Immediate2 => Operand::Immediate(self.values[1]),
            Slot::Branch => Operand::Branch(self.values[0]),
            Slot::FarBranch => Operand::FarBranch {
                segment: (self.values[0] >> 32) as u16,
                offset: self.values[0] as u32,
            },
        }
    }

    #[inline]
    fn store_operand(&mut self, index: usize, slot: Slot, operand: Operand) -> Result<(), Error> {
        match (slot, operand) {
            (Slot::Register, Operand::Register(reg)) => self.registers[index] = reg,
            (Slot::Memory, Operand::Memory(memory)) => {
                self.set_sized_memory(memory)?;
            }
            (Slot::Immediate, Operand::Immediate(value)) => self.set_literal(0, value),
            (Slot::Immediate2, Operand::Immediate(value)) => self.set_literal(1, value),
            (Slot::Branch, Operand::Branch(value)) => self.values[0] = value,
            (Slot::FarBranch, Operand::FarBranch { segment, offset }) => {
                self.values[0] = u64::from(offset) | (u64::from(segment) << 32);
            }
            _ => return Err(Error::OperandKind),
        }
        Ok(())
    }

    #[inline]
    pub(super) fn set_literal(&mut self, index: usize, value: u64) {
        self.values[index] = self.code().literals()[index].unbound(value);
    }

    pub(super) const fn has_lock(&self) -> bool {
        self.flags & LOCK != 0
    }

    pub(super) const fn has_legacy_modifiers(&self) -> bool {
        self.flags & (7 | NOTRACK) != 0
    }

    pub(super) const fn has_evex_modifiers(&self) -> bool {
        self.flags & 0x0003_fff8 != 0
    }

    pub(super) const fn has_any_modifiers(&self) -> bool {
        self.flags & (0x0003_ffff | NOTRACK) != 0
    }

    pub(super) const fn raw_flags(&self) -> u32 {
        self.flags
    }

    pub(super) fn set_lock(&mut self) {
        self.flags |= LOCK;
    }

    pub(super) const fn repeat_prefix(&self) -> u8 {
        ((self.flags >> REPEAT) & 3) as u8
    }

    pub(super) fn set_repeat_prefix(&mut self, prefix: u8) {
        self.flags = (self.flags & !(3 << REPEAT)) | (u32::from(prefix) << REPEAT);
    }

    pub(super) const fn has_mask(&self) -> bool {
        self.flags & (7 << MASK) != 0
    }

    pub(super) fn opmask(&self) -> Option<Register> {
        let mask = ((self.flags >> MASK) & 7) as usize;
        mask.checked_sub(1).map(|index| MASKS[index])
    }

    pub(super) const fn zeroing(&self) -> bool {
        self.flags & (1 << ZEROING) != 0
    }

    pub(super) const fn suppress_exceptions(&self) -> bool {
        self.flags & (1 << SAE) != 0
    }

    #[inline]
    pub fn modifiers(&self) -> Modifiers {
        let repeat = match self.repeat_prefix() {
            3 => Repeat::Rep,
            2 => Repeat::Repne,
            _ => Repeat::None,
        };
        let rounding = match (self.flags >> ROUNDING) & 7 {
            1 => Some(Rounding::Nearest),
            2 => Some(Rounding::Down),
            3 => Some(Rounding::Up),
            4 => Some(Rounding::Zero),
            _ => None,
        };
        let memory = self.has_memory();
        Modifiers {
            segment: if memory {
                Register::INVALID
            } else {
                self.segment()
            },
            address_size: if memory { None } else { self.address_size() },
            notrack: self.notrack(),
            lock: self.has_lock(),
            repeat,
            mask: self.opmask(),
            zeroing: self.zeroing(),
            suppress_exceptions: self.suppress_exceptions(),
            rounding,
            no_flags: self.flags & (1 << NO_FLAGS) != 0,
            default_flags: ((self.flags >> DEFAULT_FLAGS) & 15) as u8,
        }
    }

    pub const fn set_modifiers(&mut self, modifiers: Modifiers) -> Result<(), Error> {
        self.apply_modifiers(modifiers, self.has_memory())
    }

    pub(super) const fn apply_modifiers(
        &mut self,
        modifiers: Modifiers,
        memory: bool,
    ) -> Result<(), Error> {
        let flags = pass!(Self::modifier_flags(modifiers));
        let keep = if memory {
            if flags & ADDRESS_FLAGS != 0 {
                return Err(Error::AddressConflict);
            }
            MEMORY_FLAGS
        } else {
            0
        };
        self.flags = (self.flags & keep) | flags;
        Ok(())
    }

    const fn modifier_flags(modifiers: Modifiers) -> Result<u32, Error> {
        let mask = match modifiers.mask {
            Some(r) => pass!(Self::position(&MASKS, r, Error::Mask)) as u32 + 1,
            None => 0,
        };
        if modifiers.default_flags > 15 {
            return Err(Error::DefaultFlags);
        }
        let repeat = match modifiers.repeat {
            Repeat::None => 0,
            Repeat::Rep => 3,
            Repeat::Repne => 2,
        };
        let rounding = match modifiers.rounding {
            Some(r) => r as u32 + 1,
            None => 0,
        };
        let sae = modifiers.suppress_exceptions || modifiers.rounding.is_some();
        let segment = pass!(Self::position(&SEGMENTS, modifiers.segment, Error::Segment));
        Ok(((segment as u32) << SEGMENT)
            | (Self::address_bits(modifiers.address_size) << ADDRESS_SIZE)
            | if modifiers.notrack { NOTRACK } else { 0 }
            | (modifiers.lock as u32)
            | (repeat << REPEAT)
            | (mask << MASK)
            | ((modifiers.zeroing as u32) << ZEROING)
            | ((sae as u32) << SAE)
            | (rounding << ROUNDING)
            | ((modifiers.no_flags as u32) << NO_FLAGS)
            | ((modifiers.default_flags as u32) << DEFAULT_FLAGS))
    }

    pub const fn address_size(&self) -> Option<Bitness> {
        match (self.flags >> ADDRESS_SIZE) & 3 {
            1 => Some(Bitness::Bits16),
            2 => Some(Bitness::Bits32),
            3 => Some(Bitness::Bits64),
            _ => None,
        }
    }

    const fn address_bits(size: Option<Bitness>) -> u32 {
        match size {
            Some(v) => v as u32 + 1,
            None => 0,
        }
    }

    pub const fn set_address_size(&mut self, size: Option<Bitness>) {
        self.set_address_size_bits(Self::address_bits(size) as u8);
    }

    pub(super) const fn set_address_size_bits(&mut self, value: u8) {
        self.flags = (self.flags & !(3 << ADDRESS_SIZE)) | ((value as u32) << ADDRESS_SIZE);
    }

    #[inline]
    pub(super) const fn has_memory(&self) -> bool {
        self.header.layout.memory_index().is_some()
    }

    pub(super) const fn notrack(&self) -> bool {
        self.flags & NOTRACK != 0
    }

    pub(super) const fn has_segment_prefix(&self) -> bool {
        self.flags & ((7 << SEGMENT) | NOTRACK) != 0
    }

    pub(super) fn set_notrack(&mut self) {
        self.flags |= NOTRACK;
        if self.default_segment() == Register::DS {
            self.set_segment_index(0);
        }
    }

    pub const fn segment(&self) -> Register {
        SEGMENTS[self.segment_index() as usize]
    }

    pub(super) const fn segment_index(&self) -> u8 {
        ((self.flags >> SEGMENT) & 7) as u8
    }

    pub(super) const fn set_segment_index(&mut self, index: u8) {
        self.flags = (self.flags & !(7 << SEGMENT)) | ((index as u32) << SEGMENT);
    }

    const fn position(registers: &[Register], reg: Register, error: Error) -> Result<u8, Error> {
        let mut n = 0;
        while n < registers.len() {
            if registers[n].0 == reg.0 {
                return Ok(n as u8);
            }
            n += 1;
        }
        Err(error)
    }

    pub const fn set_segment(&mut self, segment: Register) -> Result<(), Error> {
        self.set_segment_index(pass!(Self::position(&SEGMENTS, segment, Error::Segment)));
        Ok(())
    }

    pub(super) const fn scale_bits(&self) -> u8 {
        ((self.flags >> SCALE) & 3) as u8
    }

    pub(super) const fn displacement_size(&self) -> u8 {
        ((self.flags >> DISPLACEMENT_SIZE) & 15) as u8
    }

    pub(super) const fn displacement(&self) -> i64 {
        self.values[MEMORY_SLOT] as i64
    }

    #[inline]
    pub(super) fn memory_fields(&self) -> Memory {
        Memory {
            base: self.base,
            index: self.index,
            scale: 1 << self.scale_bits(),
            displacement: self.displacement(),
            segment: self.segment(),
            address_size: self.address_size(),
            displacement_size: self.displacement_size(),
            size: 0,
            broadcast: None,
        }
    }

    #[inline]
    pub(super) fn memory_shape(&self) -> (u16, Option<Broadcast>) {
        self.code().memory_shape(self.flags & (1 << BROADCAST) != 0)
    }

    #[inline]
    pub(super) fn memory(&self) -> Memory {
        let (size, broadcast) = self.memory_shape();
        Memory {
            size,
            broadcast,
            ..self.memory_fields()
        }
    }

    pub(super) fn set_sized_memory(&mut self, memory: Memory) -> Result<(), Error> {
        memory.shape(self.code())?;
        self.set_memory(memory)
    }

    pub(super) const fn set_memory(&mut self, memory: Memory) -> Result<(), Error> {
        if !matches!(memory.scale, 1 | 2 | 4 | 8) {
            return Err(Error::Scale);
        }
        if !matches!(memory.displacement_size, 0 | 1 | 2 | 4 | 8) {
            return Err(Error::DisplacementSize);
        }
        pass!(self.set_segment(memory.segment));
        self.set_address_size(memory.address_size);
        let scale = if memory.index.0 == Register::INVALID.0 {
            0
        } else {
            memory.scale.ilog2()
        };
        self.flags = (self.flags & !((3 << SCALE) | (15 << DISPLACEMENT_SIZE) | (1 << BROADCAST)))
            | (scale << SCALE)
            | ((memory.displacement_size as u32) << DISPLACEMENT_SIZE)
            | ((memory.broadcast.is_some() as u32) << BROADCAST);
        self.base = memory.base;
        self.index = memory.index;
        self.values[MEMORY_SLOT] = memory.displacement as u64;
        Ok(())
    }
}

impl fmt::Display for Instruction {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        super::Formatter::intel(Bitness::Bits64)
            .display(self)
            .fmt(f)
    }
}
