use super::{
    Access, Address, Bitness, ComponentMask, Condition, Effects, Environment, Instruction,
    Register, RegisterInput,
    address::{Expression, register_size},
    generated,
};

/// A dependent address uses the contents of earlier reads in the same summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryAddress {
    Direct(Address),
    /// Indices of the reads that can directly supply address components.
    FromReads(core::range::Range<usize>),
    /// Selected by processor state retained across instructions, rather than by a read in this summary.
    FromState(AddressState),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressState {
    /// Enclave control structures selected by the processor.
    Enclave,
    /// Number of the extended-state component supplying the address.
    Component(u8),
}

impl MemoryAddress {
    fn stack(env: Environment, offset: i64) -> Self {
        Self::Direct(Address::implicit(
            env,
            env.stack,
            bank(Register::SP, env.stack),
            Register::SS,
            offset,
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemorySpace {
    Linear,
    /// A physical address in the issuing context, before any nested translation.
    Physical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaskLayout {
    /// Element i occupies its original position in memory.
    Lanes,
    /// The selected elements occupy consecutive positions.
    Packed,
    /// `Address::element(i)` selects the vector index.
    Indexed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControlValue {
    Register(Register),
    Constant(u64),
}

/// Byte extent of one access or a family of accesses with a common starting address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryRange {
    Bytes(u16),
    /// Some or all bytes of this span may be accessed.
    Within(u16),
    /// The named mask controls which part of this span may be accessed.
    MaskedSpan {
        mask: ControlValue,
        bytes: u16,
    },
    /// Fixed number of accesses; element addresses wrap independently at the address width.
    Sequence {
        element_bytes: u16,
        elements: u16,
        stride: i16,
    },
    Masked {
        mask: ControlValue,
        element_bytes: u8,
        elements: u8,
        layout: MaskLayout,
    },
    /// The count bounds the iterations; DF selects the direction from the initial address.
    Repeated {
        element_bytes: u16,
        count: ControlValue,
        while_condition: Option<Condition>,
    },
    /// Forward elements bounded by `count`, independently of DF.
    Counted {
        count: ControlValue,
        element_bytes: u16,
    },
    /// Rows and bytes per row come from TILECFG; `Address::element` selects a row.
    Tile(Register),
    ExtendedState(ComponentMask),
    /// Cache line containing the indicated address. Line size is processor-specific.
    CacheLine,
    Dynamic,
}

impl MemoryRange {
    #[inline]
    fn operand(i: &Instruction, mask: Option<ControlValue>) -> Self {
        let (bytes, broadcast) = i.memory_shape();
        match mask {
            Some(mask) if broadcast.is_none() => Self::MaskedSpan { mask, bytes },
            None if bytes == 0 => Self::Dynamic,
            _ => Self::Bytes(bytes),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryAccess {
    pub address: MemoryAddress,
    pub space: MemorySpace,
    pub range: MemoryRange,
    pub access: Access,
}

#[derive(Clone, Copy)]
pub(crate) enum Location {
    Operand(u8),
    Bounds(u8),
    BitString(u8, u8, u8),
    Stack(i16),
    Frame(i16),
    AlignedStack(u8, i16),
    String(Register, Register),
    Xlat,
    Destination(u8, Register),
    Register(Register, i16),
    Pointer(Register, Register),
    ShadowEnd(u8),
    InterruptGate(Option<u8>, u8),
    VirtualVector,
    Descriptor(u8),
    Far,
    Msr(u32, i16),
    InterruptTarget(u8),
    FromRead(u8),
    FromState(AddressState),
    When(u8),
    TaskMap,
    FredStack(Option<u8>, i16, bool),
}

#[derive(Clone, Copy)]
pub(crate) enum Predicate {
    Opmask,
    Operand(u8),
    Register(Register),
}

#[derive(Clone, Copy)]
pub(crate) enum Extent {
    Bytes(u16),
    Within(u16),
    Operand,
    Predicated(u8),
    Conditional,
    Sequence(u8, u8, i16),
    Elements(Predicate, u8, u8, MaskLayout),
    String(u16, Option<Condition>),
    Counted(u16),
    Message,
    Digest(u16),
    Cipher,
    Random,
    RandomTail,
    Integer,
    Count(Register),
    EnterStack(u8),
    EnterFrame(u8),
    Tile(u8),
    ExtendedState(ComponentMask),
    CacheLine,
    Dynamic,
}

pub(crate) struct Use(pub Location, pub Access, pub Extent, pub MemorySpace);

#[derive(Clone, Copy)]
pub(crate) struct Selection {
    pub selected: u64,
    pub unknown: u64,
    register: Option<Register>,
}

impl Selection {
    pub fn active(&self) -> Option<bool> {
        (self.selected != 0 || self.unknown == 0).then_some(self.selected != 0)
    }

    fn mask(&self) -> Option<ControlValue> {
        let register = self.register?;
        Some(if self.unknown == 0 {
            ControlValue::Constant(self.selected)
        } else {
            ControlValue::Register(register)
        })
    }
}

impl<V: super::RegisterValues> Effects<'_, V> {
    /// Architectural data accesses. Masked or repeated operations describe their range without
    /// enumerating the contents of runtime registers.
    #[inline]
    pub fn memory(&self) -> impl Iterator<Item = MemoryAccess> {
        Accesses {
            effects: self,
            uses: generated::memory::uses(self),
            index: 0,
            far: None,
            padlock: PadLock::default(),
        }
    }
}

struct Accesses<'a, V> {
    effects: &'a Effects<'a, V>,
    uses: &'static [Use],
    index: usize,
    far: Option<FarMemory>,
    padlock: PadLock,
}

impl<V: super::RegisterValues> Iterator for Accesses<'_, V> {
    type Item = MemoryAccess;

    // Let callers that only use the access or range omit address construction.
    #[inline(always)]
    fn next(&mut self) -> Option<MemoryAccess> {
        let e = self.effects;
        while let Some(u) = self.uses.get(self.index) {
            self.index += 1;
            match *u {
                Use(Location::Operand(n), access, Extent::Operand, space) => {
                    if let Some(address) = e.instruction.address(n.into(), e.env) {
                        return Some(MemoryAccess {
                            address: MemoryAddress::Direct(address),
                            range: MemoryRange::operand(e.instruction, None),
                            access,
                            space,
                        });
                    }
                }
                Use(Location::Stack(off), access, Extent::Bytes(size), space) => {
                    return Some(MemoryAccess {
                        address: MemoryAddress::stack(e.env, off.into()),
                        range: MemoryRange::Bytes(size),
                        access,
                        space,
                    });
                }
                Use(Location::Far, ..) => {
                    let item = e.context().far_memory(&mut self.far)?;
                    self.index -= 1;
                    return Some(item);
                }
                _ => {
                    if let Some(item) = e.memory_use(u, self.uses, &mut self.padlock) {
                        return Some(item);
                    }
                }
            }
        }
        None
    }
}

impl Extent {
    pub(crate) fn selection(
        self,
        i: &Instruction,
        status: Register,
        read: Option<&dyn Fn(RegisterInput) -> Option<u64>>,
    ) -> Selection {
        let (source, bytes, lanes) = match self {
            Extent::Conditional => {
                let taken = read.and_then(|read| {
                    let flags = read(RegisterInput::Register(status))?;
                    Some(i.condition()?.test(flags as u32))
                });
                return Selection {
                    selected: u64::from(taken == Some(true)),
                    unknown: u64::from(taken.is_none()),
                    register: None,
                };
            }
            Extent::Predicated(n) => (Predicate::Opmask, 0, n),
            Extent::Elements(source, bytes, n, _) => (source, bytes, n),
            _ => unreachable!(),
        };
        let reg = match source {
            Predicate::Opmask => i.modifiers().mask,
            Predicate::Operand(n) => Some(i.registers[usize::from(n)]),
            Predicate::Register(r) => Some(r),
        };
        let valid = u64::MAX >> (64 - lanes);
        let (selected, unknown) = match (reg, read) {
            (None, _) => (valid, 0),
            (_, None) => (0, valid),
            (Some(register), Some(read)) if matches!(source, Predicate::Operand(_)) => {
                let mut selected = 0;
                let mut unknown = 0;
                for j in 0..lanes {
                    match read(RegisterInput::VectorElement {
                        register,
                        index: j.into(),
                        bytes,
                    }) {
                        Some(v) => selected |= ((v >> (8 * bytes - 1)) & 1) << j,
                        None => unknown |= 1 << j,
                    }
                }
                (selected, unknown)
            }
            (Some(register), Some(read)) => {
                read(RegisterInput::Register(register)).map_or((0, valid), |v| (v & valid, 0))
            }
        };
        Selection {
            selected,
            unknown,
            register: reg,
        }
    }
}

pub(crate) fn bank(base: Register, bits: Bitness) -> Register {
    use Register as R;
    match bits {
        Bitness::Bits16 => base,
        Bitness::Bits32 => Register(R::EAX.0 + (base.0 - R::AX.0)),
        Bitness::Bits64 => Register(R::RAX.0 + (base.0 - R::AX.0)),
    }
}

#[derive(Clone, Copy, Default)]
enum FarStep {
    #[default]
    Descriptor,
    Indirect,
    Task,
    Save,
    Stack(u8),
    Tss,
    Segment,
    Switched,
    Padding,
    Current,
    Token,
    Busy,
    Frame,
}

#[derive(Clone, Copy, Default)]
struct FarMemory {
    path: super::far::Far,
    step: FarStep,
    count: u8,
    stack: u8,
    selector: Option<u8>,
    levels: u8,
}

pub(super) struct HashInput {
    message: MemoryRange,
    pub(super) data: Option<bool>,
    pub(super) digest: Option<bool>,
    pub(super) blocks: Option<bool>,
}

#[derive(Default)]
enum PadLock {
    #[default]
    Empty,
    Digest(Option<bool>),
    Cipher(Cipher),
}

// Zhaoxin GMI §2.2: ECB has no IV. CBC and CFB can replace the output stream with a MAC.
#[derive(Clone, Copy)]
pub(super) struct Cipher {
    pub active: Option<bool>,
    control: Option<u8>,
}

impl Cipher {
    fn mode(self) -> Option<u8> {
        self.control.map(|v| v & 31)
    }

    pub(super) fn iv(self) -> Option<bool> {
        self.mode().map(|m| m != 1)
    }

    pub(super) fn mac(self) -> Option<bool> {
        self.control.map(|v| matches!(v & 31, 2 | 4) && v & 32 != 0)
    }

    pub(super) fn control_bits(self, access: Access) -> u64 {
        // Bit 0 is ignored for OFB/CTR. Only CBC/CFB use bit 11.
        let common = 0x7e0;
        let possible = match self.mode() {
            Some(8 | 16) => common,
            Some(1) => common | 1,
            _ => common | 1 | 0x800,
        };
        let required = if self.control.is_some() {
            possible
        } else {
            common
        };
        match (self.active, access) {
            (Some(true), Access::Read) => required,
            (Some(true), Access::ConditionalRead) => possible & !required,
            (None, Access::ConditionalRead) => possible,
            _ => 0,
        }
    }
}

impl Effects<'_> {
    pub(super) fn cipher(self, values: Option<&impl super::RegisterValues>) -> Cipher {
        let active = values.and_then(|v| v.selector()).map(|n| n != 0);
        let control = values.and_then(|v| {
            if active == Some(false) {
                return None;
            }
            let ax = bank(Register::AX, self.address_size());
            v.read(RegisterInput::Register(ax))
                .map(|word| ((word >> 6) & 63) as u8)
        });
        Cipher { active, control }
    }

    // VIA PadLock §4.1 and Zhaoxin PadLock §3: rSI already points past the completed bytes.
    pub(super) fn hash_input(self, values: Option<&impl super::RegisterValues>) -> HashInput {
        use super::Mnemonic;
        let size = self.address_size();
        let mask = u64::MAX >> (64 - size.bits());
        let read = |r| values?.read(RegisterInput::Register(r)).map(|v| v & mask);
        let cx = bank(Register::CX, size);
        let count = read(cx);
        let op = self.instruction.code().mnemonic();
        let wide = matches!(op, Mnemonic::XSHA384 | Mnemonic::XSHA512);
        let progress = if wide || (op == Mnemonic::SM3 && count == Some(0)) {
            None
        } else {
            read(bank(Register::AX, size))
        };
        let blocks = if wide {
            Some(true)
        } else {
            progress.map(|v| v == mask)
        };
        let digest = match count {
            Some(0) if op != Mnemonic::SM3 && blocks != Some(true) => None,
            _ => count.map(|v| v != 0),
        };
        let counted = |n: Option<u64>, element_bytes| MemoryRange::Counted {
            count: n.map_or(ControlValue::Register(cx), ControlValue::Constant),
            element_bytes,
        };
        let message = match (blocks, progress, count) {
            (Some(true), _, _) => counted(count, if wide { 128 } else { 64 }),
            (_, Some(0), _) => counted(count, 1),
            (_, Some(done), Some(total)) if done <= total => counted(Some(total - done), 1),
            _ => MemoryRange::Dynamic,
        };
        let data = match message {
            MemoryRange::Counted {
                count: ControlValue::Constant(n),
                ..
            } => Some(n != 0),
            _ if count == Some(0) => Some(false),
            _ => None,
        };
        HashInput {
            message,
            data,
            digest,
            blocks,
        }
    }

    #[inline(never)]
    fn far_memory(mut self, cursor: &mut Option<FarMemory>) -> Option<MemoryAccess> {
        use super::far::{PL0_SSP, Shadow};
        use Access::{ConditionalRead, ConditionalWrite, Read, ReadWrite, Write};
        use FarStep as S;
        use MemoryAddress::{Direct, FromReads};
        use MemoryRange::{Bytes, Dynamic, Within};
        use Register as R;

        self.env = self.far_env();
        let env = self.env;
        let indirect = self.instruction.memory_operand(0);
        let descriptor = usize::from(indirect);
        let cursor = cursor.get_or_insert_with(|| {
            let path = self.far();
            FarMemory {
                path,
                levels: path.shadow.levels(),
                count: u8::from(indirect),
                ..FarMemory::default()
            }
        });
        let far = &mut cursor.path;
        let n = usize::from(cursor.count);
        let flat_size = env.flat_size();
        let flat = |base, offset| Address::implicit(env, flat_size, base, R::INVALID, offset);
        let task = |offset| Direct(flat(R::TR, offset).with_kind(Expression::Table));
        let (address, range, access) = loop {
            match cursor.step {
                S::Descriptor => {
                    cursor.step = S::Indirect;
                    if far.descriptor.max == 0 {
                        cursor.step = S::Stack(0);
                        continue;
                    }
                    let address = if indirect {
                        FromReads((0..1).into())
                    } else {
                        self.derived_address(Location::Descriptor(0), &[])?
                    };
                    let size = far.descriptor;
                    let range = if size.max == 16 && size.min != 16 {
                        Within(16)
                    } else {
                        Bytes(size.max.into())
                    };
                    break (address, range, size.read());
                }
                S::Indirect => {
                    cursor.step = S::Task;
                    if far.indirect.max == 0 {
                        continue;
                    }
                    let address = FromReads((descriptor..descriptor + 1).into());
                    break (address, Bytes(8), far.indirect.read());
                }
                S::Task => {
                    if far.task.max == 0 {
                        cursor.step = S::Stack(0);
                        continue;
                    }
                    cursor.step = S::Save;
                    let target = FromReads((descriptor + usize::from(far.indirect.min)..n).into());
                    break (target, Dynamic, far.task.read());
                }
                S::Save => {
                    cursor.step = S::Stack(0);
                    break (task(0), Dynamic, far.task.write());
                }
                S::Stack(index) => {
                    let (start, end, action) = match index {
                        0 => (0, far.frame.min, Write),
                        1 => (far.frame.min, far.frame.max, ConditionalWrite),
                        2 => (0, far.parameters.min, Read),
                        _ => (far.parameters.min, far.parameters.max, ConditionalRead),
                    };
                    cursor.step = match index {
                        0 if far.frame.min != far.frame.max => S::Stack(1),
                        0 | 1 if far.parameters.max != 0 => S::Stack(2),
                        2 if far.parameters.min != far.parameters.max => S::Stack(3),
                        _ if far.switched.max != 0 => {
                            cursor.stack = cursor.count + u8::from(start != end);
                            S::Tss
                        }
                        _ => S::Padding,
                    };
                    if start == end {
                        continue;
                    }
                    let offset = if action.may_write() {
                        -i64::from(end)
                    } else {
                        i64::from(start)
                    };
                    break (
                        MemoryAddress::stack(env, offset),
                        Bytes((end - start).into()),
                        action,
                    );
                }
                S::Tss => {
                    let start = far.possible_tss.trailing_zeros();
                    let certain = far.tss & (1 << start) != 0;
                    let group = if certain {
                        far.tss
                    } else {
                        far.possible_tss & !far.tss
                    };
                    let len = (group >> start).trailing_ones();
                    let bytes = ((1u32 << len) - 1) << start;
                    far.possible_tss &= !bytes;
                    if bytes & far.selectors != 0 {
                        cursor.selector.get_or_insert(cursor.count);
                    }
                    if far.possible_tss == 0 {
                        cursor.step = S::Segment;
                    }
                    break (
                        task(start.into()),
                        Bytes(len as u16),
                        if certain { Read } else { ConditionalRead },
                    );
                }
                S::Segment => {
                    cursor.step = S::Switched;
                    let Some(first) = cursor.selector else {
                        continue;
                    };
                    break (
                        FromReads((usize::from(first)..n).into()),
                        Bytes(8),
                        far.stack_descriptor.read(),
                    );
                }
                S::Switched => {
                    cursor.step = S::Padding;
                    let size = far.switched;
                    let range = if size.min == size.max {
                        Bytes(size.max.into())
                    } else {
                        Within(size.max.into())
                    };
                    break (
                        FromReads((usize::from(cursor.stack)..n).into()),
                        range,
                        size.write(),
                    );
                }
                S::Padding | S::Current => {
                    let padding = matches!(cursor.step, S::Padding);
                    cursor.step = S::Token;
                    let current = far.shadow.effect(Shadow::CURRENT);
                    if current.max == 0 {
                        continue;
                    }
                    if padding {
                        cursor.step = S::Current;
                        break (Direct(flat(R::SSP, -4)), Bytes(4), current.write());
                    }
                    let frame = flat(R::SSP, -24).with_kind(Expression::Aligned(8));
                    break (Direct(frame), Bytes(24), current.write());
                }
                S::Token | S::Busy | S::Frame => {
                    if cursor.levels == 0 {
                        return None;
                    }
                    let level = cursor.levels.trailing_zeros();
                    let msr = PL0_SSP + level;
                    let address =
                        |off| Direct(flat(R::INVALID, off).with_kind(Expression::Msr(msr, 1)));
                    let token = far.shadow.effect(Shadow::TOKEN << level);
                    let frame = far.shadow.effect(Shadow::FRAME << level);
                    let step = cursor.step;
                    if matches!(step, S::Token) && token.min == 0 {
                        cursor.step = S::Busy;
                        break (address(0), Bytes(8), ConditionalRead);
                    }
                    if frame.max != 0 && !matches!(step, S::Frame) {
                        cursor.step = S::Frame;
                    } else {
                        cursor.step = S::Token;
                        cursor.levels &= cursor.levels - 1;
                    }
                    if matches!(step, S::Frame) {
                        break (address(-24), Bytes(24), frame.write());
                    }
                    break (
                        address(0),
                        Bytes(8),
                        if token.min != 0 {
                            ReadWrite
                        } else {
                            ConditionalWrite
                        },
                    );
                }
            }
        };
        cursor.count += 1;
        Some(MemoryAccess {
            address,
            range,
            access,
            space: MemorySpace::Linear,
        })
    }

    fn derived_address(&self, origin: Location, uses: &[Use]) -> Option<MemoryAddress> {
        use Register as R;
        let i = self.instruction;
        let env = self.env;
        let size = self.address_size();
        let implicit = |base, seg, disp, b| Address::implicit(env, b, base, seg, disp);
        let flat_size = env.flat_size();
        let flat = |base, off| implicit(base, R::INVALID, off, flat_size);
        Some(match origin {
            Location::FromState(state) => MemoryAddress::FromState(state),
            Location::FromRead(n) => {
                let index = uses[..usize::from(n)]
                    .iter()
                    .filter(|prev| match prev.0 {
                        Location::When(k) => {
                            self.permitted(generated::memory::GUARDED[usize::from(k)].1)
                                != Some(false)
                        }
                        _ => true,
                    })
                    .count();
                MemoryAddress::FromReads((index..index + 1).into())
            }
            origin => MemoryAddress::Direct(match origin {
                Location::Pointer(r, s) => implicit(r, s, 0, register_size(r)?),
                Location::Bounds(n) => i
                    .address(n.into(), env)?
                    .with_kind(Expression::BoundsDirectory),
                Location::BitString(n, r, b) => i
                    .address(n.into(), env)?
                    .with_kind(Expression::BitString(i.registers[usize::from(r)], b)),
                Location::AlignedStack(align, off) => {
                    implicit(R::RSP, R::INVALID, off.into(), Bitness::Bits64)
                        .with_kind(Expression::Aligned(align.into()))
                }
                Location::Frame(off) => {
                    implicit(bank(R::BP, env.stack), R::SS, off.into(), env.stack)
                }
                Location::String(r, seg) => implicit(
                    bank(r, size),
                    if seg == R::DS && i.segment() != R::INVALID {
                        i.segment()
                    } else {
                        seg
                    },
                    0,
                    size,
                ),
                Location::Xlat => implicit(
                    bank(R::BX, size),
                    if i.segment() == R::INVALID {
                        R::DS
                    } else {
                        i.segment()
                    },
                    0,
                    size,
                )
                .indexed(R::AL, 1),
                Location::Destination(n, seg) => {
                    let r = i.registers[usize::from(n)];
                    implicit(r, seg, 0, register_size(r)?)
                }
                Location::Register(r, off) => flat(r, off.into()),
                Location::ShadowEnd(b) => {
                    flat(R::SSP, 0).with_kind(Expression::LastShadow(i.registers[0], b))
                }
                Location::InterruptGate(vector, stride) => {
                    let v = vector.unwrap_or(i.values[0] as u8);
                    implicit(
                        R::IDTR,
                        R::INVALID,
                        i64::from(v) * i64::from(stride),
                        if stride == 16 {
                            Bitness::Bits64
                        } else {
                            Bitness::Bits32
                        },
                    )
                    .with_kind(Expression::Table)
                }
                Location::Descriptor(n) => {
                    let (reg, off) = match i.operand(n.into())? {
                        super::Operand::FarBranch { segment, .. } => (R::INVALID, segment.into()),
                        super::Operand::Register(r) => (r, 0),
                        _ => return None,
                    };
                    flat(reg, off).with_kind(Expression::Descriptor)
                }
                Location::Msr(n, off) => {
                    implicit(R::INVALID, R::INVALID, off.into(), Bitness::Bits64)
                        .with_kind(Expression::Msr(n, 1))
                }
                Location::TaskMap => flat(R::TR, 0x66).with_kind(Expression::Table),
                // The virtual-8086 task's interrupt vector table starts at linear address zero.
                Location::VirtualVector => flat(R::INVALID, i64::from(i.values[0] as u8) * 4),
                Location::FredStack(vector, off, shadow) => {
                    implicit(R::INVALID, R::INVALID, off.into(), Bitness::Bits64)
                        .with_kind(Expression::FredStack(vector, shadow))
                }
                Location::InterruptTarget(n) => flat(R::INVALID, 0)
                    .with_kind(Expression::Msr(0x98a, 16))
                    .indexed(i.registers[usize::from(n)], 16),
                Location::Operand(_)
                | Location::Stack(_)
                | Location::Far
                | Location::FromRead(_)
                | Location::FromState(_)
                | Location::When(_) => {
                    unreachable!()
                }
            }),
        })
    }
}

impl<V: super::RegisterValues> Effects<'_, V> {
    #[inline(never)]
    fn memory_use(&self, u: &Use, uses: &[Use], padlock: &mut PadLock) -> Option<MemoryAccess> {
        use Register as R;
        let values = &self.values;
        let i = self.instruction;
        let env = self.env;
        let size = self.context().address_size();
        let nesting = || (i.values[1] & 31) as u16;
        let (origin, mut access) = if let Location::When(key) = u.0 {
            let (origin, when) = generated::memory::GUARDED[usize::from(key)];
            (origin, self.context().qualify(when, u.1)?)
        } else {
            (u.0, u.1)
        };
        let mut address = match origin {
            Location::Operand(n) => MemoryAddress::Direct(i.address(n.into(), env)?),
            Location::Stack(off) => MemoryAddress::stack(env, off.into()),
            _ => self.context().derived_address(origin, uses)?,
        };
        let conditional = |a| match a {
            Access::Read => Access::ConditionalRead,
            Access::Write => Access::ConditionalWrite,
            a => a,
        };
        let certain = |a| match a {
            Access::ConditionalRead => Access::Read,
            Access::ConditionalWrite => Access::Write,
            a => a,
        };
        let control = |r| {
            values
                .read(RegisterInput::Register(r))
                .map_or(ControlValue::Register(r), ControlValue::Constant)
        };
        let mask = match u.2 {
            Extent::Predicated(_) | Extent::Conditional | Extent::Elements(..) => {
                let read = |input| values.read(input);
                let selection = u.2.selection(
                    i,
                    self.context().status_register(),
                    V::PROVIDED.then_some(&read),
                );
                match selection.active() {
                    Some(false) => return None,
                    None => access = conditional(access),
                    Some(true) if matches!(u.2, Extent::Conditional) => access = certain(access),
                    _ => (),
                }
                selection.mask()
            }
            _ => None,
        };
        let range = match u.2 {
            // Zhaoxin PadLock §4: rCX gives the width of each integer in bits.
            Extent::Integer => match values.selector() {
                Some(n @ 256..=32768) if n % 128 == 0 => MemoryRange::Bytes((n / 8) as u16),
                _ => MemoryRange::Dynamic,
            },
            Extent::Random => {
                let count = values.selector();
                if count.is_some() {
                    access = certain(access);
                }
                MemoryRange::Counted {
                    count: count.map_or(
                        ControlValue::Register(bank(R::CX, size)),
                        ControlValue::Constant,
                    ),
                    element_bytes: 1,
                }
            }
            Extent::RandomTail => {
                // VIA PadLock §2.1: a final store can extend beyond the requested bytes.
                let count = values.selector();
                if count == Some(0) {
                    return None;
                }
                let quality = values.read(RegisterInput::Register(bank(R::DX, size)));
                let extra = |q: u64| {
                    let step = 8 >> q;
                    step.max(4) - 1 - count.map_or(0, |n| (n - 1) % step)
                };
                let bytes = match quality {
                    Some(q) => extra(q & 3),
                    None => extra(0).max(3),
                };
                if bytes == 0 {
                    return None;
                }
                let start = Address::implicit(
                    env,
                    size,
                    bank(R::DI, size),
                    R::ES,
                    count.unwrap_or_default() as i64,
                );
                address = MemoryAddress::Direct(if count.is_some() {
                    start
                } else {
                    start.indexed(bank(R::CX, size), 1)
                });
                MemoryRange::Within(bytes as u16)
            }
            Extent::Message => {
                let input = self.context().hash_input(V::PROVIDED.then_some(values));
                *padlock = PadLock::Digest(input.digest);
                match input.data {
                    Some(false) => return None,
                    Some(true) => access = certain(access),
                    None => (),
                }
                input.message
            }
            Extent::Digest(bytes) => {
                let PadLock::Digest(digest) = padlock else {
                    unreachable!()
                };
                match digest {
                    Some(false) => return None,
                    Some(true) => access = certain(access),
                    None => (),
                }
                MemoryRange::Within(bytes)
            }
            Extent::Cipher => {
                if matches!(padlock, PadLock::Empty) {
                    *padlock =
                        PadLock::Cipher(self.context().cipher(V::PROVIDED.then_some(values)));
                }
                let PadLock::Cipher(c) = padlock else {
                    unreachable!()
                };
                let Location::String(reg, _) = origin else {
                    unreachable!()
                };
                let active = if reg == R::DX {
                    super::environment::and(c.active, c.iv())
                } else {
                    c.active
                };
                match active {
                    Some(false) => return None,
                    None => access = conditional(access),
                    Some(true) => (),
                }
                match reg {
                    R::DX => MemoryRange::Bytes(16),
                    R::BX => MemoryRange::Dynamic,
                    R::DI if c.mac() == Some(true) => MemoryRange::Bytes(16),
                    _ => MemoryRange::Counted {
                        count: values.selector().map_or(
                            ControlValue::Register(bank(R::CX, size)),
                            ControlValue::Constant,
                        ),
                        element_bytes: 16,
                    },
                }
            }
            Extent::Bytes(n) => MemoryRange::Bytes(n),
            Extent::Within(n) => MemoryRange::Within(n),
            Extent::Operand | Extent::Predicated(_) | Extent::Conditional => {
                MemoryRange::operand(i, mask)
            }
            Extent::Elements(_, bytes, lanes, layout) => {
                if let Some(mask) = mask {
                    MemoryRange::Masked {
                        mask,
                        element_bytes: bytes,
                        elements: lanes,
                        layout,
                    }
                } else {
                    MemoryRange::Bytes(u16::from(bytes) * u16::from(lanes))
                }
            }
            Extent::Sequence(bytes, count, stride) => MemoryRange::Sequence {
                element_bytes: bytes.into(),
                elements: count.into(),
                stride,
            },
            Extent::String(element_bytes, while_condition) => MemoryRange::Repeated {
                element_bytes,
                count: control(bank(R::CX, size)),
                while_condition,
            },
            Extent::Counted(element_bytes) => MemoryRange::Counted {
                count: control(bank(R::CX, size)),
                element_bytes,
            },
            Extent::Count(r) => MemoryRange::Counted {
                count: control(r),
                element_bytes: 1,
            },
            Extent::EnterStack(b) => MemoryRange::Sequence {
                element_bytes: b.into(),
                elements: 1 + nesting(),
                stride: -i16::from(b),
            },
            Extent::EnterFrame(b) => {
                if nesting() <= 1 {
                    return None;
                }
                MemoryRange::Sequence {
                    element_bytes: b.into(),
                    elements: nesting() - 1,
                    stride: -i16::from(b),
                }
            }
            Extent::Tile(n) => MemoryRange::Tile(i.registers[usize::from(n)]),
            Extent::ExtendedState(mask) => MemoryRange::ExtendedState(mask.resolved(values)),
            Extent::CacheLine => MemoryRange::CacheLine,
            Extent::Dynamic => MemoryRange::Dynamic,
        };
        if let MemoryRange::Repeated {
            count: ControlValue::Constant(n),
            ..
        }
        | MemoryRange::Counted {
            count: ControlValue::Constant(n),
            ..
        } = range
        {
            if n == 0 {
                return None;
            }
            if matches!(range, MemoryRange::Repeated { .. }) {
                access = certain(access)
            }
        }
        if let MemoryAddress::Direct(a) = &mut address {
            match range {
                MemoryRange::Repeated { element_bytes, .. } => {
                    *a = a.with_kind(Expression::String(element_bytes))
                }
                MemoryRange::Sequence { stride, .. } => *a = a.with_kind(Expression::Step(stride)),
                MemoryRange::Counted { element_bytes, .. } => {
                    *a = a.with_kind(Expression::Step(element_bytes as i16))
                }
                MemoryRange::Masked {
                    element_bytes,
                    layout: MaskLayout::Lanes | MaskLayout::Packed,
                    ..
                } => *a = a.with_kind(Expression::Step(i16::from(element_bytes))),
                _ => {}
            }
        }
        Some(MemoryAccess {
            address,
            space: u.3,
            range,
            access,
        })
    }
}
