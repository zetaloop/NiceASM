use super::{
    Access, Address, AddressInput, Bitness, ComponentMask, Condition, Effects, Instruction,
    Register,
    address::{Expression, register_size},
    generated,
};

/// A dependent address needs the contents of an earlier read in the same summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryAddress {
    Direct(Address),
    FromRead(usize),
    /// Selected by processor state retained across instructions, rather than by a read in this summary.
    FromState(super::StateResource),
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
    Msr(u32, i16),
    InterruptTarget(u8),
    FromRead(u8),
    FromComponent(u8),
    Enclave,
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
    pub fn memory(&self) -> impl Iterator<Item = MemoryAccess> {
        let e = self.context();
        let uses = generated::memory::uses(e, self.values.selector());
        uses.iter()
            .filter_map(move |u| e.memory_use(u, uses, &self.values))
    }
}

impl Extent {
    pub(crate) fn selection(
        self,
        i: &Instruction,
        status: Register,
        read: Option<&dyn Fn(AddressInput) -> Option<u64>>,
    ) -> Selection {
        let (source, bytes, lanes) = match self {
            Extent::Conditional => {
                let taken = read.and_then(|read| {
                    let flags = read(AddressInput::Register(status))?;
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
                    match read(AddressInput::VectorElement {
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
                read(AddressInput::Register(register)).map_or((0, valid), |v| (v & valid, 0))
            }
        };
        Selection {
            selected,
            unknown,
            register: reg,
        }
    }
}

fn bank(base: Register, bits: Bitness) -> Register {
    use Register as R;
    match bits {
        Bitness::Bits16 => base,
        Bitness::Bits32 => Register(R::EAX.0 + (base.0 - R::AX.0)),
        Bitness::Bits64 => Register(R::RAX.0 + (base.0 - R::AX.0)),
    }
}

impl Effects<'_> {
    fn derived_address(&self, origin: Location, uses: &[Use]) -> Option<MemoryAddress> {
        use Register as R;
        let i = self.instruction;
        let mode = self.mode;
        let size = self.address_size();
        let implicit = |base, seg, disp, b| Address::implicit(mode, b, base, seg, disp);
        let flat_size = if mode.code == Bitness::Bits64
            || mode.execution == Some(super::ExecutionMode::Compatibility)
            || mode.fred_enabled() == Some(true)
        {
            Bitness::Bits64
        } else {
            Bitness::Bits32
        };
        let flat = |base, off| implicit(base, R::INVALID, off, flat_size);
        Some(match origin {
            Location::Enclave => MemoryAddress::FromState(super::StateResource::Enclave),
            Location::FromComponent(bit) => MemoryAddress::FromState(
                super::StateResource::ExtendedState(ComponentMask::Fixed(1 << bit)),
            ),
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
                MemoryAddress::FromRead(index)
            }
            origin => MemoryAddress::Direct(match origin {
                Location::Pointer(r, s) => implicit(r, s, 0, register_size(r)?),
                Location::Bounds(n) => i
                    .address(n.into(), mode)?
                    .with_kind(Expression::BoundsDirectory),
                Location::BitString(n, r, b) => i
                    .address(n.into(), mode)?
                    .with_kind(Expression::BitString(i.registers[usize::from(r)], b)),
                Location::AlignedStack(align, off) => {
                    implicit(R::RSP, R::INVALID, off.into(), Bitness::Bits64)
                        .with_kind(Expression::Aligned(align))
                }
                Location::Frame(off) => {
                    implicit(bank(R::BP, mode.stack), R::SS, off.into(), mode.stack)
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
                | Location::FromRead(_)
                | Location::FromComponent(_)
                | Location::Enclave
                | Location::When(_) => {
                    unreachable!()
                }
            }),
        })
    }

    fn memory_use<V: super::RegisterValues>(
        self,
        u: &Use,
        uses: &[Use],
        values: &V,
    ) -> Option<MemoryAccess> {
        use Register as R;
        let i = self.instruction;
        let mode = self.mode;
        let size = self.address_size();
        let nesting = || (i.values[1] & 31) as u16;
        let (origin, mut access) = if let Location::When(key) = u.0 {
            let (origin, when) = generated::memory::GUARDED[usize::from(key)];
            (origin, self.qualify(when, u.1)?)
        } else {
            (u.0, u.1)
        };
        let mut address = match origin {
            Location::Operand(n) => MemoryAddress::Direct(i.address(n.into(), mode)?),
            Location::Stack(off) => MemoryAddress::Direct(Address::implicit(
                mode,
                mode.stack,
                bank(R::SP, mode.stack),
                R::SS,
                off.into(),
            )),
            _ => self.derived_address(origin, uses)?,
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
                .read(AddressInput::Register(r))
                .map_or(ControlValue::Register(r), ControlValue::Constant)
        };
        let mask = match u.2 {
            Extent::Predicated(_) | Extent::Conditional | Extent::Elements(..) => {
                let read = |input| values.read(input);
                let selection =
                    u.2.selection(i, self.status_register(), V::PROVIDED.then_some(&read));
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
            Extent::Bytes(n) => MemoryRange::Bytes(n),
            Extent::Within(n) => MemoryRange::Within(n),
            Extent::Operand | Extent::Predicated(_) | Extent::Conditional => {
                let m = i.memory();
                if let Some(mask) = mask {
                    if m.broadcast.is_some() {
                        MemoryRange::Bytes(m.size)
                    } else {
                        MemoryRange::MaskedSpan {
                            mask,
                            bytes: m.size,
                        }
                    }
                } else if m.size == 0 {
                    MemoryRange::Dynamic
                } else {
                    MemoryRange::Bytes(m.size)
                }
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
