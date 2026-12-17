use alloc::string::String;
use core::fmt;

use super::{
    Arrangement, ArraySlice, Condition, Hint, ImmShift, Instruction, Memory, ModifierKind, Operand,
    Predication, Prefetch, RegOperand, Register, SliceDirection, Tile, Writeback, Zt0,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolKind {
    Branch,
    Address,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Symbol<'a> {
    pub name: &'a str,
    pub offset: i64,
}

impl<'a> Symbol<'a> {
    pub const fn new(name: &'a str) -> Self {
        Self { name, offset: 0 }
    }

    pub const fn with_offset(name: &'a str, offset: i64) -> Self {
        Self { name, offset }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Formatter {
    ip: Option<u64>,
}

#[derive(Clone, Copy)]
pub struct Formatted<'a> {
    formatter: Formatter,
    instruction: &'a Instruction,
}

impl fmt::Display for Formatted<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.formatter.write(self.instruction, out)
    }
}

impl fmt::Debug for Formatted<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, out)
    }
}

impl Formatter {
    pub const fn new() -> Self {
        Self { ip: None }
    }

    /// Renders numeric targets relative to this instruction's position in assembly source.
    pub const fn with_ip(self, ip: u64) -> Self {
        Self { ip: Some(ip) }
    }

    pub const fn display<'a>(&self, instruction: &'a Instruction) -> Formatted<'a> {
        Formatted {
            formatter: *self,
            instruction,
        }
    }

    #[inline]
    pub fn format(&self, instruction: &Instruction) -> String {
        let mut text = String::with_capacity(32);
        self.write(instruction, &mut text).unwrap();
        text
    }

    pub fn write(&self, instruction: &Instruction, out: &mut impl fmt::Write) -> fmt::Result {
        self.write_with(instruction, out, |_, _| None::<Symbol<'static>>)
    }

    pub fn write_with<'a>(
        &self,
        instruction: &Instruction,
        out: &mut impl fmt::Write,
        mut symbols: impl FnMut(u64, SymbolKind) -> Option<Symbol<'a>>,
    ) -> fmt::Result {
        let preferred = instruction.preferred();
        let mnemonic = preferred.mnemonic();
        out.write_str(mnemonic.spelling())?;
        let flags = instruction.code().format_flags();
        let conditional = flags & 1 != 0;
        let mut operands = preferred.operands();
        if conditional && let Some(Operand::Condition(condition)) = operands.next() {
            write!(out, ".{condition}")?;
        }
        let mut first = true;
        let count = operands.len() + usize::from(conditional);
        let multiplier = flags & (1 << 10) != 0 && count == instruction.code().slots().len();
        for (i, operand) in operands.enumerate() {
            out.write_str(if first { " " } else { ", " })?;
            first = false;
            if multiplier && i + 1 == count {
                out.write_str("mul ")?;
            }
            let bracket = flags & (1 << (1 + i * 2)) != 0;
            let update = flags & (1 << (2 + i * 2)) != 0;
            let braces = i == 0 && flags & (1 << 9) != 0;
            if bracket {
                out.write_char('[')?;
            }
            if braces {
                out.write_str("{ ")?;
            }
            if let Operand::Address(address) = operand {
                let kind = if instruction.branch_target().is_some() {
                    SymbolKind::Branch
                } else {
                    SymbolKind::Address
                };
                if let Some(symbol) = symbols(address, kind) {
                    out.write_str(symbol.name)?;
                    addend(out, symbol.offset)?;
                } else if let Some(ip) = self.ip {
                    out.write_char('.')?;
                    let base = instruction.code().relative().unwrap().base(ip);
                    addend(out, address.wrapping_sub(base) as i64)?;
                } else {
                    write!(out, "{address:#x}")?;
                }
            } else if let Operand::Pstate(field) = operand {
                lower(out, field.spelling(mnemonic))?;
            } else if let Operand::Barrier(barrier) = operand
                && flags & (1 << 11) != 0
            {
                immediate(out, u64::from(barrier.bits()))?;
            } else {
                operand.write(out)?;
            }
            if braces {
                out.write_str(" }")?;
            }
            if bracket {
                out.write_char(']')?;
            }
            if update {
                out.write_char('!')?;
            }
        }
        Ok(())
    }
}

fn lower(out: &mut impl fmt::Write, text: &str) -> fmt::Result {
    for byte in text.bytes() {
        out.write_char(byte.to_ascii_lowercase().into())?;
    }
    Ok(())
}

fn addend(out: &mut impl fmt::Write, offset: i64) -> fmt::Result {
    if offset != 0 {
        out.write_char(if offset < 0 { '-' } else { '+' })?;
        write!(out, "{:#x}", offset.unsigned_abs())?;
    }
    Ok(())
}

fn immediate(out: &mut impl fmt::Write, value: u64) -> fmt::Result {
    if (value as i64) < 0 {
        write!(out, "#-{:#x}", (value as i64).unsigned_abs())
    } else {
        write!(out, "#{value:#x}")
    }
}

fn modifier(out: &mut impl fmt::Write, kind: ModifierKind, amount: u8) -> fmt::Result {
    let name = match kind {
        ModifierKind::Lsl => "lsl",
        ModifierKind::Lsr => "lsr",
        ModifierKind::Asr => "asr",
        ModifierKind::Ror => "ror",
        ModifierKind::Uxtb => "uxtb",
        ModifierKind::Uxth => "uxth",
        ModifierKind::Uxtw => "uxtw",
        ModifierKind::Uxtx => "uxtx",
        ModifierKind::Sxtb => "sxtb",
        ModifierKind::Sxth => "sxth",
        ModifierKind::Sxtw => "sxtw",
        ModifierKind::Sxtx => "sxtx",
    };
    write!(out, ", {name} #{amount}")
}

impl fmt::Display for Register {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(self.spelling())
    }
}

impl fmt::Display for Arrangement {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            Self::B => "b",
            Self::H => "h",
            Self::S => "s",
            Self::D => "d",
            Self::Q => "q",
            Self::B2 => "2b",
            Self::B4 => "4b",
            Self::B8 => "8b",
            Self::B16 => "16b",
            Self::H2 => "2h",
            Self::H4 => "4h",
            Self::H8 => "8h",
            Self::S2 => "2s",
            Self::S4 => "4s",
            Self::D1 => "1d",
            Self::D2 => "2d",
            Self::Q1 => "1q",
        })
    }
}

impl fmt::Display for Condition {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Cs => "cs",
            Self::Cc => "cc",
            Self::Mi => "mi",
            Self::Pl => "pl",
            Self::Vs => "vs",
            Self::Vc => "vc",
            Self::Hi => "hi",
            Self::Ls => "ls",
            Self::Ge => "ge",
            Self::Lt => "lt",
            Self::Gt => "gt",
            Self::Le => "le",
            Self::Al => "al",
            Self::Nv => "nv",
        })
    }
}

impl RegOperand {
    fn write(self, out: &mut impl fmt::Write) -> fmt::Result {
        out.write_str(self.register.spelling())?;
        if let Some(arrangement) = self.arrangement() {
            write!(out, ".{arrangement}")?;
        }
        if let Some(index) = self.index() {
            write!(out, "[{index}]")?;
        }
        if let Some(predication) = self.predication() {
            out.write_str(match predication {
                Predication::Merge => "/m",
                Predication::Zero => "/z",
            })?;
        }
        if let Some(m) = self.modifier() {
            modifier(out, m.kind, m.amount)?;
        }
        Ok(())
    }
}

impl fmt::Display for RegOperand {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(out)
    }
}

impl fmt::Display for Tile {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "za{}.{}", self.number(), self.element())
    }
}

fn array(out: &mut impl fmt::Write, slice: ArraySlice) -> fmt::Result {
    out.write_str("za")?;
    if let Some(element) = slice.element {
        write!(out, ".{element}")?;
    }
    write!(out, "[{}, {}", slice.index, slice.offset)?;
    if slice.count > 1 {
        write!(
            out,
            ":{}",
            u16::from(slice.offset) + u16::from(slice.count) - 1
        )?;
    }
    if slice.groups > 1 {
        write!(out, ", vgx{}", slice.groups)?;
    }
    out.write_char(']')
}

fn offset(out: &mut impl fmt::Write, offset: super::Offset) -> fmt::Result {
    match offset {
        super::Offset::Immediate(value) => immediate(out, value as u64),
        super::Offset::VectorLength(value) => {
            immediate(out, value as u64)?;
            out.write_str(", mul vl")
        }
        super::Offset::Register(r) => r.write(out),
    }
}

impl Memory {
    fn write(self, out: &mut impl fmt::Write) -> fmt::Result {
        out.write_char('[')?;
        self.base.write(out)?;
        if self.writeback != Writeback::Post
            && (self.writeback == Writeback::Pre
                || !matches!(
                    self.offset,
                    super::Offset::Immediate(0) | super::Offset::VectorLength(0)
                ))
        {
            out.write_str(", ")?;
            offset(out, self.offset)?;
        }
        out.write_char(']')?;
        match self.writeback {
            Writeback::Pre => out.write_char('!'),
            Writeback::Post => {
                out.write_str(", ")?;
                offset(out, self.offset)
            }
            Writeback::None => Ok(()),
        }
    }
}

impl fmt::Display for Memory {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(out)
    }
}

impl Operand {
    fn write(self, out: &mut impl fmt::Write) -> fmt::Result {
        match self {
            Self::Register(r) => r.write(out),
            Self::PredicateSlice(s) => write!(
                out,
                "{}.{}[{}, {}]",
                s.register, s.element, s.index, s.offset
            ),
            Self::System(r) => {
                if let Some(name) = r.name() {
                    return lower(out, name);
                }
                let (op0, op1, crn, crm, op2) = r.fields();
                write!(out, "s{op0}_{op1}_c{crn}_c{crm}_{op2}")
            }
            Self::SysOp(op) => {
                if let Some(name) = op.name() {
                    return lower(out, name);
                }
                let (op1, crn, crm, op2) = op.fields();
                write!(out, "#{op1}, c{crn}, c{crm}, #{op2}")
            }
            Self::Pstate(p) => lower(out, p.name()),
            Self::List(list) => {
                out.write_str("{ ")?;
                for (i, reg) in list.registers().enumerate() {
                    if i > 0 {
                        out.write_str(", ")?;
                    }
                    RegOperand::vector(reg.register, reg.arrangement(), None).write(out)?;
                }
                out.write_str(" }")?;
                if let Some(index) = list.first.index() {
                    write!(out, "[{index}]")?;
                }
                Ok(())
            }
            Self::Tile(tile) => write!(out, "{tile}"),
            Self::TileSlice(slice) => {
                let direction = match slice.direction {
                    SliceDirection::Horizontal => "h",
                    SliceDirection::Vertical => "v",
                };
                write!(
                    out,
                    "za{}{direction}.{}[{}, {}",
                    slice.tile.number(),
                    slice.tile.element(),
                    slice.index,
                    slice.offset
                )?;
                if slice.count > 1 {
                    write!(
                        out,
                        ":{}",
                        u16::from(slice.offset) + u16::from(slice.count) - 1
                    )?;
                }
                out.write_char(']')
            }
            Self::ArraySlice(slice) => array(out, slice),
            Self::Zt0(table) => match table {
                Zt0::Whole => out.write_str("zt0"),
                Zt0::ByteOffset(n) => write!(out, "zt0[{n}]"),
                Zt0::VectorLength(n) => write!(out, "zt0[{n}, mul vl]"),
            },
            Self::TileMask(mask) => {
                let bits = mask.bits();
                if bits == 255 {
                    return out.write_str("{ za }");
                }
                if bits == 0 {
                    return out.write_str("{}");
                }
                out.write_char('{')?;
                for (i, tile) in mask.tiles().enumerate() {
                    out.write_str(if i == 0 { " " } else { ", " })?;
                    write!(out, "{tile}")?;
                }
                out.write_str(" }")
            }
            Self::Immediate(value) => immediate(out, value),
            Self::Float(value) => {
                let value = value.value();
                if value % 1.0 == 0.0 {
                    write!(out, "#{value:.1}")
                } else {
                    write!(out, "#{value}")
                }
            }
            Self::ShiftedImmediate(imm) => {
                immediate(out, imm.value)?;
                write!(
                    out,
                    ", {} #{}",
                    match imm.kind {
                        ImmShift::Lsl => "lsl",
                        ImmShift::Msl => "msl",
                    },
                    imm.shift
                )
            }
            Self::Condition(c) => write!(out, "{c}"),
            Self::Hint(hint) => out.write_str(match hint {
                Hint::Balanced => "",
                Hint::NotBalanced => "nb",
                Hint::Return => "r",
                Hint::Call => "c",
                Hint::Jump => "j",
                Hint::JumpCall => "jc",
                Hint::Keep => "keep",
                Hint::Stream => "strm",
                Hint::NoPriority => "",
                Hint::Priority => "ph",
                Hint::NoStoreSharedStream => "",
                Hint::StoreSharedStream => "stshstrm",
                Hint::Csync => "csync",
                Hint::Dsync => "dsync",
            }),
            Self::Prefetch(hint) => match hint {
                Prefetch::Memory(n) => {
                    if let Some(name) = super::generated::prefetch_name(n, false) {
                        lower(out, name)
                    } else {
                        immediate(out, u64::from(n))
                    }
                }
                Prefetch::Range(n) => {
                    if let Some(name) = super::generated::prefetch_name(n, true) {
                        lower(out, name)
                    } else {
                        immediate(out, u64::from(n))
                    }
                }
                Prefetch::Scalable(n) => immediate(out, u64::from(n)),
            },
            Self::Pattern(p) => {
                if let Some(name) = super::generated::pattern_name(p.bits()) {
                    lower(out, name)
                } else {
                    immediate(out, u64::from(p.bits()))
                }
            }
            Self::VectorCount(count) => write!(out, "vlx{}", count.get()),
            Self::Barrier(b) => {
                if let Some(name) = super::generated::barrier_name(b.bits(), b.is_nxs()) {
                    lower(out, name)
                } else {
                    immediate(out, u64::from(b.bits()))
                }
            }
            Self::Memory(memory) => memory.write(out),
            Self::Address(address) => write!(out, "{address:#x}"),
        }
    }
}

impl fmt::Display for Operand {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(out)
    }
}

impl fmt::Display for Instruction {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        Formatter::new().write(self, out)
    }
}
