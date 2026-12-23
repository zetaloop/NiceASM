use crate::format::{write_decimal, write_hex};
use alloc::string::String;
use core::fmt;

use super::decoder::legacy::prefix_flags;
use super::generated::{FMT_FLAGS, implicit_osz};
use super::instruction::NO_FLAGS;
use super::metadata::Slot;
use super::{
    Bitness, Broadcast, Code, FlowControl, Instruction, Memory, Mnemonic, Register, Repeat,
    Rounding,
};

const FMT_IMM_SIGNED: u8 = 1 << 0;
const FMT_EVAPX_SCC: u8 = 1 << 1;
const FMT_NO_PTR: u8 = 1 << 2;
pub(super) const FMT_MOFFS: u8 = 1 << 3;
const FMT_ATT_KEEP_ORDER: u8 = 1 << 4;
const FMT_X87_INT: u8 = 1 << 5;
const FMT_X87_FP: u8 = 1 << 6;
const FMT_ATT_MEM_SUFFIX: u8 = 1 << 7;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Syntax {
    #[default]
    Intel,
    Att,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolKind {
    Branch,
    Memory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Symbol<'a> {
    pub name: &'a str,
    pub offset: i64,
}

impl<'a> Symbol<'a> {
    #[inline]
    pub const fn new(name: &'a str) -> Self {
        Self { name, offset: 0 }
    }

    #[inline]
    pub const fn with_offset(name: &'a str, offset: i64) -> Self {
        Self { name, offset }
    }
}

#[derive(Clone, Copy)]
pub struct Formatted<'a> {
    formatter: Formatter,
    instruction: &'a Instruction,
}

impl fmt::Debug for Formatted<'_> {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for Formatted<'_> {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.formatter
            .render::<false>(self.instruction, f, no_symbols)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Formatter {
    bitness: Bitness,
    syntax: Syntax,
    position: Position,
}

#[derive(Debug, Clone, Copy)]
enum Position {
    Absolute,
    Start(u64),
    End(u64),
}

#[inline]
fn no_symbols(_: u64, _: SymbolKind) -> Option<Symbol<'static>> {
    None
}

const fn ptr_keyword(size: u16) -> Option<&'static str> {
    match size {
        1 => Some("byte ptr "),
        2 => Some("word ptr "),
        4 => Some("dword ptr "),
        6 => Some("fword ptr "),
        8 => Some("qword ptr "),
        10 => Some("tbyte ptr "),
        16 => Some("xmmword ptr "),
        32 => Some("ymmword ptr "),
        64 => Some("zmmword ptr "),
        _ => None,
    }
}

const fn width_char(bits: u16) -> char {
    match bits {
        8 => 'b',
        16 => 'w',
        32 => 'l',
        64 => 'q',
        _ => '\0',
    }
}

// Fixed copy sizes help concrete writers, but add branches to fmt::Formatter.
#[inline(always)]
fn write_name<const SHORT: bool>(out: &mut impl fmt::Write, name: &str) -> fmt::Result {
    match name.len() {
        2 if SHORT => out.write_str(&name[..2]),
        3 if SHORT => out.write_str(&name[..3]),
        4 if SHORT => out.write_str(&name[..4]),
        5 if SHORT => out.write_str(&name[..5]),
        _ => out.write_str(name),
    }
}

fn write_sym(out: &mut impl fmt::Write, sym: Symbol<'_>, spaced: bool) -> fmt::Result {
    out.write_str(sym.name)?;
    if sym.offset > 0 {
        out.write_str(if spaced { " + " } else { "+" })?;
        write_hex(out, sym.offset as u64)?;
    } else if sym.offset < 0 {
        out.write_str(if spaced { " - " } else { "-" })?;
        write_hex(out, sym.offset.unsigned_abs())?;
    }
    Ok(())
}

impl Formatter {
    #[inline]
    pub const fn new(bitness: Bitness, syntax: Syntax) -> Self {
        Self {
            bitness,
            syntax,
            position: Position::Absolute,
        }
    }

    #[inline]
    pub const fn intel(bitness: Bitness) -> Self {
        Self::new(bitness, Syntax::Intel)
    }

    #[inline]
    pub const fn att(bitness: Bitness) -> Self {
        Self::new(bitness, Syntax::Att)
    }

    /// Formats numeric IP-relative memory operands as displacements from `next_ip`.
    /// Without a position or a symbol, the formatter displays their resolved address.
    #[inline]
    pub const fn with_next_ip(mut self, next_ip: u64) -> Self {
        self.position = Position::End(next_ip);
        self
    }

    /// Formats numeric IP-relative memory operands from the instruction start.
    ///
    /// Reassembling `[rip + . + 0x17]` at the same address preserves the target even if the instruction length changes. Moving the text moves `.` with it.
    #[inline]
    pub const fn with_ip(mut self, ip: u64) -> Self {
        self.position = Position::Start(ip);
        self
    }

    #[inline]
    pub const fn bitness(&self) -> Bitness {
        self.bitness
    }

    #[inline]
    pub const fn syntax(&self) -> Syntax {
        self.syntax
    }

    #[inline]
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

    #[inline]
    pub fn write(&self, instruction: &Instruction, output: &mut impl fmt::Write) -> fmt::Result {
        self.write_with(instruction, output, no_symbols)
    }

    #[inline]
    pub fn write_with<'s, F>(
        &self,
        instruction: &Instruction,
        output: &mut impl fmt::Write,
        symbols: F,
    ) -> fmt::Result
    where
        F: FnMut(u64, SymbolKind) -> Option<Symbol<'s>>,
    {
        self.render::<true>(instruction, output, symbols)
    }

    fn render<'s, const SHORT: bool>(
        &self,
        inst: &Instruction,
        out: &mut impl fmt::Write,
        mut symbols: impl FnMut(u64, SymbolKind) -> Option<Symbol<'s>>,
    ) -> fmt::Result {
        let code = inst.code();
        let raw_id = code.0 as usize;
        if code == Code::INVALID || raw_id >= FMT_FLAGS.len() {
            return out.write_str("invalid");
        }

        let fmt_flags = FMT_FLAGS[raw_id];
        let mnem = code.mnemonic();
        let op_count = usize::from(inst.header.layout.count);
        let slots = &inst.header.layout.slots[..op_count];

        let sized = implicit_osz(code, self.bitness);
        let sized_name = sized
            && matches!(
                mnem,
                Mnemonic::CALL
                    | Mnemonic::CALL_FAR
                    | Mnemonic::JMP_FAR
                    | Mnemonic::PUSHA
                    | Mnemonic::POPA
                    | Mnemonic::PUSHF
                    | Mnemonic::POPF
            );
        if sized
            || inst.has_legacy_modifiers()
            || inst.raw_flags() & (1 << NO_FLAGS) != 0
            || inst.has_segment_prefix()
            || inst.address_size().is_some_and(|a| a != self.bitness)
        {
            self.write_prefixes(inst, sized && !sized_name, out)?;
        }

        let is_moffs64 = fmt_flags & FMT_MOFFS != 0
            && self.bitness == Bitness::Bits64
            && inst.address_size() != Some(Bitness::Bits32);

        match self.syntax {
            Syntax::Intel => {
                let name = if code == Code::MOV_GPR64_IMM64 || is_moffs64 {
                    "movabs"
                } else {
                    match mnem {
                        Mnemonic::CALL_FAR => {
                            if slots.first() == Some(&Slot::FarBranch) {
                                "call"
                            } else {
                                "call far"
                            }
                        }
                        Mnemonic::JMP_FAR => {
                            if slots.first() == Some(&Slot::FarBranch) {
                                "jmp"
                            } else {
                                "jmp far"
                            }
                        }
                        Mnemonic::RETF
                            if matches!(code, Code::RET_FAR_64 | Code::RET_FAR_IMMW_64) =>
                        {
                            "retfq"
                        }
                        _ => mnem.name(),
                    }
                };
                write_name::<SHORT>(out, name)?;
                if sized_name {
                    out.write_char(if self.bitness == Bitness::Bits16 {
                        'd'
                    } else {
                        'w'
                    })?;
                }
            }
            Syntax::Att => {
                self.write_att_mnemonic(inst, code, mnem, fmt_flags, is_moffs64, out)?;
            }
        }

        if self.syntax == Syntax::Intel
            && !inst.has_evex_modifiers()
            && fmt_flags & FMT_EVAPX_SCC == 0
        {
            for idx in 0..op_count {
                out.write_str(if idx == 0 { " " } else { ", " })?;
                self.write_operand::<SHORT>(inst, idx, fmt_flags, is_moffs64, out, &mut symbols)?;
            }
            return Ok(());
        }

        let mods = inst.modifiers();
        if fmt_flags & FMT_EVAPX_SCC != 0 || mods.default_flags != 0 {
            out.write_str(" {dfv=")?;
            let mut sep = false;
            for (flag_name, bit) in [("of", 8u8), ("sf", 4), ("zf", 2), ("cf", 1)] {
                if mods.default_flags & bit != 0 {
                    if sep {
                        out.write_char(',')?;
                    }
                    out.write_str(flag_name)?;
                    sep = true;
                }
            }
            out.write_char('}')?;
        }

        let has_sae = mods.rounding.is_some() || mods.suppress_exceptions;
        if op_count == 0 && !has_sae {
            return Ok(());
        }

        let len = op_count + usize::from(has_sae);
        let reverse = self.syntax == Syntax::Att && fmt_flags & FMT_ATT_KEEP_ORDER == 0;
        let sae = if has_sae {
            slots
                .iter()
                .position(|s| matches!(s, Slot::Immediate | Slot::Immediate2))
                .unwrap_or(op_count)
        } else {
            len
        };

        out.write_char(' ')?;
        for pos in 0..len {
            if pos > 0 {
                out.write_str(", ")?;
            }
            let n = if reverse { len - 1 - pos } else { pos };
            if n == sae {
                out.write_str(match mods.rounding {
                    Some(Rounding::Nearest) => "{rn-sae}",
                    Some(Rounding::Down) => "{rd-sae}",
                    Some(Rounding::Up) => "{ru-sae}",
                    Some(Rounding::Zero) => "{rz-sae}",
                    None => "{sae}",
                })?;
                continue;
            }
            let idx = n - usize::from(n > sae);
            if self.syntax == Syntax::Att
                && idx == 0
                && matches!(
                    code.flow_control(),
                    FlowControl::IndirectBranch | FlowControl::IndirectCall
                )
            {
                out.write_char('*')?;
            }
            self.write_operand::<SHORT>(inst, idx, fmt_flags, is_moffs64, out, &mut symbols)?;
            if idx == 0 {
                if let Some(mask) = mods.mask {
                    out.write_str(if self.syntax == Syntax::Att {
                        " {%"
                    } else {
                        " {"
                    })?;
                    write_name::<SHORT>(out, mask.name())?;
                    out.write_char('}')?;
                }
                if mods.zeroing {
                    out.write_str("{z}")?;
                }
            }
        }
        Ok(())
    }

    fn write_prefixes(
        &self,
        inst: &Instruction,
        sized: bool,
        out: &mut impl fmt::Write,
    ) -> fmt::Result {
        let code = inst.code();
        let mnem = code.mnemonic();
        let mods = inst.modifiers();
        let slots = &inst.header.layout.slots[..usize::from(inst.header.layout.count)];
        if mods.notrack {
            out.write_str("notrack ")?;
        } else if mods.segment != Register::INVALID {
            out.write_str(mods.segment.name())?;
            out.write_char(' ')?;
        }

        let need_asz_prefix = !matches!(mnem, Mnemonic::JCXZ | Mnemonic::JECXZ | Mnemonic::JRCXZ)
            && (!inst.has_memory()
                || (inst.base == Register::INVALID && inst.index == Register::INVALID));
        if need_asz_prefix
            && let Some(asz) = inst.address_size()
            && asz != self.bitness
        {
            out.write_str(match asz {
                Bitness::Bits16 => "addr16 ",
                Bitness::Bits32 => "addr32 ",
                Bitness::Bits64 => "addr64 ",
            })?;
        }

        let att_suffix = self.syntax == Syntax::Att
            && (matches!(mnem, Mnemonic::IRET | Mnemonic::RET | Mnemonic::RETF)
                || mnem == Mnemonic::PUSH && slots.first() == Some(&Slot::Immediate));
        if sized && !att_suffix {
            out.write_str(if self.bitness == Bitness::Bits16 {
                "data32 "
            } else {
                "data16 "
            })?;
        }

        let rkind = prefix_flags(code) & 7;
        if matches!(rkind, 4..=6) {
            match mods.repeat {
                Repeat::Repne => out.write_str("xacquire ")?,
                Repeat::Rep => out.write_str("xrelease ")?,
                Repeat::None => {}
            }
        }
        if mods.lock {
            out.write_str("lock ")?;
        }
        if !matches!(rkind, 4..=6) {
            let zf_rep = slots.is_empty()
                && matches!(
                    mnem,
                    Mnemonic::CMPSB
                        | Mnemonic::CMPSW
                        | Mnemonic::CMPSD
                        | Mnemonic::CMPSQ
                        | Mnemonic::SCASB
                        | Mnemonic::SCASW
                        | Mnemonic::SCASD
                        | Mnemonic::SCASQ
                );
            match (rkind, mods.repeat) {
                (3, Repeat::Repne) => out.write_str("bnd ")?,
                (_, Repeat::Rep) if zf_rep => out.write_str("repe ")?,
                (_, Repeat::Rep) => out.write_str("rep ")?,
                (_, Repeat::Repne) => out.write_str("repne ")?,
                _ => {}
            }
        }
        if mods.no_flags {
            out.write_str("{nf} ")?;
        }

        Ok(())
    }

    fn write_att_mnemonic(
        &self,
        inst: &Instruction,
        code: Code,
        mnem: Mnemonic,
        fmt_flags: u8,
        is_moffs64: bool,
        out: &mut impl fmt::Write,
    ) -> fmt::Result {
        let memory = inst.has_memory().then(|| inst.memory());
        if code == Code::MOV_GPR64_IMM64 {
            return out.write_str("movabsq");
        }
        if is_moffs64 {
            out.write_str("movabs")?;
            return out.write_char(width_char(code.memory_sizes().0 * 8));
        }
        match code {
            Code::FSUB_X87_ST0 => return out.write_str("fsubr"),
            Code::FSUBR_X87_ST0 => return out.write_str("fsub"),
            Code::FSUBP_X87_ST0 => return out.write_str("fsubrp"),
            Code::FSUBRP_X87_ST0 => return out.write_str("fsubp"),
            Code::FDIV_X87_ST0 => return out.write_str("fdivr"),
            Code::FDIVR_X87_ST0 => return out.write_str("fdiv"),
            Code::FDIVP_X87_ST0 => return out.write_str("fdivrp"),
            Code::FDIVRP_X87_ST0 => return out.write_str("fdivp"),
            _ => {}
        }

        let op_count = inst.header.layout.count;
        match mnem {
            Mnemonic::CBW => return out.write_str("cbtw"),
            Mnemonic::CWDE => return out.write_str("cwtl"),
            Mnemonic::CDQE => return out.write_str("cltq"),
            Mnemonic::CWD => return out.write_str("cwtd"),
            Mnemonic::CDQ => return out.write_str("cltd"),
            Mnemonic::CQO => return out.write_str("cqto"),
            Mnemonic::IRET => return out.write_str("iretw"),
            Mnemonic::IRETD => return out.write_str("iretl"),
            Mnemonic::IRETQ => return out.write_str("iretq"),
            Mnemonic::PUSHA => return out.write_str("pushaw"),
            Mnemonic::PUSHAD => return out.write_str("pushal"),
            Mnemonic::POPA => return out.write_str("popaw"),
            Mnemonic::POPAD => return out.write_str("popal"),
            Mnemonic::PUSHF => return out.write_str("pushfw"),
            Mnemonic::PUSHFD => return out.write_str("pushfl"),
            Mnemonic::PUSHFQ => return out.write_str("pushfq"),
            Mnemonic::POPF => return out.write_str("popfw"),
            Mnemonic::POPFD => return out.write_str("popfl"),
            Mnemonic::POPFQ => return out.write_str("popfq"),
            Mnemonic::SYSRET | Mnemonic::SYSEXIT if self.bitness == Bitness::Bits64 => {
                out.write_str(mnem.name())?;
                return out.write_char('l');
            }
            Mnemonic::MOVSD if op_count == 0 => return out.write_str("movsl"),
            Mnemonic::CMPSD if op_count == 0 => return out.write_str("cmpsl"),
            Mnemonic::STOSD => return out.write_str("stosl"),
            Mnemonic::LODSD => return out.write_str("lodsl"),
            Mnemonic::SCASD => return out.write_str("scasl"),
            Mnemonic::INSD => return out.write_str("insl"),
            Mnemonic::OUTSD => return out.write_str("outsl"),
            Mnemonic::MOVSX | Mnemonic::MOVZX | Mnemonic::MOVSXD => {
                let dst_bits = inst.registers[0].bit_size(self.bitness).unwrap_or(0);
                let src_bits = if inst.header.layout.slots[1] == Slot::Register {
                    inst.registers[1].bit_size(self.bitness).unwrap_or(0)
                } else {
                    code.memory_sizes().0 * 8
                };
                if mnem == Mnemonic::MOVSXD && dst_bits == src_bits {
                    return out.write_str("movsxd");
                }
                let stem = if mnem == Mnemonic::MOVZX {
                    "movz"
                } else {
                    "movs"
                };
                out.write_str(stem)?;
                out.write_char(width_char(src_bits))?;
                return out.write_char(width_char(dst_bits));
            }
            Mnemonic::CALL => {
                let sfx = if code == Code::CALL_NEAR_RELBR16
                    || (inst.header.layout.slots[0] == Slot::Register
                        && inst.registers[0].bit_size(self.bitness) == Some(16))
                    || memory.is_some_and(|m| m.size == 2)
                {
                    "callw"
                } else if self.bitness == Bitness::Bits64 {
                    "callq"
                } else if self.bitness == Bitness::Bits32 || code == Code::CALL_NEAR_RELBR32 {
                    "calll"
                } else {
                    "callw"
                };
                return out.write_str(sfx);
            }
            Mnemonic::CALL_FAR | Mnemonic::JMP_FAR => {
                let stem = if mnem == Mnemonic::CALL_FAR {
                    "lcall"
                } else {
                    "ljmp"
                };
                let sfx = match (code, code.memory_sizes().0) {
                    (Code::CALL_FAR_PTR32_IMMW | Code::JMP_FAR_PTR32_IMMW, _) | (_, 4) => 'w',
                    (_, 10) => 'q',
                    _ => 'l',
                };
                out.write_str(stem)?;
                return out.write_char(sfx);
            }
            Mnemonic::RET | Mnemonic::RETF => {
                let stem = if mnem == Mnemonic::RETF {
                    "lret"
                } else {
                    "ret"
                };
                let sfx = if matches!(
                    code,
                    Code::RET_NEAR_16
                        | Code::RET_NEAR_IMMW_16
                        | Code::RET_FAR_16
                        | Code::RET_FAR_IMMW_16
                ) {
                    'w'
                } else if matches!(
                    code,
                    Code::RET_NEAR_64
                        | Code::RET_NEAR_IMMW_64
                        | Code::RET_FAR_64
                        | Code::RET_FAR_IMMW_64
                ) {
                    'q'
                } else {
                    'l'
                };
                out.write_str(stem)?;
                return out.write_char(sfx);
            }
            Mnemonic::PUSH if inst.header.layout.slots[0] == Slot::Immediate => {
                let sfx = match code {
                    Code::PUSH_IMM16 | Code::PUSH_IMMB_16 => "pushw",
                    Code::PUSH_IMMB_64 => "pushq",
                    Code::PUSH_IMM32 if self.bitness == Bitness::Bits64 => "pushq",
                    _ => "pushl",
                };
                return out.write_str(sfx);
            }
            _ => {}
        }

        out.write_str(mnem.name())?;

        if let Some(mem) = memory {
            let unb = code.memory_sizes().0;
            if fmt_flags & FMT_X87_INT != 0 {
                let sfx = match unb {
                    2 => "s",
                    4 => "l",
                    8 => "ll",
                    _ => "",
                };
                return out.write_str(sfx);
            }
            if fmt_flags & FMT_X87_FP != 0 {
                let sfx = match unb {
                    4 => "s",
                    8 => "l",
                    10 => "t",
                    _ => "",
                };
                return out.write_str(sfx);
            }
            if fmt_flags & FMT_ATT_MEM_SUFFIX != 0 {
                let sfx = match unb {
                    1 => Some('b'),
                    2 => Some('w'),
                    4 => Some('l'),
                    8 => Some('q'),
                    16 if mem.broadcast.is_none() => Some('x'),
                    32 if mem.broadcast.is_none() => Some('y'),
                    64 if mem.broadcast.is_none() => Some('z'),
                    _ => None,
                };
                if let Some(ch) = sfx {
                    return out.write_char(ch);
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn write_operand<'s, const SHORT: bool>(
        &self,
        inst: &Instruction,
        idx: usize,
        fmt_flags: u8,
        is_moffs64: bool,
        out: &mut impl fmt::Write,
        symbols: &mut impl FnMut(u64, SymbolKind) -> Option<Symbol<'s>>,
    ) -> fmt::Result {
        let slot = inst.header.layout.slots[idx];
        match slot {
            Slot::Register => {
                let reg = inst.registers[idx];
                if self.syntax == Syntax::Att {
                    out.write_char('%')?;
                }
                write_name::<SHORT>(out, reg.name())
            }
            Slot::Immediate | Slot::Immediate2 => {
                let index = usize::from(slot == Slot::Immediate2);
                let val = inst.values[index];
                if self.syntax == Syntax::Att {
                    out.write_char('$')?;
                }
                if slot == Slot::Immediate && fmt_flags & FMT_IMM_SIGNED != 0 && (val as i64) < 0 {
                    out.write_char('-')?;
                    write_hex(out, (val as i64).unsigned_abs())
                } else {
                    write_hex(out, val)
                }
            }
            Slot::Branch => {
                let dest = inst.values[0];
                if self.syntax == Syntax::Att && inst.code().mnemonic() == Mnemonic::JMPABS {
                    out.write_char('$')?;
                }
                if let Some(sym) = symbols(dest, SymbolKind::Branch) {
                    write_sym(out, sym, self.syntax == Syntax::Intel)
                } else {
                    write_hex(out, dest)
                }
            }
            Slot::FarBranch => {
                let segment = (inst.values[0] >> 32) as u16;
                let offset = inst.values[0] as u32;
                if self.syntax == Syntax::Att {
                    out.write_char('$')?;
                    write_hex(out, u64::from(segment))?;
                    out.write_str(", $")?;
                    write_hex(out, u64::from(offset))
                } else {
                    write_hex(out, u64::from(segment))?;
                    out.write_char(':')?;
                    write_hex(out, u64::from(offset))
                }
            }
            Slot::Memory => {
                let mem = inst.memory();
                self.write_memory::<SHORT>(mem, fmt_flags, is_moffs64, out, symbols)?;
                if let Some(n) = mem.broadcast.and_then(Broadcast::count) {
                    out.write_str("{1to")?;
                    write_decimal(out, n)?;
                    out.write_char('}')?;
                }
                Ok(())
            }
        }
    }

    fn write_memory<'s, const SHORT: bool>(
        &self,
        mem: Memory,
        fmt_flags: u8,
        is_moffs64: bool,
        out: &mut impl fmt::Write,
        symbols: &mut impl FnMut(u64, SymbolKind) -> Option<Symbol<'s>>,
    ) -> fmt::Result {
        let eff_asz = mem.address_size.unwrap_or(self.bitness);
        match self.syntax {
            Syntax::Intel => {
                if fmt_flags & FMT_NO_PTR == 0
                    && let Some(kw) = ptr_keyword(mem.size)
                {
                    out.write_str(kw)?;
                }
                if mem.segment != Register::INVALID {
                    write_name::<SHORT>(out, mem.segment.name())?;
                    out.write_char(':')?;
                }
                out.write_char('[')?;
                if matches!(mem.base, Register::RIP | Register::EIP) {
                    self.write_ip_relative::<SHORT>(mem, out, symbols)?;
                } else if mem.base == Register::INVALID && mem.index == Register::INVALID {
                    let raw = mem.displacement as u64;
                    let addr = match eff_asz {
                        Bitness::Bits16 => raw & 0xffff,
                        Bitness::Bits32 => raw & 0xffff_ffff,
                        Bitness::Bits64 => raw,
                    };
                    if mem.segment == Register::INVALID
                        && let Some(sym) = symbols(addr, SymbolKind::Memory)
                    {
                        write_sym(out, sym, true)?;
                    } else if eff_asz == Bitness::Bits64 && !is_moffs64 && mem.displacement < 0 {
                        out.write_char('-')?;
                        write_hex(out, mem.displacement.unsigned_abs())?;
                    } else {
                        write_hex(out, addr)?;
                    }
                } else {
                    let mut started = false;
                    if mem.base != Register::INVALID {
                        write_name::<SHORT>(out, mem.base.name())?;
                        started = true;
                    }
                    if mem.index != Register::INVALID {
                        if started {
                            out.write_str(" + ")?;
                        }
                        write_name::<SHORT>(out, mem.index.name())?;
                        match mem.scale {
                            1 if !started => out.write_str("*1")?,
                            2 => out.write_str("*2")?,
                            4 => out.write_str("*4")?,
                            8 => out.write_str("*8")?,
                            _ => {}
                        }
                    }
                    if mem.displacement < 0 {
                        out.write_str(" - ")?;
                        write_hex(out, mem.displacement.unsigned_abs())?;
                    } else if mem.displacement > 0 {
                        out.write_str(" + ")?;
                        write_hex(out, mem.displacement as u64)?;
                    }
                }
                out.write_char(']')
            }
            Syntax::Att => {
                if mem.segment != Register::INVALID {
                    out.write_char('%')?;
                    write_name::<SHORT>(out, mem.segment.name())?;
                    out.write_char(':')?;
                }
                if matches!(mem.base, Register::RIP | Register::EIP) {
                    self.write_ip_relative::<SHORT>(mem, out, symbols)
                } else if mem.base == Register::INVALID && mem.index == Register::INVALID {
                    let raw = mem.displacement as u64;
                    let addr = match eff_asz {
                        Bitness::Bits16 => raw & 0xffff,
                        Bitness::Bits32 => raw & 0xffff_ffff,
                        Bitness::Bits64 => raw,
                    };
                    if mem.segment == Register::INVALID
                        && let Some(sym) = symbols(addr, SymbolKind::Memory)
                    {
                        write_sym(out, sym, false)
                    } else if eff_asz == Bitness::Bits64 && !is_moffs64 && mem.displacement < 0 {
                        out.write_char('-')?;
                        write_hex(out, mem.displacement.unsigned_abs())
                    } else {
                        write_hex(out, addr)
                    }
                } else {
                    if mem.displacement < 0 {
                        out.write_char('-')?;
                        write_hex(out, mem.displacement.unsigned_abs())?;
                    } else if mem.displacement > 0 {
                        write_hex(out, mem.displacement as u64)?;
                    }
                    out.write_char('(')?;
                    if mem.base != Register::INVALID {
                        out.write_char('%')?;
                        write_name::<SHORT>(out, mem.base.name())?;
                    }
                    if mem.index != Register::INVALID {
                        out.write_str(",%")?;
                        write_name::<SHORT>(out, mem.index.name())?;
                        match mem.scale {
                            2 => out.write_str(",2")?,
                            4 => out.write_str(",4")?,
                            8 => out.write_str(",8")?,
                            _ => {}
                        }
                    }
                    out.write_char(')')
                }
            }
        }
    }

    fn write_ip_relative<'s, const SHORT: bool>(
        &self,
        mem: Memory,
        out: &mut impl fmt::Write,
        symbols: &mut impl FnMut(u64, SymbolKind) -> Option<Symbol<'s>>,
    ) -> fmt::Result {
        let eip = mem.base == Register::EIP;
        let target = if eip {
            u64::from(mem.displacement as u32)
        } else {
            mem.displacement as u64
        };
        let delta = |ip| {
            let offset = target.wrapping_sub(ip);
            if eip {
                i64::from(offset as i32)
            } else {
                offset as i64
            }
        };
        let symbol = match (symbols(target, SymbolKind::Memory), self.position) {
            (Some(sym), _) => Some(sym),
            (None, Position::Absolute) => return write_hex(out, target),
            (None, Position::Start(ip)) => Some(Symbol::with_offset(".", delta(ip))),
            (None, Position::End(_)) => None,
        };
        let intel = self.syntax == Syntax::Intel;
        if intel {
            write_name::<SHORT>(out, mem.base.name())?;
        }
        if let Some(sym) = symbol {
            if intel {
                out.write_str(" + ")?;
            }
            write_sym(out, sym, intel)?;
        } else if let Position::End(next) = self.position {
            let disp = delta(next);
            if disp != 0 {
                if disp < 0 {
                    out.write_str(if intel { " - " } else { "-" })?;
                } else if intel {
                    out.write_str(" + ")?;
                }
                write_hex(out, disp.unsigned_abs())?;
            }
        }
        if !intel {
            out.write_str("(%")?;
            write_name::<SHORT>(out, mem.base.name())?;
            out.write_char(')')?;
        }
        Ok(())
    }
}
