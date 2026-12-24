//! Intel syntax with absolute branch targets and IP-relative displacements.
//! `[rip + 8]` counts from the end of the emitted instruction. `[rip + . + 8]`
//! refers to a label eight bytes from its start, even if its encoding changes length.
use super::{
    Assembly, Binding, Bitness, Block, Broadcast, Code, Memory, Mnemonic, Modifiers, Operand,
    Register, RegisterClass, Repeat, Rounding,
    block::Node,
    formatter::FMT_MOFFS,
    generated::{FMT_FLAGS, implicit_osz},
};
pub use crate::text::ParseErrorKind;
pub type ParseError = crate::text::ParseError<super::AssembleError>;
use crate::text::{self, Symbols, integer, number, terms, word};
use alloc::vec::Vec;

pub fn parse(mode: impl Into<super::CodeMode>, source: &str) -> Result<Block, ParseError> {
    let mut block = Block::new(mode);
    block.append_text(source)?;
    Ok(block)
}

pub(super) fn append(block: &mut Block, source: &str) -> Result<(), ParseError> {
    let mut ops = Vec::new();
    text::append(block, source, |b, labels, op, args, at| {
        ops.clear();
        instruction(b, labels, op, args, &mut ops, at)
    })
}

fn instruction<'a>(
    b: &mut Block,
    labels: &Symbols,
    mut name: &'a str,
    args: &[&'a str],
    ops: &mut Vec<Operand>,
    at: &mut &'a str,
) -> Result<(), ParseErrorKind<super::AssembleError>> {
    let mut mods = Modifiers::new();
    let mut binding = Binding::Operand;
    let mut size = None;
    let mut first = args.first().copied().unwrap_or("");
    loop {
        if name.eq_ignore_ascii_case("lock") && !mods.lock {
            mods.lock = true;
        } else if name.eq_ignore_ascii_case("notrack") && !mods.notrack {
            mods.notrack = true;
        } else if name.eq_ignore_ascii_case("{nf}") && !mods.no_flags {
            mods.no_flags = true;
        } else if let Some(r) = segment(name)
            && mods.segment == Register::INVALID
        {
            mods.segment = r;
        } else if let Some(width) = width_prefix(name, "addr")
            && mods.address_size.is_none()
        {
            mods.address_size = Some(width);
        } else if let Some(width) = width_prefix(name, "data")
            && size.is_none()
        {
            size = Some(width);
        } else if mods.repeat == Repeat::None
            && ["rep", "repz", "repe", "xrelease"]
                .iter()
                .any(|s| name.eq_ignore_ascii_case(s))
        {
            mods.repeat = Repeat::Rep;
        } else if mods.repeat == Repeat::None
            && ["repne", "repnz", "xacquire", "bnd"]
                .iter()
                .any(|s| name.eq_ignore_ascii_case(s))
        {
            mods.repeat = Repeat::Repne;
        } else {
            break;
        }
        (name, first) = word(first);
    }
    let absolute = name.eq_ignore_ascii_case("movabs");
    let mut request = if let Some(op) = Assembly::from_name(name) {
        op
    } else {
        match name.to_ascii_lowercase().as_str() {
            "movabs" => Mnemonic::MOV.into(),
            "je" => Mnemonic::JZ.into(),
            "jne" => Mnemonic::JNZ.into(),
            "pushfw" => Mnemonic::PUSHF.into(),
            "popfw" => Mnemonic::POPF.into(),
            "pushaw" => Mnemonic::PUSHA.into(),
            "popaw" => Mnemonic::POPA.into(),
            "jmpw" | "jmpd" if size.is_none() => {
                size = Some(if name.eq_ignore_ascii_case("jmpw") {
                    Bitness::Bits16
                } else {
                    Bitness::Bits32
                });
                Mnemonic::JMP.into()
            }
            _ => return Err("unknown instruction".into()),
        }
    };
    if word(first).0.eq_ignore_ascii_case("far") {
        request.mnemonic = far(request.mnemonic)?;
        first = word(first).1;
    }
    if first
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("{dfv="))
    {
        let (values, rest) = first[5..].split_once('}').ok_or("invalid default flags")?;
        if !values.is_empty() {
            for v in values.split(',') {
                mods.default_flags |= match v.trim().to_ascii_lowercase().as_str() {
                    "of" => 8,
                    "sf" => 4,
                    "zf" => 2,
                    "cf" => 1,
                    _ => return Err("unknown flag".into()),
                };
            }
        }
        first = rest.trim_start();
    }
    if first.is_empty() && args.len() > 1 {
        return Err("missing operand".into());
    }
    for a in core::iter::once(first)
        .filter(|a| !a.is_empty())
        .chain(args.iter().skip(1).copied())
    {
        *at = a;
        let (plain, mut decorators) = a.split_at(text::delimiter(a, b'{').unwrap_or(a.len()));
        let plain = plain.trim_end();
        if !plain.is_empty() {
            let operand = if plain.starts_with('"')
                && request.mnemonic.takes_target()
                && matches!(binding, Binding::Operand)
            {
                binding = Binding::Target(labels.target(plain, || b.here())?);
                Operand::Branch(0)
            } else if plain.contains('[') {
                let mut mem = memory(plain, labels, &mut binding, || b.here())?;
                mem.address_size = mods.address_size.take();
                if mods.segment != Register::INVALID {
                    if mem.segment != Register::INVALID {
                        return Err("duplicate segment".into());
                    }
                    mem.segment = core::mem::take(&mut mods.segment);
                }
                binding.memory(mem)
            } else if let Some(r) = Register::from_name(plain) {
                r.into()
            } else if let Some(v) = number(plain) {
                Operand::Immediate(v)
            } else if let Some((s, o)) = plain.split_once(':') {
                request.mnemonic = far(request.mnemonic)?;
                Operand::FarBranch {
                    segment: integer(s.trim())
                        .and_then(|v| v.try_into().ok())
                        .ok_or("invalid segment")?,
                    offset: integer(o.trim())
                        .and_then(|v| v.try_into().ok())
                        .ok_or("invalid offset")?,
                }
            } else if request.mnemonic.takes_target() && matches!(binding, Binding::Operand) {
                binding = Binding::Target(labels.target(plain, || b.here())?);
                Operand::Branch(0)
            } else {
                return Err("invalid operand".into());
            };
            ops.push(operand);
        }
        while !decorators.is_empty() {
            let (item, rest) = decorators
                .strip_prefix('{')
                .and_then(|s| s.split_once('}'))
                .ok_or("invalid decorator")?;
            let token = item.to_ascii_lowercase();
            match token.as_str() {
                "z" if ops.len() == 1 && !plain.is_empty() && !mods.zeroing => mods.zeroing = true,
                "sae" | "rn-sae" | "rd-sae" | "ru-sae" | "rz-sae"
                    if plain.is_empty() && !mods.suppress_exceptions =>
                {
                    mods.suppress_exceptions = true;
                    mods.rounding = match token.as_str() {
                        "rn-sae" => Some(Rounding::Nearest),
                        "rd-sae" => Some(Rounding::Down),
                        "ru-sae" => Some(Rounding::Up),
                        "rz-sae" => Some(Rounding::Zero),
                        _ => None,
                    };
                }
                s if let Some(n) = s.strip_prefix("1to")
                    && let Some(Operand::Memory(mem)) = ops.last_mut()
                    && !plain.is_empty()
                    && mem.broadcast.is_none() =>
                {
                    mem.broadcast = Some(
                        n.parse()
                            .ok()
                            .and_then(Broadcast::from_count)
                            .ok_or("invalid broadcast")?,
                    );
                }
                _ if ops.len() == 1
                    && !plain.is_empty()
                    && mods.mask.is_none()
                    && let Some(k) = Register::from_name(item)
                    && k.class() == RegisterClass::MASK =>
                {
                    mods.mask = Some(k)
                }
                _ => return Err("invalid operand modifier".into()),
            }
            decorators = rest.trim_start();
        }
    }
    *at = name;
    request.resolve_address(ops);
    let filter: Option<fn(Code, Bitness) -> bool> = if let Some(width) = size {
        if request.size.is_some() || absolute {
            return Err("conflicting width".into());
        }
        if request.mnemonic.accepts_size(width) {
            request.size = Some(width);
            None
        } else if width
            == if b.bitness() == Bitness::Bits16 {
                Bitness::Bits32
            } else {
                Bitness::Bits16
            }
        {
            Some(implicit_osz)
        } else {
            return Err("invalid operand width".into());
        }
    } else if absolute {
        Some(|code, _| code == Code::MOV_GPR64_IMM64 || FMT_FLAGS[code.0 as usize] & FMT_MOFFS != 0)
    } else if matches!(
        request.mnemonic,
        Mnemonic::FLDENV | Mnemonic::FNSTENV | Mnemonic::FNSAVE | Mnemonic::FRSTOR
    ) {
        Some(|code, bits| !implicit_osz(code, bits))
    } else if request.mnemonic == Mnemonic::NOP
        && matches!(ops.as_slice(), [Operand::Register(_), Operand::Register(_)])
    {
        // The register encodings of 0F 0D are undefined on AMD.
        Some(|code, _| code.opcode().byte != 0x0d)
    } else {
        None
    };
    b.add_filtered(request.with_modifiers(mods), ops, binding, filter);
    if let Some(Node::Error { kind, .. }) = b.nodes.last() {
        return Err(match *kind {
            super::BlockErrorKind::Assemble(e) => ParseErrorKind::Assembly(e),
            super::BlockErrorKind::Encode(e) => ParseErrorKind::Assembly(e.into()),
            _ => unreachable!(),
        });
    }
    Ok(())
}

fn far(m: Mnemonic) -> text::Result<Mnemonic> {
    match m {
        Mnemonic::CALL => Ok(Mnemonic::CALL_FAR),
        Mnemonic::JMP => Ok(Mnemonic::JMP_FAR),
        _ => Err("invalid far transfer"),
    }
}
fn width_prefix(name: &str, prefix: &str) -> Option<Bitness> {
    let (base, n) = name.split_at_checked(prefix.len())?;
    if !base.eq_ignore_ascii_case(prefix) {
        return None;
    }
    match n {
        "16" => Some(Bitness::Bits16),
        "32" => Some(Bitness::Bits32),
        "64" => Some(Bitness::Bits64),
        _ => None,
    }
}
fn segment(name: &str) -> Option<Register> {
    Register::from_name(name).filter(|r| r.class() == RegisterClass::SR)
}

fn memory(
    s: &str,
    labels: &Symbols,
    binding: &mut Binding,
    here: impl FnOnce() -> super::Label,
) -> text::Result<Memory> {
    let (pre, addr) = s
        .strip_suffix(']')
        .and_then(|s| s.split_once('['))
        .ok_or("invalid address")?;
    let mut mem = Memory::default();
    let mut pre = pre.trim();
    if let Some(seg) = pre.strip_suffix(':') {
        let (prefix, reg) = seg
            .trim_end()
            .rsplit_once(char::is_whitespace)
            .unwrap_or(("", seg.trim_end()));
        mem.segment = segment(reg).ok_or("invalid segment register")?;
        pre = prefix.trim_end();
    }
    if !pre.is_empty() {
        let (kind, ptr) = word(pre);
        if !ptr.is_empty() && !ptr.eq_ignore_ascii_case("ptr") {
            return Err("invalid memory width");
        }
        mem.size = match kind.to_ascii_lowercase().as_str() {
            "byte" => 1,
            "word" => 2,
            "dword" => 4,
            "fword" => 6,
            "qword" => 8,
            "tbyte" => 10,
            "xmmword" => 16,
            "ymmword" => 32,
            "zmmword" => 64,
            _ => return Err("unknown memory width"),
        };
    }
    if addr.trim().is_empty() {
        return Err("empty address");
    }
    let mut delta = 0i128;
    let mut symbol = None;
    for (neg, part) in terms(addr.trim()) {
        if let Some(n) = integer(part) {
            delta = delta
                .checked_add(if neg { -n } else { n })
                .ok_or("displacement overflow")?;
            continue;
        }
        if neg || part.is_empty() {
            return Err("invalid address term");
        }
        if !part.starts_with('"')
            && let Some((a, c)) = part.split_once('*')
        {
            let (a, c) = (a.trim(), c.trim());
            let (reg, scale) = Register::from_name(a)
                .map(|r| (r, c))
                .or_else(|| Register::from_name(c).map(|r| (r, a)))
                .ok_or("invalid index register")?;
            if mem.index != Register::INVALID {
                return Err("multiple index registers");
            }
            mem.index = reg;
            mem.scale = integer(scale)
                .and_then(|n| n.try_into().ok())
                .filter(|n| matches!(n, 1 | 2 | 4 | 8))
                .ok_or("invalid scale")?;
        } else if let Some(reg) = Register::from_name(part) {
            if mem.base == Register::INVALID
                && !matches!(
                    reg.class(),
                    RegisterClass::XMM | RegisterClass::YMM | RegisterClass::ZMM
                )
            {
                mem.base = reg;
            } else if mem.index == Register::INVALID {
                mem.index = reg;
            } else {
                return Err("too many address registers");
            }
        } else if symbol.is_none() {
            symbol = Some(part.strip_prefix('@').unwrap_or(part));
        } else {
            return Err("multiple address labels");
        }
    }
    if matches!(mem.base, Register::RIP | Register::EIP) && mem.index != Register::INVALID {
        return Err("unexpected index in IP-relative address");
    }
    if let Some(name) = symbol {
        if !matches!(mem.base, Register::RIP | Register::EIP | Register::INVALID)
            || !matches!(binding, Binding::Operand)
        {
            return Err("expected an absolute or IP-relative address");
        }
        let offset = i64::try_from(delta).map_err(|_| "label offset overflow")?;
        *binding = if name == "." && mem.base == Register::INVALID {
            Binding::Target(here() + offset)
        } else if name == "." {
            Binding::FromStart(offset)
        } else {
            Binding::Target(labels.named(name)?.ok_or("unknown label")? + offset)
        };
    } else if mem.base == Register::INVALID && mem.index == Register::INVALID && delta >= 0 {
        mem.displacement = u64::try_from(delta).map_err(|_| "address overflow")? as i64;
    } else {
        mem.displacement = delta.try_into().map_err(|_| "displacement overflow")?;
    }
    Ok(mem)
}
