//! A32 and Thumb assembly. Labels refer to byte addresses in the destination block.
use super::{
    Assembly, Block, FloatImm, Isa, Memory, Mnemonic, Offset, Operand, Psr, Register, Shift,
    ShiftKind, VReg,
};
pub use crate::text::ParseErrorKind;
pub type ParseError = crate::text::ParseError<super::Error>;
use crate::text::{self, Output, integer, number, word};
use alloc::vec::Vec;

pub fn parse(
    entry: impl Into<super::EntryState>,
    source: &str,
) -> Result<Block<'static>, ParseError> {
    let mut block = Block::new(entry);
    block.append_text(source)?;
    Ok(block)
}

pub(super) fn append(block: &mut Block, isa: Isa, source: &str) -> Result<(), ParseError> {
    let mut ops = Vec::new();
    text::append(block, source, |block, symbols, name, mut args, at| {
        if name.starts_with('.') {
            let [value] = args else {
                return Err("expected one instruction word".into());
            };
            let raw = integer(value)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("invalid instruction word")?;
            use super::Encoding;
            let encoding = if isa == Isa::A32 && name.eq_ignore_ascii_case(".inst") {
                Encoding::Arm
            } else if isa == Isa::T32 && name.eq_ignore_ascii_case(".inst.w") {
                Encoding::thumb(raw >> 16)
            } else if isa == Isa::T32 && name.eq_ignore_ascii_case(".inst.n") {
                Encoding::thumb(raw)
            } else {
                return Err("unknown directive".into());
            };
            if encoding != Encoding::Arm
                && (encoding == Encoding::Wide) != name.eq_ignore_ascii_case(".inst.w")
            {
                return Err("incorrect Thumb width".into());
            }
            block.raw(encoding, raw);
            return Ok(());
        }
        if let [arg] = args
            && let Some((op, Operand::It(state))) = Assembly::single(name, arg)
        {
            block.emit(op, &[Operand::It(state)]);
        } else {
            let request = Assembly::from_name(name).ok_or("unknown instruction")?;
            let m = request.mnemonic;
            let mut target = None;
            ops.clear();
            if m == Mnemonic::TSB
                && let [v] = args
                && v.eq_ignore_ascii_case("csync")
            {
                args = &[];
            }
            while let Some((&arg, rest)) = args.split_first() {
                args = rest;
                *at = arg;
                let operand = if m.takes_target()
                    && target.is_none()
                    && args.is_empty()
                    && !arg.starts_with(['[', '{', '#'])
                    && !(m == Mnemonic::BLX && Register::from_name(arg).is_some())
                    && let Some(label) = symbols.resolve(arg, || block.here())?
                {
                    target = Some(label);
                    Operand::Address(0)
                } else if arg.starts_with('[') {
                    let post = if rest.first().is_some_and(|s| !s.starts_with('{')) {
                        args = &[];
                        rest
                    } else {
                        &[]
                    };
                    memory(request, arg, post)?.into()
                } else if arg.starts_with('{') {
                    if matches!(m, Mnemonic::LDC | Mnemonic::STC)
                        && matches!(ops.last(), Some(Operand::Memory(_) | Operand::Address(_)))
                    {
                        let s = arg
                            .strip_prefix('{')
                            .and_then(|s| s.strip_suffix('}'))
                            .ok_or("invalid coprocessor option")?;
                        Operand::from(
                            integer(s.trim())
                                .and_then(|n| u8::try_from(n).ok())
                                .ok_or("invalid coprocessor option")?,
                        )
                    } else {
                        list(request, arg)?
                    }
                } else if let Some(r) = arg.strip_suffix('!') {
                    Register::from_name(r.trim_end())
                        .ok_or("invalid writeback register")?
                        .writeback()
                } else if let Some((r, index)) =
                    arg.strip_suffix(']').and_then(|v| v.split_once('['))
                {
                    VReg::from_name(r)
                        .ok_or("invalid vector register")?
                        .lane(index.trim().parse().map_err(|_| "invalid lane")?)
                } else if let Some(v) = Operand::from_name(arg) {
                    v
                } else if let Some(n) = number(unhash(arg)) {
                    Operand::from(n)
                } else if arg.starts_with('#') && arg.contains('.') {
                    Operand::Float(FloatImm::new(
                        unhash(arg).parse().map_err(|_| "invalid float")?,
                    ))
                } else if ShiftKind::from_name(word(arg).0).is_some() {
                    shift(arg)?.into()
                } else if m == Mnemonic::SETEND
                    && (arg.eq_ignore_ascii_case("be") || arg.eq_ignore_ascii_case("le"))
                {
                    Operand::BigEndian(arg.eq_ignore_ascii_case("be"))
                } else if matches!(m, Mnemonic::CPSIE | Mnemonic::CPSID) {
                    Operand::Interrupts(mask(arg, b"fia")?)
                } else if matches!(m, Mnemonic::MSR | Mnemonic::MRS) {
                    psr(arg)?.into()
                } else if m.takes_target() && target.is_none() && !arg.starts_with('#') {
                    target = Some(symbols.target(arg, || block.here())?);
                    Operand::Address(0)
                } else {
                    return Err("invalid operand".into());
                };
                ops.push(operand);
            }
            *at = name;
            request.resolve_address(&mut ops).ok_or("invalid address")?;
            if let Some(label) = target {
                block.emit_target(request, &ops, label);
            } else {
                block.emit(request, &ops);
            }
        }
        if let Some(error) = block.assembly_error() {
            return Err(ParseErrorKind::Assembly(error));
        }
        Ok(())
    })
}
fn unhash(s: &str) -> &str {
    s.strip_prefix('#').unwrap_or(s)
}
fn shift(arg: &str) -> text::Result<Shift> {
    if arg.eq_ignore_ascii_case("rrx") {
        return Ok(Shift::Rrx);
    }
    let (name, n) = word(arg);
    let kind = ShiftKind::from_name(name).ok_or("invalid shift")?;
    if let Some(reg) = Register::from_name(n) {
        return Ok(Shift::Register(kind, reg));
    }
    Ok(Shift::Immediate(
        kind,
        integer(unhash(n))
            .and_then(|v| v.try_into().ok())
            .ok_or("invalid shift amount")?,
    ))
}
fn offset(s: &str, modifier: Option<&str>) -> text::Result<Offset> {
    if let Some(n) = integer(unhash(s)) {
        if modifier.is_some() {
            return Err("shift on immediate offset");
        }
        return Ok(Offset::Immediate(
            n.try_into().map_err(|_| "offset out of range")?,
        ));
    }
    let index = Register::from_name(s.strip_prefix(['-', '+']).unwrap_or(s).trim_start())
        .ok_or("invalid index")?;
    Ok(Offset::Register {
        index,
        subtract: s.starts_with('-'),
        shift: modifier
            .map(shift)
            .transpose()?
            .unwrap_or(Shift::Immediate(ShiftKind::Lsl, 0)),
    })
}
fn memory(op: Assembly, s: &str, post: &[&str]) -> text::Result<Memory> {
    let pre = s.ends_with('!');
    let body = s
        .strip_prefix('[')
        .and_then(|v| {
            v.strip_suffix('!')
                .unwrap_or(v)
                .trim_end()
                .strip_suffix(']')
        })
        .ok_or("invalid address")?;
    let mut parts = body.split(',').map(str::trim);
    let first = parts.next().unwrap();
    let (base, align) = if let Some((r, n)) = first.split_once(':') {
        let bits = n
            .trim()
            .parse::<u16>()
            .ok()
            .filter(|n| *n >= 8 && n.is_power_of_two())
            .ok_or("invalid alignment")?;
        (
            r.trim_end(),
            u8::try_from(bits / 8).map_err(|_| "invalid alignment")?,
        )
    } else {
        (first, 0)
    };
    let base = Register::from_name(base).ok_or("invalid base register")?;
    let off = parts.next();
    let modifier = parts.next();
    if parts.next().is_some() {
        return Err("too many address terms");
    }
    let mut mem = match (pre, off, post) {
        (true, None, []) => op.writeback(base),
        (false, None, []) => Memory::new(base, 0),
        (true, Some(n), []) => Memory::pre(base, offset(n, modifier)?),
        (false, Some(n), []) => Memory::new(base, offset(n, modifier)?),
        (false, None, [n]) => Memory::post(base, offset(n, None)?),
        (false, None, [n, shift]) => Memory::post(base, offset(n, Some(shift))?),
        _ => return Err("invalid post-index"),
    };
    mem.alignment = align;
    Ok(mem)
}
fn list(op: Assembly, s: &str) -> text::Result<Operand> {
    let body = s
        .strip_prefix('{')
        .and_then(|v| {
            v.strip_suffix('^')
                .unwrap_or(v)
                .trim_end()
                .strip_suffix('}')
        })
        .ok_or("invalid list")?;
    let mut parts = Vec::new();
    let mut lane = None;
    for item in body.split(',').map(str::trim) {
        let (name, view) = if let Some((name, l)) = item.split_once('[') {
            let l = l.strip_suffix(']').ok_or("invalid lane")?.trim();
            (
                name,
                Some(if l.is_empty() {
                    None
                } else {
                    Some(l.parse::<u8>().map_err(|_| "invalid lane")?)
                }),
            )
        } else {
            (item, None)
        };
        if !parts.is_empty() && lane != view {
            return Err("inconsistent lanes");
        }
        lane = view;
        let (first, last) = if let Some((r, e)) = name.split_once('-') {
            (
                r.trim_end(),
                Some(Operand::from_name(e.trim_start()).ok_or("invalid register")?),
            )
        } else {
            (name, None)
        };
        parts.push((Operand::from_name(first).ok_or("invalid register")?, last));
    }
    let value = Operand::register_list(&parts).ok_or("invalid register list")?;
    match (value, lane, s.ends_with('^')) {
        (Operand::Vectors(v), Some(Some(i)), false) => Ok(v.lane(i)),
        (Operand::Vectors(v), Some(None), false) => Ok(v.broadcast()),
        (_, None, true) => op.user_list(value).ok_or("invalid user list"),
        (_, None, false) => Ok(value),
        _ => Err("invalid list modifier"),
    }
}
fn mask(s: &str, letters: &[u8]) -> text::Result<u8> {
    if s.is_empty() {
        return Err("empty mask");
    }
    let mut bits = 0;
    for b in s.bytes() {
        let pos = letters
            .iter()
            .position(|c| c.eq_ignore_ascii_case(&b))
            .ok_or("invalid field")?;
        if bits & (1 << pos) != 0 {
            return Err("duplicate field");
        }
        bits |= 1 << pos;
    }
    Ok(bits)
}
fn psr(arg: &str) -> text::Result<Psr> {
    let (name, suffix) = arg.split_once('_').unwrap_or((arg, ""));
    if name.eq_ignore_ascii_case("apsr") {
        return match suffix.to_ascii_lowercase().as_str() {
            "" => Ok(Psr::CPSR),
            "g" => Ok(Psr::APSR_G),
            "nzcvq" => Ok(Psr::APSR_NZCVQ),
            "nzcvqg" => Ok(Psr::APSR_NZCVQG),
            _ => Err("invalid APSR fields"),
        };
    }
    let psr = if name.eq_ignore_ascii_case("cpsr") {
        Psr::CPSR
    } else if name.eq_ignore_ascii_case("spsr") {
        Psr::SPSR
    } else {
        return Err("invalid status register");
    };
    if name == arg {
        Ok(psr)
    } else {
        Ok(psr.fields(mask(suffix, b"cxsf")?))
    }
}
