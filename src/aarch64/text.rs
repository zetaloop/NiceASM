//! A64 assembly. Numeric branch operands are byte addresses. `.` is the instruction's address.
use super::{
    Arrangement, ArraySlice, Barrier, Block, Condition, FloatImm, Hint, Memory, Mnemonic,
    ModifierKind, Offset, Operand, PredicatePattern, PredicateSlice, Predication, Prefetch,
    PstateField, RegList, RegOperand, Register, SliceDirection, SysOp, SysReg, Target, Tile,
    TileMask, VectorCount, Zt0, generated,
};
pub use crate::text::ParseErrorKind;
pub type ParseError = crate::text::ParseError<super::Error>;
use crate::text::{self, Output, Symbols, integer, number, word};
use alloc::vec::Vec;

pub fn parse(source: &str) -> Result<Block<'static>, ParseError> {
    let mut block = Block::new();
    block.append_text(source)?;
    Ok(block)
}

pub(super) fn append(block: &mut Block, source: &str) -> Result<(), ParseError> {
    let mut operands = Vec::new();
    text::append(block, source, |block, labels, name, args, at| {
        if name.eq_ignore_ascii_case(".inst") {
            let [value] = args else {
                return Err("expected one instruction word".into());
            };
            let raw = integer(value)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("invalid instruction word")?;
            block.fixed(&raw.to_le_bytes(), true);
            return Ok(());
        }
        operands.clear();
        instruction(block, labels, name, args, &mut operands, at)
    })
}

fn instruction<'a>(
    block: &mut Block,
    labels: &Symbols,
    name: &'a str,
    mut args: &[&'a str],
    ops: &mut Vec<Operand>,
    at: &mut &'a str,
) -> Result<(), ParseErrorKind<super::Error>> {
    let op = if let Some((base, suffix)) = name.split_once('.') {
        let op = Mnemonic::from_name(base).ok_or("unknown instruction")?;
        ops.push(
            Condition::from_name(suffix)
                .ok_or("invalid condition")?
                .into(),
        );
        op
    } else {
        Mnemonic::from_name(name).ok_or("unknown instruction")?
    };
    let mut target = None;
    let mut low = None;
    let mut punctuation = u16::from(name.contains('.'));
    while let Some((&arg, rest)) = args.split_first() {
        args = rest;
        *at = arg;
        if op.takes_target()
            && rest.is_empty()
            && let Some(label) = labels.resolve(arg, || block.here())?
        {
            target = Some(label);
            ops.push(Operand::Address(0));
            continue;
        }
        let (kind, amount) = word(arg);
        if kind.eq_ignore_ascii_case("mul") && !amount.is_empty() && rest.is_empty() {
            ops.push(Operand::Immediate(
                number(unhash(amount)).ok_or("invalid multiplier")?,
            ));
            punctuation |= 1 << 10;
            continue;
        }
        if let Some(previous) = ops.last_mut()
            && (ModifierKind::from_name(kind).is_some() || kind.eq_ignore_ascii_case("msl"))
        {
            let n = if amount.is_empty() { 0 } else { small(amount)? };
            *previous = previous
                .modified(kind, n)
                .ok_or("invalid shift or extension")?;
            continue;
        }
        let operand = if let Some(r) = arg.strip_suffix('!').map(str::trim_end)
            && !r.contains(',')
        {
            let shift = ops.len() * 2;
            if shift >= 8 {
                return Err("unexpected writeback".into());
            }
            let value = if let Some(r) = r.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
                punctuation |= 2 << shift;
                r.trim()
            } else {
                r
            };
            punctuation |= 4 << shift;
            Register::from_name(value)
                .ok_or("invalid writeback register")?
                .into()
        } else if arg.starts_with('[') {
            let (s, pre) = arg
                .strip_suffix('!')
                .map_or((arg, false), |s| (s.trim_end(), true));
            let body = s
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or("invalid memory operand")?;
            let mut parts = body.splitn(2, ',').map(str::trim);
            let base = register(parts.next().unwrap()).ok_or("invalid base")?;
            let offset = parts.next();
            let mem = if let Some(s) = offset {
                let (s, modifier) = match text::delimiter(s, b',') {
                    Some(i) if s[i + 1..].contains(',') => {
                        return Err("too many address terms".into());
                    }
                    Some(i) => (s[..i].trim_end(), Some(s[i + 1..].trim_start())),
                    None => (s, None),
                };
                let off = if let Some(label) = lo12(s) {
                    if pre || modifier.is_some() {
                        return Err("invalid page offset".into());
                    }
                    low = Some(label);
                    Offset::from(0)
                } else {
                    address_offset(s, modifier)?
                };
                if pre {
                    Memory::pre(base, off)
                } else {
                    Memory::new(base, off)
                }
            } else if !pre && let [post] = args {
                args = &[];
                Memory::post(base, address_offset(post, None)?)
            } else {
                Memory::new(base, 0)
            };
            mem.into()
        } else if let Some(label) = lo12(arg) {
            if op != Mnemonic::ADD || !rest.is_empty() {
                return Err("invalid page offset".into());
            }
            low = Some(label);
            Operand::Immediate(0)
        } else if matches!(op, Mnemonic::SYS | Mnemonic::SYSP | Mnemonic::SYSL)
            && arg.starts_with('#')
        {
            let [crn, crm, op2, tail @ ..] = args else {
                return Err("incomplete system operation".into());
            };
            args = tail;
            let cr = |s: &str| {
                s.strip_prefix(['c', 'C'])
                    .and_then(|v| v.parse::<u8>().ok())
                    .ok_or("invalid system field")
            };
            SysOp::new(small(arg)?, cr(crn)?, cr(crm)?, small(op2)?)
                .ok_or("invalid system operation")?
                .into()
        } else if ops.is_empty()
            && (matches!(op, Mnemonic::SMSTART | Mnemonic::SMSTOP)
                || op == Mnemonic::MSR && matches!(rest,[v] if number(unhash(v)).is_some()))
        {
            PstateField::from_spelling(arg, op)
                .ok_or("invalid PSTATE field")?
                .into()
        } else if let Some(group) = arg.strip_prefix('{') {
            let (body, tail) = group.split_once('}').ok_or("invalid register list")?;
            let body = body.trim();
            if tail.is_empty() && (body.eq_ignore_ascii_case("zt0") || body.contains('[')) {
                if !ops.is_empty() {
                    return Err("unexpected group".into());
                }
                punctuation |= 1 << 9;
                slice(body)?
            } else if op == Mnemonic::ZERO && tail.is_empty() {
                Operand::TileMask(tile_mask(body)?)
            } else {
                list(body, tail)?
            }
        } else if let Some(v) = register(arg) {
            v.into()
        } else if let Some(t) = tile(arg) {
            t.into()
        } else if arg.contains('[') || arg.eq_ignore_ascii_case("zt0") {
            slice(arg)?
        } else if let Some(v) = number(unhash(arg)) {
            Operand::Immediate(v)
        } else if op.takes_target() && args.is_empty() && !arg.starts_with('#') {
            target = Some(labels.target(arg, || block.here())?);
            Operand::Address(0)
        } else if let Some(c) = Condition::from_name(arg) {
            c.into()
        } else if arg.contains('.') && arg.starts_with('#') {
            Operand::Float(FloatImm::new(
                unhash(arg).parse().map_err(|_| "invalid float")?,
            ))
        } else {
            named(op, arg).ok_or("invalid operand")?
        };
        ops.push(operand);
    }
    *at = name;
    op.resolve_address(ops);
    let inst = block.assemble(op, ops).map_err(ParseErrorKind::Assembly)?;
    let flags = inst.code().format_flags();
    let multiplier = flags & 1 << 10 != 0 && ops.len() == inst.code().slots().len();
    if flags & 0x3ff != punctuation & 0x3ff || multiplier != (punctuation & 1 << 10 != 0) {
        return Err("invalid condition, grouping or writeback".into());
    }
    if let Some(expr) = low {
        let t = if let Some(n) = number(expr) {
            Target::Address(n)
        } else {
            labels.target(expr, || block.here())?
        };
        block.push_lo12(inst, t);
    } else if let Some(t) = target {
        block.push_target(inst, t);
    } else {
        block.push(inst);
    }
    if let Some(error) = block.assembly_error() {
        return Err(ParseErrorKind::Assembly(error));
    }
    Ok(())
}

fn tile_mask(body: &str) -> text::Result<TileMask> {
    if body.is_empty() {
        return Ok(TileMask::from_bits(0));
    }
    if body.eq_ignore_ascii_case("za") {
        return Ok(TileMask::from_bits(255));
    }
    let tiles = body
        .split(',')
        .map(|s| tile(s.trim()).ok_or("invalid tile"))
        .collect::<text::Result<Vec<_>>>()?;
    TileMask::from_tiles(tiles).map_err(|_| "invalid tile mask")
}

fn tile(name: &str) -> Option<Tile> {
    let (base, kind) = name.split_once('.')?;
    let (prefix, n) = base.split_at_checked(2)?;
    if !prefix.eq_ignore_ascii_case("za") {
        return None;
    }
    Tile::new(n.parse().ok()?, Arrangement::from_name(kind)?)
}

fn slice(s: &str) -> text::Result<Operand> {
    if s.eq_ignore_ascii_case("zt0") {
        return Ok(Zt0::Whole.into());
    }
    let (name, body) = s
        .strip_suffix(']')
        .and_then(|v| v.split_once('['))
        .ok_or("invalid slice")?;
    let mut fields = body.split(',').map(str::trim);
    let first = fields.next().unwrap();
    let second = fields.next();
    let third = fields.next();
    if fields.next().is_some() {
        return Err("too many slice fields");
    }
    if name.eq_ignore_ascii_case("zt0") {
        return Ok(match (second, third) {
            (None, None) => Zt0::ByteOffset(small(first)?),
            (Some(v), None) if v.eq_ignore_ascii_case("mul vl") => Zt0::VectorLength(small(first)?),
            _ => return Err("invalid table offset"),
        }
        .into());
    }
    let index = Register::from_name(first).ok_or("invalid index register")?;
    let range = second.ok_or("missing slice offset")?;
    let (offset, count) = if let Some((a, b)) = range.split_once(':') {
        let a = small(a.trim_end())?;
        (
            a,
            small(b.trim_start())?
                .checked_sub(a)
                .and_then(|v| v.checked_add(1))
                .ok_or("invalid slice range")?,
        )
    } else {
        (small(range)?, 1)
    };
    let (id, element) = if let Some((base, kind)) = name.split_once('.') {
        (
            base,
            Some(Arrangement::from_name(kind).ok_or("invalid element type")?),
        )
    } else {
        (name, None)
    };
    if id.eq_ignore_ascii_case("za") {
        let groups = match third {
            None => 1,
            Some(s) if s.eq_ignore_ascii_case("vgx2") => 2,
            Some(s) if s.eq_ignore_ascii_case("vgx4") => 4,
            _ => return Err("invalid vector group"),
        };
        return Ok(Operand::ArraySlice(ArraySlice {
            element,
            index,
            offset,
            count,
            groups,
        }));
    }
    if third.is_some() {
        return Err("unexpected group");
    }
    let element = element.ok_or("missing element type")?;
    if let Some(register) = Register::from_name(id)
        && count == 1
    {
        return Ok(PredicateSlice {
            register,
            element,
            index,
            offset,
        }
        .into());
    }
    let (n, direction) = if let Some(n) = id.strip_suffix(['h', 'H']) {
        (n, SliceDirection::Horizontal)
    } else if let Some(n) = id.strip_suffix(['v', 'V']) {
        (n, SliceDirection::Vertical)
    } else {
        return Err("invalid slice direction");
    };
    let n = n
        .get(2..)
        .filter(|_| id[..2].eq_ignore_ascii_case("za"))
        .and_then(|v| v.parse().ok())
        .ok_or("invalid tile number")?;
    let mut slice = Tile::new(n, element)
        .ok_or("invalid tile")?
        .slice(direction, index, offset);
    slice.count = count;
    Ok(slice.into())
}

fn lo12(s: &str) -> Option<&str> {
    let (prefix, rest) = s.split_at_checked(6)?;
    prefix
        .eq_ignore_ascii_case(":lo12:")
        .then_some(rest.trim_start())
}
fn unhash(s: &str) -> &str {
    s.strip_prefix('#').unwrap_or(s)
}
fn small(s: &str) -> text::Result<u8> {
    integer(unhash(s))
        .and_then(|v| v.try_into().ok())
        .ok_or("expected an unsigned byte")
}
fn address_offset(s: &str, modifier: Option<&str>) -> text::Result<Offset> {
    if let Some(value) = integer(unhash(s)) {
        let n = i64::try_from(value).map_err(|_| "offset out of range")?;
        return match modifier {
            None => Ok(Offset::from(n)),
            Some(m) if m.eq_ignore_ascii_case("mul vl") => Ok(Offset::VectorLength(n.into())),
            _ => Err("invalid address modifier"),
        };
    }
    let mut r = register(s).ok_or("invalid index register")?;
    if let Some(m) = modifier {
        let (name, amount) = word(m);
        let n = if amount.is_empty() { 0 } else { small(amount)? };
        let Some(Operand::Register(v)) = Operand::from(r).modified(name, n) else {
            return Err("invalid address modifier");
        };
        r = v;
    }
    Ok(Offset::Register(r))
}
fn register(s: &str) -> Option<RegOperand> {
    if let Some((r, kind)) = s.split_once('/') {
        let p = if kind.eq_ignore_ascii_case("m") {
            Predication::Merge
        } else if kind.eq_ignore_ascii_case("z") {
            Predication::Zero
        } else {
            return None;
        };
        return Some(RegOperand::predicate(Register::from_name(r)?, p));
    }
    let (name, index) = match s.split_once('[') {
        Some((r, i)) => (r, Some(small(i.strip_suffix(']')?).ok()?)),
        None => (s, None),
    };
    let (name, arrangement) = match name.split_once('.') {
        Some((r, a)) => (r, Some(Arrangement::from_name(a)?)),
        None => (name, None),
    };
    Some(RegOperand::vector(
        Register::from_name(name)?,
        arrangement,
        index,
    ))
}

fn list(body: &str, tail: &str) -> text::Result<Operand> {
    let index = if tail.is_empty() {
        None
    } else {
        Some(small(
            tail.strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or("invalid lane")?,
        )?)
    };
    let mut regs = body
        .split(',')
        .map(|v| register(v.trim()).ok_or("invalid list member"));
    let first = regs.next().unwrap()?;
    if first.index().is_some() || first.predication().is_some() {
        return Err("invalid register group");
    }
    let mut group = RegList::new(first, 1);
    for reg in regs {
        let reg = reg?;
        if group.count == 1 {
            group.stride = reg.register.number().wrapping_sub(first.register.number())
                & (first.register.class().count() - 1);
        }
        group.count = group.count.checked_add(1).ok_or("register list too long")?;
        if group.stride == 0 || group.registers().last() != Some(reg) {
            return Err("inconsistent register list");
        }
    }
    group.first = RegOperand::vector(first.register, first.arrangement(), index);
    Ok(group.into())
}

fn named(op: Mnemonic, s: &str) -> Option<Operand> {
    if matches!(op, Mnemonic::DMB | Mnemonic::DSB | Mnemonic::ISB) {
        for nxs in [false, true] {
            for bits in 0..16 {
                if generated::barrier_name(bits, nxs).is_some_and(|n| s.eq_ignore_ascii_case(n)) {
                    return Some(Barrier { bits, nxs }.into());
                }
            }
        }
    }
    if matches!(
        op,
        Mnemonic::MRS | Mnemonic::MSR | Mnemonic::MRRS | Mnemonic::MSRR
    ) {
        if let Some(fields) = s.strip_prefix(['s', 'S']) {
            let mut f = fields.split('_');
            if let (Some(a), Some(b), Some(c), Some(d), Some(e), None) =
                (f.next(), f.next(), f.next(), f.next(), f.next(), f.next())
                && let (Ok(a), Ok(b), Some(c), Some(d), Ok(e)) = (
                    a.parse(),
                    b.parse(),
                    c.strip_prefix(['c', 'C']),
                    d.strip_prefix(['c', 'C']),
                    e.parse(),
                )
            {
                return SysReg::new(a, b, c.parse().ok()?, d.parse().ok()?, e).map(Into::into);
            }
        }
        for i in 0..generated::system::REGISTERS.len() as u16 {
            if generated::system::name(i).eq_ignore_ascii_case(s) {
                return Some(SysReg(i).into());
            }
        }
    }
    for range in [false, true] {
        for n in 0..32 {
            if generated::prefetch_name(n, range).is_some_and(|name| s.eq_ignore_ascii_case(name)) {
                return Some(
                    if range {
                        Prefetch::Range(n)
                    } else {
                        Prefetch::Memory(n)
                    }
                    .into(),
                );
            }
        }
    }
    for n in 0..32 {
        if generated::pattern_name(n).is_some_and(|name| s.eq_ignore_ascii_case(name)) {
            return Some(PredicatePattern(n).into());
        }
    }
    match s.to_ascii_lowercase().as_str() {
        "nb" => Some(Hint::NotBalanced.into()),
        "r" => Some(Hint::Return.into()),
        "c" => Some(Hint::Call.into()),
        "j" => Some(Hint::Jump.into()),
        "jc" => Some(Hint::JumpCall.into()),
        "keep" => Some(Hint::Keep.into()),
        "strm" => Some(Hint::Stream.into()),
        "ph" => Some(Hint::Priority.into()),
        "stshstrm" => Some(Hint::StoreSharedStream.into()),
        "csync" => Some(Hint::Csync.into()),
        "dsync" => Some(Hint::Dsync.into()),
        "vlx2" => Some(VectorCount(0).into()),
        "vlx4" => Some(VectorCount(1).into()),
        _ => (0..generated::system::OPERATIONS.len() as u16)
            .map(SysOp)
            .find(|o| {
                o.mnemonic() == Some(op) && o.name().is_some_and(|n| s.eq_ignore_ascii_case(n))
            })
            .map(Into::into),
    }
}
