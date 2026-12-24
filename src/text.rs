use crate::label::{Label, Target};
use alloc::{borrow::Cow, collections::BTreeMap, string::String, vec::Vec};
use core::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError<E> {
    pub line: usize,
    /// One-based byte column of the statement, operand or label.
    pub column: usize,
    pub kind: ParseErrorKind<E>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseErrorKind<E> {
    Syntax(&'static str),
    Assembly(E),
}

impl<E> From<&'static str> for ParseErrorKind<E> {
    fn from(message: &'static str) -> Self {
        Self::Syntax(message)
    }
}

/// One-based location of an assembly statement supplied to a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SourceLocation {
    /// Ordinal of the `append_text` call since creation or `clear`, including failed attempts.
    pub fragment: u32,
    pub line: u32,
    /// Byte column of the statement following any labels.
    pub column: u32,
}

impl fmt::Display for SourceLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "source {}, line {}:{}",
            self.fragment, self.line, self.column
        )
    }
}

#[derive(Clone, Default)]
pub(crate) struct SourceMap {
    fragment: u32,
    entries: Vec<(usize, SourceLocation)>,
}

impl SourceMap {
    pub(crate) fn get(&self, index: usize) -> Option<SourceLocation> {
        let i = self.entries.binary_search_by_key(&index, |e| e.0).ok()?;
        Some(self.entries[i].1)
    }

    pub(crate) fn clear(&mut self) {
        self.fragment = 0;
        self.entries.clear();
    }
}

impl<E: fmt::Display> fmt::Display for ParseError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}:{}: ", self.line, self.column)?;
        match &self.kind {
            ParseErrorKind::Syntax(msg) => f.write_str(msg),
            ParseErrorKind::Assembly(e) => fmt::Display::fmt(e, f),
        }
    }
}

impl<E: core::error::Error + 'static> core::error::Error for ParseError<E> {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match &self.kind {
            ParseErrorKind::Assembly(e) => Some(e),
            _ => None,
        }
    }
}

pub(crate) type Result<T> = core::result::Result<T, &'static str>;

pub(crate) fn integer(s: &str) -> Option<i128> {
    let (sign, s) = match s.as_bytes().first() {
        Some(b'-') => (-1, &s[1..]),
        Some(b'+') => (1, &s[1..]),
        _ => (1, s),
    };
    let (radix, digits) = match s.as_bytes() {
        [b'0', b'x' | b'X', ..] => (16, &s[2..]),
        [b'0', b'b' | b'B', ..] => (2, &s[2..]),
        _ => (10, s),
    };
    if digits.starts_with(['+', '-']) {
        return None;
    }
    Some(sign * i128::from_str_radix(digits, radix).ok()?)
}

pub(crate) fn number(s: &str) -> Option<u64> {
    integer(s)
        .filter(|&n| (i128::from(i64::MIN)..=i128::from(u64::MAX)).contains(&n))
        .map(|n| n as u64)
}

pub(crate) fn word(text: &str) -> (&str, &str) {
    let (first, rest) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    (first, rest.trim_start())
}

// Only punctuation outside a quoted name belongs to the surrounding instruction.
fn outside(s: &str) -> impl Iterator<Item = (usize, u8)> + '_ {
    let mut quoted = false;
    let mut escaped = false;
    s.bytes().enumerate().filter(move |&(_, b)| {
        if escaped {
            escaped = false;
            return false;
        }
        if quoted && b == b'\\' {
            escaped = true;
            return false;
        }
        if b == b'"' {
            quoted = !quoted;
            return false;
        }
        !quoted
    })
}

pub(crate) fn delimiter(s: &str, byte: u8) -> Option<usize> {
    let first = s.find(char::from(byte))?;
    if s[..first].contains('"') {
        outside(s).find(|&(_, b)| b == byte).map(|(i, _)| i)
    } else {
        Some(first)
    }
}

fn symbol(s: &str) -> Result<Cow<'_, str>> {
    if !s.starts_with('"') {
        return Ok(Cow::Borrowed(s));
    }
    let body = s[1..].strip_suffix('"').ok_or("unclosed symbol")?;
    crate::Symbol::new(body).ok_or("invalid symbol")?;
    if !body.contains(['"', '\\']) {
        return Ok(Cow::Borrowed(body));
    }
    let mut name = String::new();
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        name.push(match c {
            '"' => return Err("unexpected quote"),
            '\\' => chars
                .next()
                .filter(|c| matches!(c, '"' | '\\'))
                .ok_or("invalid escape")?,
            _ => c,
        });
    }
    Ok(Cow::Owned(name))
}

fn definition(s: &str) -> Option<(&str, &str)> {
    let pos = delimiter(s, b':')?;
    let name = &s[..pos];
    (name.starts_with('"') || crate::format::identifier(name))
        .then(|| (name, s[pos + 1..].trim_start()))
}

fn term_end(s: &str) -> usize {
    if s.starts_with('"') {
        outside(s)
            .find(|&(_, b)| matches!(b, b'+' | b'-'))
            .map_or(s.len(), |(i, _)| i)
    } else {
        s.find(['+', '-']).unwrap_or(s.len())
    }
}

#[derive(Default)]
pub(crate) struct Symbols<'a, A = u64>(BTreeMap<Cow<'a, str>, Label<A>>);

impl<A: Copy> Symbols<'_, A> {
    pub(crate) fn named(&self, name: &str) -> Result<Option<Label<A>>> {
        Ok(self.0.get(symbol(name)?.as_ref()).copied())
    }

    pub(crate) fn target(&self, expr: &str, here: impl FnOnce() -> Label<A>) -> Result<Target<A>> {
        self.resolve(expr, here)?.ok_or("unknown label")
    }

    pub(crate) fn resolve(
        &self,
        expr: &str,
        here: impl FnOnce() -> Label<A>,
    ) -> Result<Option<Target<A>>> {
        let expr = expr.strip_prefix('@').unwrap_or(expr);
        let (name, offset) = expr.split_at(term_end(expr));
        let name = name.trim_end();
        let label = if name == "." {
            here()
        } else if let Some(label) = self.named(name)? {
            label
        } else if name.starts_with('"') {
            return Err("unknown label");
        } else {
            return Ok(None);
        };
        let mut delta = 0i128;
        for (negative, term) in terms(offset) {
            let n = integer(term).ok_or("invalid label offset")?;
            delta = delta
                .checked_add(if negative { -n } else { n })
                .ok_or("label offset overflow")?;
        }
        Ok(Some(
            label + i64::try_from(delta).map_err(|_| "label offset overflow")?,
        ))
    }
}

pub(crate) fn terms(mut text: &str) -> impl Iterator<Item = (bool, &str)> {
    core::iter::from_fn(move || {
        let sign = *text.as_bytes().first()?;
        if matches!(sign, b'+' | b'-') {
            text = text[1..].trim_start();
        }
        let (term, rest) = text.split_at(term_end(text));
        text = rest;
        Some((sign == b'-', term.trim_end()))
    })
}

fn arguments<'a>(s: &'a str, args: &mut Vec<&'a str>, stack: &mut Vec<u8>) -> Result<()> {
    args.clear();
    if s.is_empty() {
        return Ok(());
    }
    if s.contains('"') {
        split_arguments(s, args, stack, outside(s))
    } else {
        split_arguments(s, args, stack, s.bytes().enumerate())
    }
}

fn split_arguments<'a>(
    s: &'a str,
    args: &mut Vec<&'a str>,
    stack: &mut Vec<u8>,
    bytes: impl Iterator<Item = (usize, u8)>,
) -> Result<()> {
    let mut start = 0;
    for (at, byte) in bytes {
        match byte {
            b'[' => stack.push(b']'),
            b'{' => stack.push(b'}'),
            b'(' => stack.push(b')'),
            b']' | b'}' | b')' if stack.pop() != Some(byte) => {
                return Err("unexpected closing delimiter");
            }
            b',' if stack.is_empty() => {
                args.push(s[start..at].trim());
                start = at + 1;
            }
            _ => (),
        }
    }
    if !stack.is_empty() {
        return Err("unclosed delimiter");
    }
    args.push(s[start..].trim());
    if args.contains(&"") {
        return Err("missing operand");
    }
    Ok(())
}

pub(crate) trait Output {
    type Ip: Copy + Default;
    const COMMENT: &'static str;
    const POWER_ALIGN: bool;
    fn label(&mut self) -> Label<Self::Ip>;
    fn place(&mut self, label: Label<Self::Ip>);
    fn here(&mut self) -> Label<Self::Ip> {
        let label = self.label();
        self.place(label);
        label
    }
    fn bytes(&mut self, bytes: &[u8]);
    fn align(&mut self, bytes: u32);
    fn locations(&mut self) -> (usize, &mut SourceMap);
}

macro_rules! output {
    ($block:ty, $ip:ty, $comment:literal, $power:literal) => {
        impl Output for $block {
            type Ip = $ip;
            const COMMENT: &'static str = $comment;
            const POWER_ALIGN: bool = $power;
            fn label(&mut self) -> Label<Self::Ip> {
                self.label()
            }
            fn place(&mut self, l: Label<Self::Ip>) {
                self.place(l);
            }
            fn bytes(&mut self, bytes: &[u8]) {
                self.bytes(bytes);
            }
            fn align(&mut self, bytes: u32) {
                self.align(bytes);
            }
            fn locations(&mut self) -> (usize, &mut SourceMap) {
                self.text_locations()
            }
        }
    };
}

#[cfg(feature = "x86")]
output!(crate::x86::Block, u64, ";", false);
#[cfg(feature = "aarch64")]
output!(crate::aarch64::Block<'_>, u64, "//", true);
#[cfg(feature = "aarch32")]
output!(crate::aarch32::Block<'_>, u32, "@", true);

pub(crate) fn append<'a, B: Output, E>(
    block: &mut B,
    source_text: &'a str,
    mut instruction: impl FnMut(
        &mut B,
        &Symbols<'_, B::Ip>,
        &'a str,
        &[&'a str],
        &mut &'a str,
    ) -> core::result::Result<(), ParseErrorKind<E>>,
) -> core::result::Result<(), ParseError<E>> {
    let (_, locations) = block.locations();
    locations.fragment = locations.fragment.checked_add(1).ok_or(ParseError {
        line: 1,
        column: 1,
        kind: ParseErrorKind::Syntax("too many sources"),
    })?;
    let checkpoint = locations.entries.len();
    let result = parse(block, source_text, &mut instruction);
    if result.is_err() {
        block.locations().1.entries.truncate(checkpoint);
    }
    result
}

fn parse<'a, B: Output, E>(
    block: &mut B,
    source_text: &'a str,
    instruction: &mut impl FnMut(
        &mut B,
        &Symbols<'_, B::Ip>,
        &'a str,
        &[&'a str],
        &mut &'a str,
    ) -> core::result::Result<(), ParseErrorKind<E>>,
) -> core::result::Result<(), ParseError<E>> {
    let mut symbols = Symbols::default();
    let lines = source_text.lines().enumerate().map(|(i, raw)| {
        let line = if raw.contains('"') {
            outside(raw)
                .find(|&(i, b)| b == B::COMMENT.as_bytes()[0] && raw[i..].starts_with(B::COMMENT))
                .map_or(raw, |(i, _)| &raw[..i])
        } else {
            raw.split_once(B::COMMENT).map_or(raw, |(before, _)| before)
        };
        (i + 1, line.trim_end())
    });
    let mut args = Vec::new();
    let mut bytes = Vec::new();
    let mut stack = Vec::new();
    let may_define_labels = source_text.contains(':');
    for scan in [true, false] {
        if scan && !may_define_labels {
            continue;
        }
        for (line, raw) in lines.clone() {
            let mut text = raw.trim_start();
            let error = |text: &str, message| ParseError {
                line,
                column: text.as_ptr() as usize - raw.as_ptr() as usize + 1,
                kind: ParseErrorKind::Syntax(message),
            };
            while may_define_labels && let Some((name, rest)) = definition(text) {
                let name = symbol(name).map_err(|e| error(text, e))?;
                if scan {
                    if symbols.0.insert(name, block.label()).is_some() {
                        return Err(error(text, "duplicate label"));
                    }
                } else {
                    block.place(symbols.0[name.as_ref()]);
                }
                text = rest;
            }
            if scan || text.is_empty() {
                continue;
            }
            let (start, _) = block.locations();
            let (name, tail) = word(text);
            let fail = |msg| error(text, msg);
            arguments(tail, &mut args, &mut stack).map_err(fail)?;
            if name.eq_ignore_ascii_case(".byte") {
                if args.is_empty() {
                    return Err(fail("missing byte"));
                }
                bytes.clear();
                for &arg in &args {
                    bytes.push(
                        integer(arg)
                            .and_then(|v| u8::try_from(v).ok())
                            .ok_or_else(|| error(arg, "invalid byte"))?,
                    );
                }
                block.bytes(&bytes);
            } else if name.eq_ignore_ascii_case(".align")
                || name.eq_ignore_ascii_case(".balign")
                || name.eq_ignore_ascii_case(".p2align")
            {
                let power = name.eq_ignore_ascii_case(".p2align")
                    || B::POWER_ALIGN && name.eq_ignore_ascii_case(".align");
                let value = integer(tail)
                    .and_then(|v| u32::try_from(v).ok())
                    .and_then(|n| if power { 1u32.checked_shl(n) } else { Some(n) })
                    .filter(|n| n.is_power_of_two())
                    .ok_or_else(|| fail("invalid alignment"))?;
                block.align(value);
            } else {
                let mut at = name;
                instruction(block, &symbols, name, &args, &mut at).map_err(|kind| ParseError {
                    line,
                    column: at.as_ptr() as usize - raw.as_ptr() as usize + 1,
                    kind,
                })?;
            }
            let (end, locations) = block.locations();
            let location = SourceLocation {
                fragment: locations.fragment,
                line: line.try_into().map_err(|_| fail("line number overflow"))?,
                column: (raw.len() - text.len() + 1)
                    .try_into()
                    .map_err(|_| fail("column overflow"))?,
            };
            locations
                .entries
                .extend((start..end).map(|i| (i, location)));
        }
    }
    Ok(())
}
