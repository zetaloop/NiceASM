use core::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Symbol<'a> {
    name: &'a str,
    pub offset: i64,
}

impl<'a> Symbol<'a> {
    #[inline]
    pub const fn new(name: &'a str) -> Option<Self> {
        Self::with_offset(name, 0)
    }

    #[inline]
    pub const fn with_offset(name: &'a str, offset: i64) -> Option<Self> {
        if name.is_empty() {
            return None;
        }
        let mut bytes = name.as_bytes();
        while let Some((&byte, rest)) = bytes.split_first() {
            if matches!(byte, 0 | b'\r' | b'\n') {
                return None;
            }
            bytes = rest;
        }
        Some(Self { name, offset })
    }

    pub const fn name(&self) -> &'a str {
        self.name
    }

    pub(crate) fn write_name(
        &self,
        out: &mut impl fmt::Write,
        reserved: impl FnOnce(&str) -> bool,
    ) -> fmt::Result {
        if identifier(self.name) && !reserved(self.name) {
            return out.write_str(self.name);
        }
        out.write_char('"')?;
        let mut tail = self.name;
        while let Some(i) = tail.find(['"', '\\']) {
            out.write_str(&tail[..i])?;
            out.write_char('\\')?;
            out.write_str(&tail[i..i + 1])?;
            tail = &tail[i + 1..];
        }
        out.write_str(tail)?;
        out.write_char('"')
    }
}

#[cfg(any(feature = "aarch32", feature = "aarch64"))]
pub(crate) fn addend(out: &mut impl fmt::Write, offset: i64) -> fmt::Result {
    if offset != 0 {
        out.write_char(if offset < 0 { '-' } else { '+' })?;
        write_hex(out, offset.unsigned_abs())?;
    }
    Ok(())
}

#[inline(never)]
pub(crate) fn write_hex(out: &mut impl fmt::Write, val: u64) -> fmt::Result {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.write_str("0x")?;
    let mut shift = (val | 1).ilog2() & !3;
    while shift != 0 {
        out.write_char(HEX[((val >> shift) & 15) as usize] as char)?;
        shift -= 4;
    }
    out.write_char(HEX[(val & 15) as usize] as char)
}

#[cfg(any(feature = "x86", feature = "aarch64"))]
#[inline]
pub(crate) fn write_decimal(out: &mut impl fmt::Write, n: u8) -> fmt::Result {
    if n >= 100 {
        out.write_char((b'0' + n / 100).into())?;
    }
    if n >= 10 {
        out.write_char((b'0' + n / 10 % 10).into())?;
    }
    out.write_char((b'0' + n % 10).into())
}

macro_rules! mnemonic_display {
    () => {
        impl core::fmt::Display for Mnemonic {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str(self.name())
            }
        }
    };
}
pub(crate) use mnemonic_display;

pub(crate) fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && !s.as_bytes()[0].is_ascii_digit()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'))
}
