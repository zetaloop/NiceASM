use core::fmt;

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
