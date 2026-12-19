use core::fmt;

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
