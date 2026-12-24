pub(crate) const fn candidate(
    name: &str,
    slots: &[u16],
    factors: &[u16],
    base: u32,
    longest: usize,
) -> Option<u16> {
    const fn index(h: u32, n: usize) -> usize {
        ((h as u64 * n as u64) >> 32) as usize
    }
    if name.len() > longest {
        return None;
    }
    let mut h = 0u32;
    let mut bytes = name.as_bytes();
    while let Some((&b, rest)) = bytes.split_first() {
        h = h
            .wrapping_mul(base)
            .wrapping_add(b.to_ascii_lowercase() as u32);
        bytes = rest;
    }
    h = h.wrapping_mul(0x9e3779b9);
    let d = factors[index(h, factors.len())];
    Some(slots[index(h.rotate_left(16).wrapping_mul(d as u32), slots.len())])
}
