pub(crate) struct Names {
    pub text: &'static str,
    pub offsets: &'static [u16],
}

impl Names {
    #[inline]
    pub fn get(&self, index: usize) -> &'static str {
        &self.text[self.offsets[index] as usize..self.offsets[index + 1] as usize]
    }

    pub const fn find(
        &self,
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
        let i = slots[index(h.rotate_left(16).wrapping_mul(d as u32), slots.len())];
        let start = self.offsets[i as usize] as usize;
        let len = self.offsets[i as usize + 1] as usize - start;
        if name.len() != len {
            return None;
        }
        let candidate = self.text.split_at(start).1.split_at(len).0;
        if name.eq_ignore_ascii_case(candidate) {
            Some(i)
        } else {
            None
        }
    }
}
