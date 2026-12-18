pub(crate) struct Names {
    pub text: &'static str,
    pub offsets: &'static [u16],
}

impl Names {
    #[inline]
    pub fn get(&self, index: usize) -> &'static str {
        &self.text[self.offsets[index] as usize..self.offsets[index + 1] as usize]
    }

    pub const fn find(&self, name: &str, order: &[u16]) -> Option<u16> {
        let key = name.as_bytes();
        let text = self.text.as_bytes();
        let (mut lo, mut hi) = (0, order.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            let index = order[mid] as usize;
            let start = self.offsets[index] as usize;
            let len = self.offsets[index + 1] as usize - start;
            let mut i = 0;
            while i < key.len() && i < len && key[i].to_ascii_lowercase() == text[start + i] {
                i += 1;
            }
            if i == len && i == key.len() {
                return Some(order[mid]);
            }
            if i == len || (i < key.len() && key[i].to_ascii_lowercase() > text[start + i]) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        None
    }
}
