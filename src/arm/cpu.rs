use super::generated::{COMBINED, Feature, IMPLIED, OFFSETS, WORDS};

/// A set of hardware capabilities shared by the Arm backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Profile {
    present: [u64; WORDS],
    other: Option<bool>,
}

impl Profile {
    const fn contains(&self, feature: Feature) -> bool {
        let i = feature.0 as usize;
        self.present[i / 64] & (1 << (i % 64)) != 0
    }

    const fn insert(&mut self, feature: Feature) {
        let i = feature.0 as usize;
        let mut j = OFFSETS[i] as usize;
        while j < OFFSETS[i + 1] as usize {
            let k = IMPLIED[j].0 as usize;
            self.present[k / 64] |= 1 << (k % 64);
            j += 1;
        }
    }

    const fn declared(mut features: &[Feature], other: Option<bool>) -> Self {
        let mut profile = Self {
            present: [0; WORDS],
            other,
        };
        while let Some((&f, rest)) = features.split_first() {
            profile.insert(f);
            features = rest;
        }
        loop {
            let mut changed = false;
            let mut rules = COMBINED;
            while let Some((&(mut required, implied), rest)) = rules.split_first() {
                rules = rest;
                if profile.contains(implied) {
                    continue;
                }
                while let Some((&f, tail)) = required.split_first()
                    && profile.contains(f)
                {
                    required = tail;
                }
                if required.is_empty() {
                    profile.insert(implied);
                    changed = true;
                }
            }
            if !changed {
                return profile;
            }
        }
    }

    pub fn feature(&self, f: Feature) -> Option<bool> {
        if self.contains(f) {
            Some(true)
        } else {
            self.other.or_else(|| {
                f.excludes()
                    .iter()
                    .any(|&other| self.contains(other))
                    .then_some(false)
            })
        }
    }
}

/// A minimum feature set, including implied capabilities and exclusions.
pub const fn baseline(features: &[Feature]) -> Profile {
    Profile::declared(features, None)
}

/// A closed feature set. Only the supplied capabilities and their dependencies are present.
pub const fn exact(features: &[Feature]) -> Profile {
    Profile::declared(features, Some(false))
}

/// Target facts shared between alternative encodings and execution checks.
pub(crate) struct Inputs<const N: usize, K = Feature, V = bool>([Option<(K, Option<V>)>; N]);

impl<const N: usize, K: Copy, V: Copy> Default for Inputs<N, K, V> {
    fn default() -> Self {
        Self([None; N])
    }
}

impl<const N: usize, K: Copy + Eq, V: Copy> Inputs<N, K, V> {
    pub fn get(&self, key: K) -> Option<Option<V>> {
        self.0
            .iter()
            .flatten()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
    }

    pub(crate) fn read(&mut self, key: K, read: impl FnOnce() -> Option<V>) -> Option<V> {
        for slot in &mut self.0 {
            match *slot {
                Some((k, v)) if k == key => return v,
                Some(_) => continue,
                None => return slot.insert((key, read())).1,
            }
        }
        unreachable!()
    }
}
