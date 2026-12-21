use super::generated::{COMBINED, Feature, IMPLIED, OFFSETS, WORDS};

#[derive(Clone, Copy, Default)]
struct Features([u64; WORDS]);

impl Features {
    fn contains(&self, feature: Feature) -> bool {
        let index = usize::from(feature.0);
        self.0[index / 64] & (1 << (index % 64)) != 0
    }

    fn insert(&mut self, feature: Feature) {
        let i = usize::from(feature.0);
        for f in &IMPLIED[usize::from(OFFSETS[i])..usize::from(OFFSETS[i + 1])] {
            let index = usize::from(f.0);
            self.0[index / 64] |= 1 << (index % 64);
        }
    }
}

fn declared(
    features: &[Feature],
    other: Option<bool>,
) -> impl Fn(Feature) -> Option<bool> + Copy + use<> {
    let mut set = Features::default();
    for &feature in features {
        set.insert(feature);
    }
    loop {
        let mut changed = false;
        for &(required, implied) in COMBINED {
            if !set.contains(implied) && required.iter().all(|&f| set.contains(f)) {
                set.insert(implied);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    move |f| {
        if set.contains(f) {
            Some(true)
        } else {
            other.or_else(|| {
                f.excludes()
                    .iter()
                    .any(|&other| set.contains(other))
                    .then_some(false)
            })
        }
    }
}

/// A minimum feature set, including implied capabilities and exclusions.
pub fn baseline(features: &[Feature]) -> impl Fn(Feature) -> Option<bool> + Copy + use<> {
    declared(features, None)
}

/// A closed feature set. Only the supplied capabilities and their dependencies are present.
pub fn exact(features: &[Feature]) -> impl Fn(Feature) -> Option<bool> + Copy + use<> {
    declared(features, Some(false))
}

/// Feature operands shared between alternative encodings and execution checks.
pub(crate) struct Inputs<const N: usize>([Option<(Feature, Option<bool>)>; N]);

impl<const N: usize> Default for Inputs<N> {
    fn default() -> Self {
        Self([None; N])
    }
}

impl<const N: usize> Inputs<N> {
    #[cfg(feature = "aarch64")]
    pub fn get(&self, feature: Feature) -> Option<Option<bool>> {
        self.0
            .iter()
            .flatten()
            .find(|(f, _)| *f == feature)
            .map(|(_, v)| *v)
    }

    pub(crate) fn read(
        &mut self,
        feature: Feature,
        read: impl FnOnce() -> Option<bool>,
    ) -> Option<bool> {
        for slot in &mut self.0 {
            match *slot {
                Some((f, v)) if f == feature => return v,
                Some(_) => continue,
                None => return slot.insert((feature, read())).1,
            }
        }
        unreachable!()
    }
}
