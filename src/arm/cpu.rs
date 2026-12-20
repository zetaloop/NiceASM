use super::features::{COMBINED, Feature, IMPLIED, OFFSETS, WORDS};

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
