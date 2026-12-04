//! CPU capabilities supplied by the caller.
use core::ops::RangeInclusive;

use super::{
    Feature, IsaSet, Register,
    generated::cpu::{ALTERNATIVES, CPUID, GROUPS, SETS, TERMS, WORDS, implied},
};

/// A feature test on a CPUID register. The masked register word must lie in `values`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Cpuid {
    pub leaf: u32,
    pub subleaf: u32,
    pub register: Register,
    pub mask: u32,
    pub values: RangeInclusive<u32>,
}

impl Feature {
    /// The CPUID condition for this capability, when described by the instruction tables.
    pub fn cpuid(self) -> Option<&'static Cpuid> {
        CPUID.get(usize::from(self.0).checked_sub(1)?)
    }
}

fn declared(
    features: &[Feature],
    other: Option<bool>,
) -> impl Fn(Feature) -> Option<bool> + Copy + use<> {
    let mut present = [0u64; WORDS];
    for f in features
        .iter()
        .flat_map(|f| core::iter::once(f).chain(implied(*f)))
    {
        let i = usize::from(f.0);
        present[i / 64] |= 1 << (i % 64);
    }
    move |f| {
        let i = usize::from(f.0);
        if present[i / 64] & (1 << (i % 64)) != 0 {
            Some(true)
        } else {
            other
        }
    }
}

/// A minimum CPU profile. Unlisted capabilities are unknown.
pub fn baseline(features: &[Feature]) -> impl Fn(Feature) -> Option<bool> + Copy + use<> {
    declared(features, None)
}

/// A complete CPU profile. Unlisted capabilities are absent.
pub fn exact(features: &[Feature]) -> impl Fn(Feature) -> Option<bool> + Copy + use<> {
    declared(features, Some(false))
}

/// Resolves hardware features using the supplied CPUID register values.
pub fn cpuid(
    mut read: impl FnMut(u32, u32, Register) -> Option<u32>,
) -> impl FnMut(Feature) -> Option<bool> {
    move |f| {
        let c = f.cpuid()?;
        let word = read(c.leaf, c.subleaf, c.register)?;
        Some(c.values.contains(&(word & c.mask)))
    }
}

impl IsaSet {
    /// Alternative groups of CPU capabilities. All members of one group are required.
    pub fn feature_groups(self) -> impl ExactSizeIterator<Item = &'static [Feature]> {
        let i = usize::from(self.0);
        ALTERNATIVES[usize::from(SETS[i])..usize::from(SETS[i + 1])]
            .iter()
            .map(|&g| {
                let i = usize::from(g);
                &TERMS[usize::from(GROUPS[i])..usize::from(GROUPS[i + 1])]
            })
    }

    pub fn supported_by(self, mut read: impl FnMut(Feature) -> Option<bool>) -> Option<bool> {
        let mut answer = Some(false);
        for group in self.feature_groups() {
            let mut matched = Some(true);
            for &feature in group {
                match read(feature) {
                    Some(false) => {
                        matched = Some(false);
                        break;
                    }
                    None => matched = None,
                    Some(true) => {}
                }
            }
            match matched {
                Some(true) => return Some(true),
                None => answer = None,
                Some(false) => {}
            }
        }
        answer
    }
}
