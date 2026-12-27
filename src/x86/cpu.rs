//! CPU capabilities supplied by the caller.
use core::ops::RangeInclusive;

use super::{
    Bitness, Code, Feature, IsaSet, Register,
    generated::{
        cpu::{ALTERNATIVES, CPUID, GROUPS, SETS, TERMS, WORDS, basis, implied},
        legacy::AXES,
    },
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

/// A CPU capability query, which may read CPUID lazily.
pub trait Target {
    fn feature(&self, feature: Feature) -> Option<bool>;
}
#[derive(Clone, Copy, Debug)]
pub struct Features<F>(F);

/// Uses the supplied answers directly, including unknown features.
pub const fn features<F: Fn(Feature) -> Option<bool>>(read: F) -> Features<F> {
    Features(read)
}

impl<T: Target + ?Sized> Target for &T {
    fn feature(&self, f: Feature) -> Option<bool> {
        T::feature(*self, f)
    }
}

impl<F: Fn(Feature) -> Option<bool>> Target for Features<F> {
    fn feature(&self, f: Feature) -> Option<bool> {
        (self.0)(f)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Profile {
    present: [u64; WORDS],
    other: Option<bool>,
}
impl Profile {
    const fn insert(&mut self, f: Feature) {
        let i = f.0 as usize;
        self.present[i / 64] |= 1 << (i % 64);
    }
    const fn declared(mut features: &[Feature], other: Option<bool>) -> Self {
        let mut profile = Self {
            present: [0; WORDS],
            other,
        };
        while let Some((&f, rest)) = features.split_first() {
            profile.insert(f);
            let mut deps = implied(f);
            while let Some((&d, tail)) = deps.split_first() {
                profile.insert(d);
                deps = tail;
            }
            features = rest;
        }
        profile
    }
    pub const fn feature(&self, f: Feature) -> Option<bool> {
        let i = f.0 as usize;
        if self.present[i / 64] & (1 << (i % 64)) != 0 {
            Some(true)
        } else {
            self.other
        }
    }
}
impl Target for Profile {
    fn feature(&self, f: Feature) -> Option<bool> {
        Profile::feature(self, f)
    }
}
/// A minimum CPU profile. Unlisted capabilities are unknown.
pub const fn baseline(features: &[Feature]) -> Profile {
    Profile::declared(features, None)
}

/// A complete CPU profile. Unlisted capabilities are absent.
pub const fn exact(features: &[Feature]) -> Profile {
    Profile::declared(features, Some(false))
}

fn amd(read: &impl Fn(u32, u32, Register) -> Option<u32>) -> Option<bool> {
    let vendor = [
        read(0, 0, Register::EBX)?.to_le_bytes(),
        read(0, 0, Register::EDX)?.to_le_bytes(),
        read(0, 0, Register::ECX)?.to_le_bytes(),
    ];
    match vendor.as_flattened() {
        b"AuthenticAMD" => Some(true),
        b"GenuineIntel" => Some(false),
        _ => None,
    }
}

/// Resolves hardware features using the supplied CPUID register values.
pub fn cpuid(read: impl Fn(u32, u32, Register) -> Option<u32>) -> impl Target {
    // Out-of-range CPUID requests can return the highest basic leaf's data.
    let query = move |leaf: u32, subleaf, register| {
        if leaf != 0 {
            let base = leaf & 0xffff_0000;
            if read(base, 0, Register::EAX).is_some_and(|max| leaf > max)
                || subleaf != 0
                    && matches!(leaf, 7 | 0x1d | 0x24)
                    && read(leaf, 0, Register::EAX).is_some_and(|max| subleaf > max)
            {
                return Some(0);
            }
        }
        read(leaf, subleaf, register)
    };
    features(move |f| {
        let test = |f: Feature| {
            let c = f.cpuid()?;
            let word = query(c.leaf, c.subleaf, c.register)?;
            Some(c.values.contains(&(word & c.mask)))
        };
        match f {
            Feature::PREFETCH => {
                if !amd(&query)? {
                    return Some(false);
                }
                let w = test(Feature::PREFETCHW);
                if w == Some(true) {
                    return w;
                }
                match query(0x8000_0001, 0, Register::EDX) {
                    Some(bits) if bits & ((1 << 29) | (1 << 31)) != 0 => Some(true),
                    Some(_) => w,
                    None => None,
                }
            }
            Feature::PREFETCH_NOP if amd(&query)? => Some(false),
            Feature::SYSCALL_LEGACY => Some(amd(&query)? && test(Feature::SYSCALL)?),
            Feature::SEP_LONG if amd(&query)? => Some(false),
            Feature::SEP_LONG => {
                super::environment::and(test(Feature::SEP), test(Feature::INTEL64))
            }
            _ => test(f),
        }
    })
}

#[derive(Clone, Copy, Default)]
#[cfg(feature = "alloc")]
pub(crate) struct Captured {
    known: [u64; WORDS],
    present: [u64; WORDS],
    check: Option<EncodingCheck>,
}

#[cfg(feature = "alloc")]
type EncodingCheck = fn(&Captured, Bitness, Code, &[u8]) -> bool;

#[cfg(feature = "alloc")]
impl Captured {
    pub fn capture(target: &impl super::AssemblyTarget) -> Self {
        let mut result = Self::default();
        if let Some(read) = target.cpu() {
            // Taking the function address here keeps CPU tables out of unconstrained consumers.
            result.check = Some(|captured, bits, code, raw| {
                super::encoder::encoding_requirements(bits, code, raw)
                    .supported_by(&features(|f| captured.read(f)))
                    == Some(true)
            });
            for f in Feature::all() {
                if let Some(value) = read.feature(f) {
                    let i = usize::from(f.0);
                    result.known[i / 64] |= 1 << (i % 64);
                    result.present[i / 64] |= u64::from(value) << (i % 64);
                }
            }
        }
        result
    }

    pub fn active(&self) -> bool {
        self.check.is_some()
    }

    pub(super) fn read(&self, f: Feature) -> Option<bool> {
        let i = usize::from(f.0);
        let bit = 1 << (i % 64);
        (self.known[i / 64] & bit != 0).then(|| self.present[i / 64] & bit != 0)
    }

    pub fn supports(&self, bits: Bitness, code: Code, raw: &[u8]) -> bool {
        self.check.is_none_or(|check| check(self, bits, code, raw))
    }
}

fn groups(i: usize) -> impl ExactSizeIterator<Item = &'static [Feature]> {
    ALTERNATIVES[usize::from(SETS[i])..usize::from(SETS[i + 1])]
        .iter()
        .map(|&g| {
            let i = usize::from(g);
            &TERMS[usize::from(GROUPS[i])..usize::from(GROUPS[i + 1])]
        })
}

fn supported(i: usize, read: impl Fn(Feature) -> Option<bool>) -> Option<bool> {
    let mut answer = Some(false);
    for group in groups(i) {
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

impl IsaSet {
    /// Alternative groups of CPU capabilities. All members of one group are required.
    pub fn feature_groups(self) -> impl ExactSizeIterator<Item = &'static [Feature]> {
        groups(usize::from(self.0))
    }

    pub fn supported_by(self, cpu: &(impl Target + ?Sized)) -> Option<bool> {
        supported(usize::from(self.0), |f| cpu.feature(f))
    }
}

/// Hardware conditions for one encoding to identify the requested instruction.
#[derive(Debug, Clone, Copy)]
pub struct Requirements {
    basis: usize,
    selectors: [Feature; AXES],
    count: usize,
    accepted: [bool; 1 << AXES],
}

impl Requirements {
    pub(crate) fn new(code: Code, bits: Bitness, modrm: u8) -> Self {
        Self {
            basis: basis(code, bits, modrm),
            selectors: [Feature::INVALID; AXES],
            count: 0,
            accepted: [true; 1 << AXES],
        }
    }

    pub(crate) fn add(&mut self, f: Feature) {
        if !self.selectors[..self.count].contains(&f) {
            self.selectors[self.count] = f;
            self.count += 1;
        }
    }

    pub(crate) fn resolve(&mut self, mut test: impl FnMut(&[Feature], usize) -> bool) {
        if self.count == 0 {
            return;
        }
        for state in 0..1 << self.count {
            self.accepted[state] = test(&self.selectors[..self.count], state);
        }
        // Remove a selector if both values give the same instruction, or if the ISA already implies it.
        for i in (0..self.count).rev() {
            let bit = 1 << i;
            let implied = groups(self.basis).all(|g| g.contains(&self.selectors[i]));
            if !implied && (0..1 << self.count).any(|s| self.accepted[s] != self.accepted[s ^ bit])
            {
                continue;
            }
            self.selectors.copy_within(i + 1..self.count, i);
            self.count -= 1;
            for s in 0..1 << self.count {
                self.accepted[s] = self.accepted
                    [(s & (bit - 1)) | ((s & !(bit - 1)) << 1) | (usize::from(implied) << i)];
            }
        }
    }

    /// Returns `None` if support depends on a CPU feature whose value is unknown.
    pub fn supported_by(&self, cpu: &(impl Target + ?Sized)) -> Option<bool> {
        let read = |f| cpu.feature(f);
        if self.count == 0 {
            return if self.accepted[0] {
                supported(self.basis, read)
            } else {
                Some(false)
            };
        }
        let axes = &self.selectors[..self.count];
        let (mut known, mut value) = (0, 0);
        for (i, &f) in axes.iter().enumerate() {
            if let Some(v) = read(f) {
                known |= 1 << i;
                value |= usize::from(v) << i;
            }
        }
        let mut answer = None;
        for s in (0..1 << self.count).filter(|&s| s & known == value) {
            let v = self.accepted[s]
                && supported(self.basis, |f| {
                    axes.iter()
                        .position(|&axis| axis == f)
                        .map_or_else(|| read(f), |i| Some(s & (1 << i) != 0))
                })?;
            if answer.is_some_and(|a| a != v) {
                return None;
            }
            answer = Some(v);
        }
        answer
    }

    /// Alternative sufficient groups of `(feature, required_value)` conditions.
    pub fn alternatives(
        &self,
    ) -> impl Iterator<Item = impl Iterator<Item = (Feature, bool)> + '_> + '_ {
        let end = 1 << self.count;
        groups(self.basis).flat_map(move |g| {
            let axes = &self.selectors[..self.count];
            let fixed = axes
                .iter()
                .enumerate()
                .fold(0, |v, (i, f)| v | (usize::from(g.contains(f)) << i));
            let covers = move |mask: usize, value: usize| {
                (0..end)
                    .filter(|&s| s & fixed == fixed && s & mask == value)
                    .all(|s| self.accepted[s])
            };
            (0..end)
                .filter(move |mask| mask & fixed == 0)
                .flat_map(move |mask| {
                    (0..end)
                        .filter(move |&value| {
                            value & !mask == 0
                                && covers(mask, value)
                                && (0..axes.len()).all(|i| {
                                    let b = 1 << i;
                                    mask & b == 0 || !covers(mask ^ b, value & !b)
                                })
                        })
                        .map(move |v| {
                            g.iter()
                                .map(|&f| (f, true))
                                .chain(axes.iter().enumerate().filter_map(move |(i, &f)| {
                                    let bit = 1 << i;
                                    (mask & bit != 0).then_some((f, v & bit != 0))
                                }))
                        })
                })
        })
    }
}
