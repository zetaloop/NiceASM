//! Target feature sets for AArch64.

use super::{
    Code, Decoded, Feature, Instruction, SysReg,
    generated::features::{COMBINED, IMPLIED, OFFSETS, WORDS},
    generated::requirements,
};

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

/// Hardware capabilities, independent of the current execution context.
pub trait Target {
    fn feature(&self, feature: Feature) -> Option<bool>;

    /// Implementation of a particular system register transfer, including its width and direction.
    fn resource(&self, _code: Code, _register: SysReg) -> Option<bool> {
        None
    }

    /// A hardware configuration register, as returned by the target.
    fn register(&self, _register: SysReg) -> Option<u64> {
        None
    }
}

impl<F: Fn(Feature) -> Option<bool>> Target for F {
    fn feature(&self, feature: Feature) -> Option<bool> {
        self(feature)
    }
}

#[derive(Clone, Copy)]
struct Resources<T, F>(T, F);

impl<T: Target, F: Fn(Code, SysReg) -> Option<bool>> Target for Resources<T, F> {
    fn feature(&self, f: Feature) -> Option<bool> {
        self.0.feature(f)
    }
    fn resource(&self, c: Code, r: SysReg) -> Option<bool> {
        (self.1)(c, r)
    }
    fn register(&self, r: SysReg) -> Option<u64> {
        self.0.register(r)
    }
}

/// Resolve implementation-dependent accesses from a register inventory.
pub fn with_resources<T: Target, F: Fn(Code, SysReg) -> Option<bool>>(
    target: T,
    read: F,
) -> impl Target + use<T, F> {
    Resources(target, read)
}

#[derive(Clone, Copy)]
struct Registers<T, F>(T, F);

impl<T: Target, F: Fn(SysReg) -> Option<u64>> Target for Registers<T, F> {
    fn feature(&self, f: Feature) -> Option<bool> {
        self.0.feature(f)
    }
    fn resource(&self, c: Code, r: SysReg) -> Option<bool> {
        self.0.resource(c, r)
    }
    fn register(&self, r: SysReg) -> Option<u64> {
        (self.1)(r)
    }
}

/// Resolve resource counts and capabilities from hardware identification registers.
pub fn with_registers<T: Target, F: Fn(SysReg) -> Option<u64>>(
    target: T,
    read: F,
) -> impl Target + use<T, F> {
    Registers(target, read)
}

pub(super) enum Test {
    Feature(Feature, bool),
    Resource,
    Config(u8),
}

/// Hardware conditions for the instruction and its selected operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Requirements {
    pub(super) code: Code,
    pub(super) register: Option<SysReg>,
    pub(super) id: u16,
}

impl Instruction {
    pub fn requirements(&self) -> Requirements {
        requirements::requirements(self)
    }
}

impl Decoded {
    pub fn requirements(&self) -> Requirements {
        self.instruction().requirements()
    }
}

impl Requirements {
    pub fn supported_by(self, target: &(impl Target + ?Sized)) -> Option<bool> {
        self.evaluate(target, &mut Inputs::default())
    }

    pub(super) fn evaluate(
        self,
        target: &(impl Target + ?Sized),
        inputs: &mut Inputs,
    ) -> Option<bool> {
        use requirements::{GROUPS, OFFSETS, TESTS};
        let i = usize::from(self.id);
        let mut result = Some(false);
        let mut resource = None;
        let mut config = None;
        for j in GROUPS[i]..GROUPS[i + 1] {
            let j = usize::from(j);
            let mut group = Some(true);
            for term in &TESTS[usize::from(OFFSETS[j])..usize::from(OFFSETS[j + 1])] {
                let answer = match *term {
                    Test::Feature(f, wanted) => {
                        inputs.read(f, || target.feature(f)).map(|v| v == wanted)
                    }
                    Test::Resource | Test::Config(_) => {
                        let known = *resource.get_or_insert_with(|| {
                            self.register.and_then(|r| target.resource(self.code, r))
                        });
                        known.or_else(|| match *term {
                            Test::Config(id) => *config.get_or_insert_with(|| {
                                requirements::config(id, |r| target.register(r))
                            }),
                            _ => None,
                        })
                    }
                };
                if answer == Some(false) {
                    group = Some(false);
                    break;
                }
                if answer.is_none() {
                    group = None;
                }
            }
            if group == Some(true) {
                return group;
            }
            if group.is_none() {
                result = None;
            }
        }
        result
    }
}

/// Feature operands shared between alternative encodings and execution checks.
#[derive(Default)]
pub(super) struct Inputs([Option<(Feature, Option<bool>)>; requirements::INPUTS]);

impl Inputs {
    pub fn get(&self, feature: Feature) -> Option<Option<bool>> {
        self.0
            .iter()
            .flatten()
            .find(|(f, _)| *f == feature)
            .map(|(_, v)| *v)
    }

    fn read(&mut self, feature: Feature, read: impl FnOnce() -> Option<bool>) -> Option<bool> {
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
