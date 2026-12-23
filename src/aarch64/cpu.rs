//! Target feature sets for AArch64.

use super::{Code, Feature, Instruction, Record, SysReg, generated::requirements};

pub use crate::arm::cpu::{Profile, baseline, exact};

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

impl Target for Profile {
    fn feature(&self, feature: Feature) -> Option<bool> {
        self.feature(feature)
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

impl Record {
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
        let mut result = Some(false);
        for (_, known) in self.alternatives(target, inputs, &mut Config::default()) {
            if known {
                return Some(true);
            }
            result = None;
        }
        result
    }

    /// A possible encoding can have different effects on different hardware.
    pub(super) fn alternatives<'a>(
        self,
        target: &'a (impl Target + ?Sized),
        inputs: &'a mut Inputs,
        config: &'a mut Config,
    ) -> impl Iterator<Item = (&'static [Test], bool)> + 'a {
        use requirements::{GROUPS, OFFSETS, TESTS};
        let state = inputs.read(Feature::AA64, || target.feature(Feature::AA64));
        let i = usize::from(self.id);
        let mut resource = None;
        (GROUPS[i]..GROUPS[i + 1]).filter_map(move |j| {
            if state == Some(false) {
                return None;
            }
            let j = usize::from(j);
            let terms = &TESTS[usize::from(OFFSETS[j])..usize::from(OFFSETS[j + 1])];
            let mut known = state.is_some();
            for term in terms {
                let answer = match *term {
                    Test::Feature(f, wanted) => {
                        inputs.read(f, || target.feature(f)).map(|v| v == wanted)
                    }
                    Test::Resource | Test::Config(_) => {
                        let known = *resource.get_or_insert_with(|| {
                            self.register.and_then(|r| target.resource(self.code, r))
                        });
                        known.or_else(|| match *term {
                            Test::Config(id) => {
                                requirements::config(id, |r| config.read(r, || target.register(r)))
                            }
                            _ => None,
                        })
                    }
                };
                if answer == Some(false) {
                    return None;
                }
                known &= answer.is_some();
            }
            Some((terms, known))
        })
    }
}

pub(super) type Inputs = crate::arm::cpu::Inputs<{ requirements::INPUTS + 1 }>;
pub(super) type Config = crate::arm::cpu::Inputs<{ requirements::REGISTERS }, SysReg, u64>;
