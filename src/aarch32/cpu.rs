//! Hardware requirements for A32 and T32 instructions.

use super::{Code, Feature, Instruction, Mnemonic, Record, SysReg, generated, system::Selection};
use crate::arm::barrier::{and, or};
pub use crate::arm::cpu::{Profile, baseline, exact};

#[derive(Default)]
pub(super) struct Inputs {
    features: crate::arm::cpu::Inputs<{ generated::INPUTS }>,
    pub registers: crate::arm::cpu::Inputs<{ generated::REGISTERS }, SysReg, u64>,
}

/// Capabilities of a target, independent of the current execution context.
pub trait Target {
    fn feature(&self, feature: Feature) -> Option<bool>;

    /// Implementation of a system transfer with this direction and width.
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

/// Resolve implementation-defined system accesses from a register inventory.
pub fn with_resources<T: Target, F: Fn(Code, SysReg) -> Option<bool>>(
    target: T,
    read: F,
) -> impl Target + use<T, F> {
    struct Resources<T, F>(T, F);
    impl<T: Target, F: Fn(Code, SysReg) -> Option<bool>> Target for Resources<T, F> {
        fn feature(&self, feature: Feature) -> Option<bool> {
            self.0.feature(feature)
        }
        fn resource(&self, code: Code, register: SysReg) -> Option<bool> {
            (self.1)(code, register)
        }
        fn register(&self, register: SysReg) -> Option<u64> {
            self.0.register(register)
        }
    }
    Resources(target, read)
}

/// Resolve resource counts and capabilities from hardware identification registers.
pub fn with_registers<T: Target, F: Fn(SysReg) -> Option<u64>>(
    target: T,
    read: F,
) -> impl Target + use<T, F> {
    struct Registers<T, F>(T, F);
    impl<T: Target, F: Fn(SysReg) -> Option<u64>> Target for Registers<T, F> {
        fn feature(&self, feature: Feature) -> Option<bool> {
            self.0.feature(feature)
        }
        fn resource(&self, code: Code, register: SysReg) -> Option<bool> {
            self.0.resource(code, register)
        }
        fn register(&self, register: SysReg) -> Option<u64> {
            (self.1)(register)
        }
    }
    Registers(target, read)
}

pub(super) struct Group {
    pub features: &'static [Feature],
    pub config: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Requirements {
    code: Code,
    register: Option<SysReg>,
    id: u8,
}

impl Instruction {
    pub fn requirements(&self) -> Requirements {
        use Mnemonic as M;
        let code = self.code();
        let mut id = generated::REQUIREMENTS[code.0 as usize];
        let mut register = None;
        match code.mnemonic() {
            M::MCR | M::MRC | M::MCRR | M::MRRC => {
                let write = self.fields & (1 << 20) == 0;
                let pair = matches!(code.mnemonic(), M::MRRC | M::MCRR);
                let reg = self.cp_register(pair, write);
                register = Some(reg);
                id = match reg.selection(write) {
                    Selection::Named(r) => {
                        generated::RESOURCES[r.0 as usize]
                            [2 * usize::from(pair) + usize::from(write)]
                    }
                    Selection::Identification => generated::RESOURCES[SysReg::MIDR.0 as usize][0],
                    Selection::Unallocated => generated::UNALLOCATED,
                    Selection::Implementation => generated::IMPLEMENTATION,
                };
            }
            M::VMRS | M::VMSR if self.fp_selector(code.mnemonic() == M::VMSR).is_none() => {
                id = generated::UNALLOCATED
            }
            _ => (),
        }
        Requirements { code, register, id }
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
        let mut feature = |f| inputs.features.read(f, || target.feature(f));
        and(feature(Feature::AA32), || {
            let mut resource = None;
            let mut supported = Some(false);
            for group in generated::CONDITIONS[self.id as usize] {
                let mut satisfied = Some(true);
                for &f in group.features {
                    satisfied = and(satisfied, || feature(f));
                }
                if let Some(id) = group.config {
                    satisfied = and(satisfied, || {
                        resource
                            .get_or_insert_with(|| {
                                target.resource(self.code, self.register.unwrap())
                            })
                            .or_else(|| {
                                generated::config(id, |r| {
                                    inputs.registers.read(r, || target.register(r))
                                })
                            })
                    });
                }
                supported = or(supported, || satisfied);
                if supported == Some(true) {
                    break;
                }
            }
            supported
        })
    }
}
