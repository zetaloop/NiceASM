//! Hardware requirements for A32 and T32 instructions.

use super::{Code, Feature, Instruction, Mnemonic, Record, SysReg, generated, system::Selection};
use crate::arm::barrier::{and, or};
crate::arm::cpu::target!();

#[derive(Default)]
pub(super) struct Inputs {
    features: crate::arm::cpu::Inputs<{ generated::INPUTS }>,
    pub registers: crate::arm::cpu::Inputs<{ generated::REGISTERS }, SysReg, u64>,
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
