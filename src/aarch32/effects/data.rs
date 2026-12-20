use super::super::{Isa, Mode, Offset, Operand, Register, Shift, Storage, SysReg, Writeback};
use super::integer::{Core, source};
use super::{Effects, RegisterAccess};

pub(in crate::aarch32) enum Data {
    Core {
        load: bool,
        bytes: u8,
        status: bool,
        unprivileged: bool,
    },
    Preload,
    Table,
    Debug(bool),
}

impl<V> Effects<'_, V> {
    pub(super) fn data(
        &self,
        data: Data,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let inst = self.instruction;
        let mode = self.env.mode;
        let mut core = Core::default();
        let address = inst
            .operands()
            .find(|op| matches!(op, Operand::Memory(_) | Operand::Address(_)))
            .unwrap();
        match address {
            Operand::Address(_) => {
                let aligned = inst.code.relative().unwrap().align;
                core.read(Register::PC, if aligned { !3 } else { u32::MAX });
            }
            Operand::Memory(mem) => {
                core.read(mem.base, u32::MAX);
                if mem.writeback != Writeback::None {
                    core.write(mem.base);
                }
                if let Offset::Register { index, shift, .. } = mem.offset {
                    let bits = match shift {
                        Shift::Immediate(k, n) => source(k, n, u32::MAX, false),
                        Shift::Rrx => !1,
                        Shift::Register(..) => unreachable!(),
                    };
                    core.read(index, bits);
                }
            }
            _ => unreachable!(),
        }
        let mut maybe = conditional || inst.unpredictable();
        match data {
            Data::Preload => (),
            Data::Table => {
                core.read(Register::PC, u32::MAX);
                core.write(Register::PC);
            }
            Data::Debug(load) => {
                let sys = if load {
                    SysReg::DBGDTRTXINT
                } else {
                    SysReg::DBGDTRRXINT
                };
                emit(RegisterAccess::word(Storage::System(sys), load, maybe));
            }
            Data::Core {
                load,
                bytes,
                status,
                unprivileged,
            } => {
                maybe |= unprivileged && mode.is_none_or(|m| m == Mode::Hyp);
                let first = usize::from(status);
                if status {
                    core.write(self.reg(0));
                }
                let reg = self.reg(first);
                let mut data = 1u16 << (reg as u8);
                if bytes == 8 {
                    if inst.code.isa() == Isa::T32 {
                        data |= 1 << (self.reg(first + 1) as u8);
                    } else {
                        // An odd Rt can also select the pair starting at Rt & ~1.
                        if reg as u8 & 1 != 0 {
                            data |= data >> 1;
                        }
                        data |= 2u16 << (reg as u8);
                    }
                }
                let bits = u32::MAX >> (32 - 8 * bytes.min(4));
                while data != 0 {
                    let r = Register::ALL[data.trailing_zeros() as usize];
                    data &= data - 1;
                    if load {
                        core.write(r);
                    } else if status {
                        core.possible(r, bits, mode, emit);
                    } else {
                        core.read(r, bits);
                    }
                }
            }
        }
        core.emit(mode, maybe, emit);
    }
}
