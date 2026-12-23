use super::super::{Isa, MemoryOrder, Mode, Offset, Register, Shift, Storage, SysReg, Writeback};
use super::integer::{Core, source};
use super::{Effects, MemoryAddress, RegisterAccess};

#[derive(Clone, Copy)]
pub(in crate::aarch32) enum Data {
    Core {
        load: bool,
        bytes: u8,
        low: bool,
        writeback: bool,
        exclusive: bool,
        order: MemoryOrder,
        unprivileged: bool,
    },
    Preload,
    Table(u8),
    Debug(bool),
}

impl<V, C: ?Sized> Effects<'_, V, C> {
    pub(super) fn data_registers(&self, first: usize, bytes: u8) -> u16 {
        let reg = self.reg(first) as u8;
        let mut data = 1u16 << reg;
        if bytes == 8 {
            if self.instruction.code.isa() == Isa::T32 {
                data |= 1 << (self.reg(first + 1) as u8);
            } else {
                // An odd Rt can also select the pair starting at Rt & ~1.
                if reg & 1 != 0 {
                    data |= data >> 1;
                }
                data |= 2u16 << reg;
            }
        }
        data
    }

    pub(super) fn data(
        &self,
        data: Data,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let inst = self.instruction;
        let mode = self.env.mode;
        let mut core = Core::default();
        match inst.data_address() {
            MemoryAddress::Literal(_) => {
                let aligned = inst.code.relative().unwrap().align;
                core.read(Register::PC, if aligned { !3 } else { u32::MAX });
            }
            MemoryAddress::Base(mem) => {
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
            Data::Table(_) => {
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
                exclusive,
                unprivileged,
                ..
            } => {
                maybe |= unprivileged && mode.is_none_or(|m| m == Mode::Hyp);
                let status = exclusive && !load;
                let first = usize::from(status);
                if status {
                    core.write(self.reg(0));
                }
                let mut data = self.data_registers(first, bytes);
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
