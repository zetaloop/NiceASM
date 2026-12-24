use super::Symbol;
use super::{Binding, Condition, Instruction, Isa, Mnemonic, Operand, Register, Slot};
use crate::format::{addend, write_hex};
#[cfg(feature = "alloc")]
use alloc::string::String;
use core::fmt;

impl fmt::Display for Instruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Formatter::new().write(self, f)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolKind {
    Branch(Isa),
    Address,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Formatter {
    ip: Option<u32>,
}

#[derive(Clone, Copy)]
pub struct Formatted<'a> {
    formatter: Formatter,
    instruction: &'a Instruction,
}

impl fmt::Display for Formatted<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.formatter.write(self.instruction, out)
    }
}

impl fmt::Debug for Formatted<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, out)
    }
}

impl Formatter {
    pub const fn new() -> Self {
        Self { ip: None }
    }

    /// Renders numeric targets relative to this instruction's position in assembly source.
    pub const fn with_ip(self, ip: u32) -> Self {
        Self { ip: Some(ip) }
    }

    pub const fn display<'a>(&self, instruction: &'a Instruction) -> Formatted<'a> {
        Formatted {
            formatter: *self,
            instruction,
        }
    }

    #[inline]
    #[cfg(feature = "alloc")]
    pub fn format(&self, instruction: &Instruction) -> String {
        let mut out = String::with_capacity(32);
        self.write(instruction, &mut out).unwrap();
        out
    }

    pub fn write(&self, instruction: &Instruction, output: &mut impl fmt::Write) -> fmt::Result {
        self.write_with(instruction, output, |_, _| None)
    }

    /// Branches pass the destination ISA. Address operands include any state bit used by `ADR PC`.
    pub fn write_with<'a>(
        &self,
        instruction: &Instruction,
        output: &mut impl fmt::Write,
        mut symbols: impl FnMut(u32, SymbolKind) -> Option<Symbol<'a>>,
    ) -> fmt::Result {
        let preferred = instruction.preferred();
        let unnamed = match instruction.mnemonic() {
            Mnemonic::MRS | Mnemonic::VMRS => instruction.operand(1),
            Mnemonic::MSR | Mnemonic::VMSR => instruction.operand(0),
            _ => None,
        }
        .is_some_and(|op| match op {
            Operand::Psr(psr) => psr.mask == Some(0),
            Operand::Banked(reg) => reg.name().is_none(),
            Operand::System(reg) => reg.name().is_none(),
            _ => false,
        });
        if unnamed
            || matches!(
                (instruction.code.slot(0), instruction.code.slot(1)),
                (Some(Slot::Structure(..)), _) | (_, Some(Slot::Vectors { .. }))
            ) && {
                let list = instruction.list();
                list.count == 0 || list.registers().is_none()
            }
            || preferred.invalid_bits()
            || matches!(instruction.code.binding(), Binding::Repeated)
                && matches!(instruction.operand(1), Some(Operand::Immediate(n)) if (n.value() as i64) < 0)
            || matches!(instruction.code.binding(), Binding::Singles)
                && preferred.operands().len() == 3
        {
            let suffix = if instruction.code.isa() == Isa::T32 {
                ".w"
            } else {
                ""
            };
            return write!(output, ".inst{suffix} {:#010x}", instruction.fields);
        }
        let mnemonic = preferred.mnemonic();
        let name = mnemonic.name();
        let (stem, suffix) = name.split_at(name.find('.').unwrap_or(name.len()));
        output.write_str(stem)?;
        if mnemonic == Mnemonic::IT
            && let Some(Operand::It(state)) = instruction.operand(0)
        {
            let c = state.slot().condition().unwrap();
            let mut tail = state.advance();
            while let Some(next) = tail.slot().condition() {
                output.write_str(if next == c { "t" } else { "e" })?;
                tail = tail.advance();
            }
            output.write_str(" ")?;
            return output.write_str(Condition::NAMES[c as usize]);
        }
        if let Some(c) = instruction.condition()
            && c != Condition::Al
        {
            output.write_str(Condition::NAMES[c as usize])?;
        }
        if preferred.wide_suffix() {
            output.write_str(".w")?;
        }
        output.write_str(suffix)?;
        if mnemonic == Mnemonic::TSB {
            return output.write_str(" csync");
        }
        for (i, op) in preferred.operands().enumerate() {
            output.write_str(if i == 0 { " " } else { ", " })?;
            match op {
                Operand::Register(r) => output.write_str(r.name())?,
                Operand::Vector(r) => output.write_str(r.name())?,
                Operand::Lane(r, n) => write!(output, "{}[{n}]", r.name())?,
                Operand::Vectors(list) | Operand::Lanes(list, _) | Operand::Broadcast(list) => {
                    output.write_str("{")?;
                    for (i, reg) in list.registers().unwrap().enumerate() {
                        if i != 0 {
                            output.write_str(", ")?;
                        }
                        output.write_str(reg.name())?;
                        match op {
                            Operand::Lanes(_, index) => write!(output, "[{index}]")?,
                            Operand::Broadcast(_) => output.write_str("[]")?,
                            _ => {}
                        }
                    }
                    output.write_str("}")?;
                }
                Operand::Address(_)
                    if matches!(instruction.code.slot(1), Some(Slot::Vectors { .. })) =>
                {
                    output.write_str("pc")?
                }
                Operand::Writeback(r) => {
                    output.write_str(r.name())?;
                    output.write_str("!")?
                }
                Operand::Barrier(option) => output.write_str(option.name().unwrap())?,
                Operand::Psr(psr) => psr.write(output)?,
                Operand::Banked(reg) => output.write_str(reg.name().unwrap())?,
                Operand::ApsrNzcv => output.write_str("apsr_nzcv")?,
                Operand::Coprocessor(cp) => write!(output, "p{cp}")?,
                Operand::CpRegister(cr) => write!(output, "c{cr}")?,
                Operand::System(reg) => output.write_str(reg.name().unwrap())?,
                Operand::Memory(m) => m.write(output)?,
                Operand::Shift(s) => s.write(output)?,
                Operand::BigEndian(big) => output.write_str(if big { "be" } else { "le" })?,
                Operand::Interrupts(mask) => {
                    for (flag, ch) in [(4, "a"), (2, "i"), (1, "f")] {
                        if mask & flag != 0 {
                            output.write_str(ch)?;
                        }
                    }
                }
                Operand::Immediate(v) if matches!(mnemonic, Mnemonic::LDC | Mnemonic::STC) => {
                    write!(output, "{{{}}}", v.value())?
                }
                Operand::Float(v) => write!(output, "#{:?}", v.value())?,
                Operand::Immediate(v) => write!(output, "#{}", v.value())?,
                Operand::RotatedImmediate(_) => write!(
                    output,
                    "#{}, #{}",
                    instruction.fields & 255,
                    (instruction.fields >> 8 & 15) * 2
                )?,
                Operand::Address(_)
                    if matches!(mnemonic, Mnemonic::LDC | Mnemonic::STC)
                        && preferred.operands().len() == 4 =>
                {
                    output.write_str("[pc]")?
                }
                Operand::Address(address) => {
                    let kind = if instruction.adr_pc() {
                        SymbolKind::Address
                    } else {
                        instruction
                            .branch_isa()
                            .map_or(SymbolKind::Address, SymbolKind::Branch)
                    };
                    if let Some(symbol) = symbols(address, kind) {
                        symbol.write_name(output, |n| {
                            Operand::from_name(n).is_some()
                                || super::ShiftKind::from_name(n).is_some()
                        })?;
                        addend(output, symbol.offset)?;
                    } else if let Some(ip) = self.ip {
                        output.write_char('.')?;
                        addend(output, i64::from(address.wrapping_sub(ip) as i32))?;
                    } else {
                        write_hex(output, address.into())?;
                    }
                }
                Operand::List(mask) | Operand::UserList(mask) | Operand::ExceptionReturn(mask) => {
                    output.write_str("{")?;
                    let mut sep = "";
                    for r in Register::ALL {
                        if mask & (1 << r as u8) != 0 {
                            output.write_str(sep)?;
                            output.write_str(r.name())?;
                            sep = ", ";
                        }
                    }
                    output.write_str(if matches!(op, Operand::List(_)) {
                        "}"
                    } else {
                        "}^"
                    })?;
                }
                Operand::It(_) | Operand::Bits(_) => unreachable!(),
            }
        }
        Ok(())
    }
}
