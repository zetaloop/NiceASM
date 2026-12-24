mod banked;
mod barrier;
mod data;
pub(super) use data::Data;
mod exception;
pub use exception::A64SysReg;
pub(super) use exception::Entry;
mod float;
mod integer;
mod memory;
pub use memory::{MemoryAccess, MemoryAddress, MemoryOperation, MemoryRange};
mod multiple;
pub(super) use multiple::Index;
mod shift;
mod stack;
mod state;
pub(super) use shift::{Motion, ShiftRule};
mod status;
mod storage;
mod system;
pub(super) use system::{El3Access, SystemAccess, SystemRole};
mod vector;
pub(super) use float::{Control, Float};
pub(super) use storage::Transfer;
pub use storage::{Environment, Mode, Storage};

use super::{
    Access, Condition, Encoding, Flag, Instruction, ItSlot, Operand, Psr, Register, Runs, Shift,
    ShiftKind, cpu, generated,
};

pub(super) struct Plan {
    pub rule: Rule,
    pub scalar: bool,
    pub control: Option<Control>,
}

#[derive(Clone, Copy)]
pub(super) enum Rule {
    None,
    Integer(u8, u8),
    BitField(bool),
    SelectBytes,
    Upper,
    Adr,
    Address(Data),
    Branch {
        link: bool,
        relative: bool,
    },
    CompareBranch(bool),
    Banked,
    Coprocessor,
    Status,
    It,
    Endian,
    Pan,
    ChangeMode,
    Entry(Entry),
    Halt,
    SynchronizeErrors,
    List {
        load: bool,
        pair: bool,
        index: Index,
    },
    Vectors {
        load: bool,
        limit: u16,
        index: Index,
    },
    VectorMemory {
        load: bool,
        width: u8,
        elements: u8,
    },
    Lookup {
        extend: bool,
    },
    Select(Condition, u8),
    Copy(Part, Part),
    Constant(bool),
    Pair,
    FloatStatus,
    Packed(Inputs, u8),
    Exchange(u8),
    Shift(ShiftRule),
    Scalar {
        inputs: u8,
        width: u8,
        result: ResultKind,
    },
    Eret,
    Rfe(Index),
    Srs(Index),
}

#[derive(Clone, Copy)]
pub(super) enum Inputs {
    Whole,
    Magnitude,
    Narrow,
    Estimate,
    Extract,
    Accumulate,
    Interleaved(bool),
    Words([u8; 3]),
    Complex(u8),
}

#[derive(Clone, Copy)]
pub(super) enum ResultKind {
    Value,
    Compare,
    Convert,
    Fixed,
}

#[derive(Clone, Copy)]
pub(super) enum Part {
    Full,
    Low(u8),
    Top,
}

/// A value sampled before the instruction executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegisterInput {
    Register(Register),
    /// An explicitly selected register bank, independent of the current mode.
    Banked(super::BankedReg),
    /// Return the flag value in the least significant bit.
    Flag(Flag),
    /// One of `CPSR.GE[3:0]`, returned in bit zero.
    Ge(u8),
    /// One raw storage bit, including architecturally mapped AArch64 fields.
    /// Return the value in bit zero or `None` if the bit is not observable.
    System {
        register: super::SysReg,
        bit: u32,
    },
    /// One bit of AArch64 storage without an AArch32 mapping.
    A64 {
        register: A64SysReg,
        bit: u32,
    },
    /// A complete element, indexed from the low end of its containing Q register.
    VectorElement {
        register: super::VReg,
        index: usize,
        bytes: u8,
    },
}

pub trait RegisterValues {
    fn read(&self, input: RegisterInput) -> Option<u32>;
}

impl RegisterValues for () {
    fn read(&self, _: RegisterInput) -> Option<u32> {
        None
    }
}

#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub struct Snapshot<F>(F);

impl<F: Fn(RegisterInput) -> Option<u32>> RegisterValues for Snapshot<F> {
    fn read(&self, input: RegisterInput) -> Option<u32> {
        (self.0)(input)
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Original {
    Canonical,
    Condition(Condition),
    Source(Register),
    ListPc,
}

#[derive(Debug, Clone, Copy)]
pub struct Effects<'a, V = (), C: ?Sized = cpu::Profile> {
    instruction: &'a Instruction,
    env: Environment,
    pub(super) original: Original,
    values: V,
    cpu: Option<&'a C>,
}

/// Bit positions are relative to `storage`. For example, a read of `S1` uses bits 32 through 63 of `Q0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegisterAccess {
    pub storage: Storage,
    pub access: Access,
    pub bits: Runs,
}

impl RegisterAccess {
    fn mask(storage: Storage, access: Access, mask: impl Into<u128>, emit: &mut impl FnMut(Self)) {
        for bits in Runs::from_mask(mask.into()) {
            emit(Self {
                storage,
                access,
                bits,
            });
        }
    }

    fn direction(write: bool, conditional: bool) -> Access {
        match (write, conditional) {
            (false, false) => Access::Read,
            (false, true) => Access::ConditionalRead,
            (true, false) => Access::Write,
            (true, true) => Access::ConditionalWrite,
        }
    }

    fn word(storage: Storage, write: bool, conditional: bool) -> Self {
        Self::new(storage, Self::direction(write, conditional), 0, 32)
    }

    fn new(storage: Storage, access: Access, first: u32, size: u32) -> Self {
        Self {
            storage,
            access,
            bits: Runs {
                first,
                size,
                count: 1,
                stride: 0,
            },
        }
    }
}

impl Instruction {
    fn checks_execution(&self) -> bool {
        let form = self.code.form();
        form.constrained_condition
            && (form.encoding == Encoding::Arm || self.slot != ItSlot::Outside)
    }

    pub fn effects(&self) -> Effects<'_> {
        Effects {
            instruction: self,
            env: Environment::default(),
            original: Original::Canonical,
            values: (),
            cpu: None,
        }
    }
}

/// APSR accesses at the architectural bit positions of NZCV, Q and `GE[3:0]`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlagEffects {
    /// Bits that may be read, including the execution condition.
    pub read: u32,
    /// Bits that may be assigned a result.
    pub written: u32,
    /// Subset of `read` that can be skipped.
    pub conditional_read: u32,
    /// Subset of `written` that can be skipped.
    pub conditional_write: u32,
}

impl<'a, V: RegisterValues, C: ?Sized> Effects<'a, V, C> {
    /// Supplies the target's hardware capabilities independently of execution state.
    pub fn with_cpu<'b, F: super::cpu::Target + ?Sized>(self, target: &'b F) -> Effects<'b, V, F>
    where
        'a: 'b,
    {
        Effects {
            instruction: self.instruction,
            env: self.env,
            original: self.original,
            values: self.values,
            cpu: Some(target),
        }
    }

    pub fn with_env(mut self, env: impl Into<Environment>) -> Self {
        self.env = env.into().effective();
        self
    }

    /// Borrows the register values from before the instruction executes.
    pub fn with_snapshot<'b, R: RegisterValues + ?Sized>(
        self,
        values: &'b R,
    ) -> Effects<'a, Snapshot<impl Fn(RegisterInput) -> Option<u32> + Copy + 'b>, C> {
        self.with_registers(move |input| values.read(input))
    }

    pub fn with_registers<F: Fn(RegisterInput) -> Option<u32>>(
        self,
        read: F,
    ) -> Effects<'a, Snapshot<F>, C> {
        Effects {
            instruction: self.instruction,
            env: self.env,
            original: self.original,
            values: Snapshot(read),
            cpu: self.cpu,
        }
    }

    fn test(&self, c: Condition) -> Option<bool> {
        c.evaluate(|f| self.values.read(RegisterInput::Flag(f)).map(|v| v & 1 != 0))
    }

    fn system_bit(&self, register: super::SysReg, bit: u32) -> Option<bool> {
        self.values
            .read(RegisterInput::System { register, bit })
            .map(|v| v & 1 != 0)
    }
}

impl<V: RegisterValues, C: cpu::Target + ?Sized> Effects<'_, V, C> {
    fn feature(&self, f: super::Feature) -> Option<bool> {
        self.cpu.and_then(|target| target.feature(f))
    }

    fn unsupported(&self, inputs: &mut cpu::Inputs) -> bool {
        self.cpu
            .is_some_and(|cpu| self.instruction.requirements().evaluate(cpu, inputs) == Some(false))
    }

    pub fn flags(&self) -> FlagEffects {
        let inst = self.instruction;
        if inst.code.form().has_flags
            || inst.checks_execution()
            || matches!(self.original, Original::Condition(_))
        {
            return self.flag_access(false).0;
        }
        let read = inst.condition().map_or(0, Condition::flags_read);
        if read == 0 || self.unsupported(&mut cpu::Inputs::default()) {
            return FlagEffects::default();
        }
        FlagEffects::access(read, 0)
    }

    fn flag_access(&self, test_condition: bool) -> (FlagEffects, Option<bool>, Option<u8>) {
        if self.unsupported(&mut cpu::Inputs::default()) {
            return (FlagEffects::default(), Some(false), None);
        }
        self.evaluate(test_condition)
    }

    fn evaluate(&self, test_condition: bool) -> (FlagEffects, Option<bool>, Option<u8>) {
        let inst = self.instruction;
        let form = inst.code.form();
        let mut flags = if form.has_flags {
            inst.code.flag_effects(inst)
        } else {
            FlagEffects::default()
        };
        let mut execute = Some(true);
        if (flags.written == FlagEffects::APSR || flags.read == FlagEffects::APSR)
            && let Some(transfer) = inst.code.transfer(inst)
        {
            execute = transfer.permitted(self.env);
            flags.guard(execute);
        }
        // K1.1.7 allows both forced execution and a NOP, regardless of NZCV.
        let raw_condition = match self.original {
            Original::Condition(c) => Some(c),
            _ => None,
        };
        if raw_condition.is_some()
            || inst.checks_execution() && inst.code.execution_constraint(inst)
        {
            if execute != Some(false) {
                let c = raw_condition
                    .or_else(|| inst.condition())
                    .or(inst.slot.condition())
                    .unwrap();
                flags.read |= c.flags_read();
                flags.guard(None);
                execute = None;
            }
        } else if let Some(c) = inst.condition() {
            let required = c.flags_read();
            if execute != Some(false)
                && (test_condition || flags.written != 0 || flags.read & !required != 0)
            {
                let taken = self.test(c);
                flags.guard(taken);
                if taken != Some(true) {
                    execute = taken;
                }
            }
            flags.read |= required;
            flags.conditional_read &= !required;
        }
        let mut count = None;
        if flags.written & Flag::C.mask() != 0
            && let Some(reg) = inst.code.shift_count(inst.fields)
        {
            count = self
                .values
                .read(RegisterInput::Register(reg))
                .map(|n| n as u8);
            match count {
                Some(0) => {
                    flags.written &= !Flag::C.mask();
                    flags.conditional_write &= !Flag::C.mask();
                }
                None => flags.conditional_write |= Flag::C.mask(),
                _ => {}
            }
        }
        (flags, execute, count)
    }

    pub fn registers(&self, mut emit: impl FnMut(RegisterAccess)) {
        let mut inputs = cpu::Inputs::default();
        if self.unsupported(&mut inputs) {
            return;
        }
        let plan = self.instruction.code.register_plan();
        let (flags, execute, count) = self.evaluate(!matches!(plan.rule, Rule::None));
        if flags.read != 0 {
            flags.cpsr(false, &mut emit);
        }
        if flags.written != 0 {
            flags.cpsr(true, &mut emit);
        }
        if execute == Some(false) || plan.scalar && !self.scalar_enabled() {
            return;
        }
        let conditional = execute.is_none();
        if flags.written == FlagEffects::APSR
            && let Some(transfer) = self.instruction.code.transfer(self.instruction)
        {
            self.restore_status(transfer, conditional, &mut emit);
        }
        if let Some(control) = plan.control {
            self.fp_control(control, conditional, &mut emit);
        }
        match plan.rule {
            Rule::None => {}
            Rule::Integer(writes, reads) => self.integer(
                writes,
                generated::INTEGER_READS[usize::from(reads)],
                flags,
                count,
                conditional,
                &mut emit,
            ),
            Rule::Address(data) => self.data(data, conditional, &mut emit),
            Rule::BitField(insert) => self.bit_field(insert, conditional, &mut emit),
            Rule::SelectBytes => self.select_bytes(conditional, &mut emit),
            Rule::Upper => self.core(0, true, conditional, 0xffff0000, &mut emit),
            Rule::Adr => {
                emit(RegisterAccess::new(
                    Storage::Register(Register::PC),
                    RegisterAccess::direction(false, conditional),
                    2,
                    30,
                ));
                self.core(0, true, conditional, u32::MAX, &mut emit);
            }
            Rule::Branch { link, relative } => self.branch(link, relative, conditional, &mut emit),
            Rule::CompareBranch(nonzero) => self.compare_branch(nonzero, conditional, &mut emit),
            Rule::Banked => self.banked(conditional).for_each(emit),
            Rule::Coprocessor => self.coprocessor(conditional, &inputs, &mut emit),
            Rule::Entry(entry) => self.exception(entry, conditional, &mut emit),
            Rule::Halt => self.halt(conditional, &mut emit),
            Rule::SynchronizeErrors => self.synchronize_errors(&mut emit),
            Rule::Status => self.status(conditional, &mut emit),
            Rule::It | Rule::Endian | Rule::Pan | Rule::ChangeMode => {
                self.control(plan.rule, conditional, &mut emit)
            }
            Rule::List { load, pair, .. } => self.multiple(load, pair, conditional, &mut emit),
            Rule::Vectors { load, limit, .. } => self.vectors(load, limit, conditional, &mut emit),
            Rule::VectorMemory { load, width, .. } => {
                self.vector_memory(load, width, conditional, &mut emit)
            }
            Rule::Lookup { extend } => self.lookup(extend, conditional, &mut emit),
            Rule::Select(c, width) => self.select(c, width, conditional, &mut emit),
            Rule::Copy(dst, src) => self.copy(dst, src, conditional, &mut emit),
            Rule::Constant(merge) => self.constant(merge, conditional, &mut emit),
            Rule::Pair => self.pair(conditional, &mut emit),
            Rule::FloatStatus => self.fp_status(conditional, &mut emit),
            Rule::Packed(inputs, width) => self.packed(inputs, width, conditional, &mut emit),
            Rule::Exchange(width) => self.exchange(width, conditional, &mut emit),
            Rule::Shift(rule) => self.vector_shift(rule, conditional, &mut emit),
            Rule::Scalar {
                inputs,
                width,
                result,
            } => self.scalar(inputs, width, result, conditional, &mut emit),
            Rule::Eret => self.eret(conditional, &mut emit),
            Rule::Rfe(_) => self.rfe(conditional, &mut emit),
            Rule::Srs(_) => self.srs(conditional, &mut emit),
        }
    }
}

impl FlagEffects {
    fn cpsr(self, write: bool, emit: &mut impl FnMut(RegisterAccess)) {
        let (all, maybe) = if write {
            (self.written, self.conditional_write)
        } else {
            (self.read, self.conditional_read)
        };
        for (bits, conditional) in [(all & !maybe, false), (maybe, true)] {
            RegisterAccess::mask(
                Storage::Cpsr,
                RegisterAccess::direction(write, conditional),
                bits,
                emit,
            );
        }
    }
    fn guard(&mut self, taken: Option<bool>) {
        match taken {
            Some(true) => {}
            Some(false) => *self = Self::default(),
            None => {
                self.conditional_read = self.read;
                self.conditional_write = self.written;
            }
        }
    }
    pub const NZCV: u32 = 0xf000_0000;
    pub(super) const NZ: u32 = Flag::N.mask() | Flag::Z.mask();
    pub(super) const NZC: u32 = Self::NZ | Flag::C.mask();
    pub const Q: u32 = 1 << 27;
    pub const GE: u32 = 15 << 16;
    pub const APSR: u32 = Self::NZCV | Self::Q | Self::GE;

    pub(super) fn access(read: u32, written: u32) -> Self {
        Self {
            read,
            written,
            ..Self::default()
        }
    }

    pub(super) fn saturation(possible: bool) -> Self {
        let q = if possible { Self::Q } else { 0 };
        Self {
            written: q,
            conditional_write: q,
            ..Self::default()
        }
    }

    pub(super) fn signed_saturation(operand: Operand, width: u32) -> Self {
        let Operand::Shift(Shift::Immediate(ShiftKind::Asr, n)) = operand else {
            unreachable!()
        };
        Self::saturation(width + u32::from(n) < 32)
    }

    pub(super) fn status_write(operand: Operand) -> Self {
        let Operand::Psr(Psr {
            saved: false,
            mask: Some(mask),
        }) = operand
        else {
            return Self::default();
        };
        let nzcvq = if mask & 8 != 0 {
            Self::NZCV | Self::Q
        } else {
            0
        };
        let ge = if mask & 4 != 0 { Self::GE } else { 0 };
        Self::access(0, nzcvq | ge)
    }

    pub(super) fn shift(operand: Operand, written: u32) -> Self {
        let Operand::Shift(shift) = operand else {
            unreachable!()
        };
        let mut flags = Self::access(0, written);
        match shift {
            Shift::Rrx => flags.read = Flag::C.mask(),
            Shift::Immediate(ShiftKind::Lsl, 0) if written == Self::NZC => flags.written = Self::NZ,
            _ => {}
        }
        flags
    }
}
