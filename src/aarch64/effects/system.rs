use super::generated::registers::{self as rules, PLANS};
use super::ranges::{Access, Coverage, RegisterAccess, Selection, VectorLengths};
use super::{
    Binding, Effects, ExceptionLevel, Register, RegisterInput, RegisterValues, Storage, SysReg,
};
use crate::aarch64::{
    Code, Feature, Instruction, Operand, PstateField, RegisterClass, Runs, SysOp, cpu,
};

#[derive(Clone, Copy)]
pub(in crate::aarch64) enum Argument {
    Single,
    Pair,
    Link,
}

pub(super) struct Transfer {
    first: u8,
    count: u8,
    lengths: VectorLengths,
    access: Access,
    source: Option<Runs>,
    system: Option<RegisterAccess<Runs>>,
    offset: Option<u16>,
}

fn interval((first, size): (u32, u32)) -> Runs {
    Runs {
        first,
        size,
        stride: 0,
        count: 1,
    }
}

impl Instruction {
    pub(super) fn trace_transfer(&self) -> bool {
        matches!(self.code, Code::MRS_RS_SYSTEMMOVE | Code::MSR_SR_SYSTEMMOVE)
            && SysReg::trace_selector((self.fields >> 5) as u16 | 0x8000)
    }
}

impl<V: RegisterValues, C: cpu::Target + ?Sized> Effects<'_, V, C> {
    pub(super) fn available_levels(&self, mut levels: u8) -> u8 {
        for el in [ExceptionLevel::EL2, ExceptionLevel::EL3] {
            let mask = 1 << el as u8;
            if levels & mask != 0 && !self.have_el(el) {
                levels &= !mask;
            }
        }
        levels
    }

    pub(super) fn debug_levels(&self) -> u8 {
        // DCPS requires the requested level even when execution stays at a higher EL.
        let requested = self.instruction.fields as u8 & 3;
        let levels = self.available_levels(0b1110);
        if levels & (1 << requested) == 0 {
            return 0;
        }
        match self.env.el {
            Some(el) => levels & (1 << (el as u8).max(requested)),
            None => levels & (u8::MAX << requested),
        }
    }

    pub(super) fn entry_levels(&self) -> u8 {
        use super::generated::sync::{HCR_TGE, MDCR_TDE};
        use crate::arm::barrier::{and, or};
        use ExceptionLevel::*;
        let code = self.instruction.code();
        let levels = match (code, self.env.el) {
            (Code::SMC_EX_EXCEPTION, _) | (_, Some(EL3)) => 0b1000,
            (Code::HVC_EX_EXCEPTION, None) => 0b1100,
            (Code::HVC_EX_EXCEPTION, _) | (_, Some(EL2)) => 0b0100,
            (_, Some(EL1)) if code != Code::BRK_EX_EXCEPTION => 0b0010,
            (_, None) => 0b1110,
            _ => {
                let route = and(self.el2_enabled(), || {
                    let tge = self.bit(SysReg::HCR_EL2, HCR_TGE);
                    if code == Code::BRK_EX_EXCEPTION {
                        or(tge, || self.bit(SysReg::MDCR_EL2, MDCR_TDE))
                    } else {
                        tge
                    }
                });
                return match route {
                    Some(false) => 0b0010,
                    Some(true) => 0b0100,
                    None => 0b0110,
                };
            }
        };
        self.available_levels(levels)
    }

    fn exception_entry(&self, levels: u8, emit: &mut dyn FnMut(RegisterAccess)) {
        use Access::*;
        let inst = self.instruction;
        let lengths = VectorLengths::current(self.env.vl_bytes);
        let control = rules::control(inst, &self.values);
        let taken = control.taken;
        control
            .accesses(lengths)
            .map(Into::into)
            .for_each(&mut *emit);
        // A conditional fault still reads its comparison operands when it falls through.
        if rules::fault(inst.code()) {
            inst.effects()
                .with_env(self.env)
                .general()
                .map(Into::into)
                .for_each(&mut *emit);
        }
        if taken == Some(false) {
            return;
        }
        let code = inst.code();
        let te = code == Code::TENTER_TE_EXCEPTION;
        let targets = (self.entry_levels() & levels) >> 1;
        let mut record = |reg, access, field: Option<(u32, u32)>| {
            emit(RegisterAccess {
                storage: Storage::System(reg),
                access,
                lengths,
                bits: field.map(|b| Selection::Fixed(interval(b))),
            })
        };
        let read = if taken.is_some() {
            Read
        } else {
            ConditionalRead
        };
        let write = if taken.is_some() {
            Write
        } else {
            ConditionalWrite
        };
        for (reg, bits) in [
            (SysReg::CURRENTEL, Some((2, 2))),
            (SysReg::SPSEL, rules::source(SysReg::SPSEL)),
            (SysReg::DAIF, rules::source(SysReg::DAIF)),
        ] {
            record(reg, read, bits);
            record(reg, write, bits);
        }
        let indexed = if te {
            Some(true)
        } else {
            self.feature(Feature::S1POE2)
        };
        for (j, [link, saved, syndrome, current, previous, base, fault]) in
            rules::BANKS.into_iter().enumerate()
        {
            if targets & (1 << j) == 0 {
                continue;
            }
            let (r, w) = if targets == 1 << j {
                (read, write)
            } else {
                (ConditionalRead, ConditionalWrite)
            };
            record(base, r, Some((11, 53)));
            record(saved, w, None);
            record(link, w, None);
            if !te {
                record(syndrome, w, None);
                record(fault, w, None);
            }
            if indexed != Some(false) {
                record(
                    current,
                    if indexed.is_some() {
                        r
                    } else {
                        ConditionalRead
                    },
                    None,
                );
                record(
                    previous,
                    if indexed.is_some() {
                        w
                    } else {
                        ConditionalWrite
                    },
                    None,
                );
                record(current, if te { w } else { ConditionalWrite }, None);
            }
        }
    }

    pub(super) fn trace(&self, emit: &mut dyn FnMut(RegisterAccess)) {
        if self.env.el == Some(ExceptionLevel::EL0) {
            return;
        }
        let inst = self.instruction;
        let write = inst.code == Code::MSR_SR_SYSTEMMOVE;
        let reg = SysReg::decode((inst.fields >> 5) as u16 | 0x8000, write);
        let Some(mut masks) = rules::trace(reg, write) else {
            return;
        };
        let mut config = cpu::Config::default();
        if let Some(cpu) = self.cpu {
            let mut inputs = cpu::Inputs::default();
            let mut selected = [0; 2];
            for (terms, _) in inst
                .requirements()
                .alternatives(cpu, &mut inputs, &mut config)
            {
                let profile = usize::from(
                    terms
                        .iter()
                        .any(|t| matches!(t, cpu::Test::Feature(Feature::ETE, true))),
                );
                selected[profile] = masks[profile];
            }
            masks = selected;
        }
        let Some(data) = masks
            .into_iter()
            .filter(|&id| id != 0)
            .map(|id| {
                let (certain, possible) = rules::trace_mask(
                    id,
                    |r| self.cpu.and_then(|cpu| config.read(r, || cpu.register(r))),
                    || self.feature(Feature::RME),
                );
                Coverage::all(certain.into()).either(Coverage::all(possible.into()))
            })
            .reduce(Coverage::either)
        else {
            return;
        };
        let lengths = VectorLengths::current(self.env.vl_bytes);
        let rt = Register {
            class: RegisterClass::X,
            number: inst.fields as u8 & 31,
        };
        if let Some(storage) = rt.storage(self.env) {
            let value = if write { data } else { Coverage::range(0, 64) };
            value
                .accesses(storage, !write, lengths)
                .map(Into::into)
                .for_each(&mut *emit);
        }
        data.accesses(Storage::System(reg), write, lengths)
            .map(Into::into)
            .for_each(emit);
    }

    pub(super) fn system_effects(&self, levels: u8, emit: &mut dyn FnMut(RegisterAccess)) -> bool {
        use Access::*;
        use ExceptionLevel::*;
        let code = self.instruction.code();
        let lengths = VectorLengths::current(self.env.vl_bytes);
        let mut record = |reg, access, bits: Option<(u32, u32)>| {
            emit(RegisterAccess {
                storage: Storage::System(reg),
                access,
                lengths,
                bits: bits.map(|b| Selection::Fixed(interval(b))),
            })
        };
        let el = self.env.el;
        let debug = match code {
            Code::SYS_CR_SYSTEMINSTRS
            | Code::SYSL_RC_SYSTEMINSTRS
            | Code::SYSP_CR_SYSPAIRINSTRS => {
                self.operation(emit);
                return true;
            }
            Code::SMC_EX_EXCEPTION
            | Code::HVC_EX_EXCEPTION
            | Code::SVC_EX_EXCEPTION
            | Code::BRK_EX_EXCEPTION
            | Code::TENTER_TE_EXCEPTION => {
                self.exception_entry(levels, emit);
                return true;
            }
            Code::MSR_SI_PSTATE => {
                let field = PstateField::read(self.instruction.fields).unwrap();
                let reg = field.register();
                if reg == SysReg::SVCR {
                    return self.svcr(emit);
                }
                if el == Some(EL0) && (self.instruction.fields >> 16) & 7 != 3 {
                    return true;
                }
                let bits = rules::source(reg);
                if reg == SysReg::DAIF {
                    record(reg, Read, bits)
                }
                record(reg, Write, bits);
                return true;
            }
            Code::MSR_SR_SYSTEMMOVE | Code::MRS_RS_SYSTEMMOVE => return self.svcr(emit),
            Code::ESB_HI_HINTS => {
                record(SysReg::DISR_EL1, ConditionalWrite, None);
                record(SysReg::ISR_EL1, ConditionalWrite, Some((rules::SERROR, 1)));
                if matches!(el, None | Some(EL0 | EL1)) && self.feature(Feature::EL2) != Some(false)
                {
                    record(SysReg::VSESR_EL2, ConditionalRead, Some((0, 25)));
                    record(SysReg::VDISR_EL2, ConditionalWrite, None);
                    record(SysReg::HCR_EL2, ConditionalWrite, Some((rules::VSE, 1)));
                }
                if el != Some(EL3) && self.feature(Feature::E3DSE) != Some(false) {
                    record(SysReg::VSESR_EL3, ConditionalRead, Some((0, 25)));
                    record(SysReg::VDISR_EL3, ConditionalWrite, None);
                    record(SysReg::SCR_EL3, ConditionalWrite, Some((rules::DSE, 1)));
                }
                return true;
            }
            Code::DCPS1_DC_EXCEPTION | Code::DCPS2_DC_EXCEPTION | Code::DCPS3_DC_EXCEPTION => true,
            Code::HLT_EX_EXCEPTION
            | Code::DRPS_64E_BRANCH_REG
            | Code::ERET_64E_BRANCH_REG
            | Code::ERETAA_64E_BRANCH_REG
            | Code::ERETAB_64E_BRANCH_REG
            | Code::TEXIT_TE_BRANCH_REG => false,
            _ if rules::fault(code) => {
                self.exception_entry(levels, emit);
                return true;
            }
            _ => return false,
        };
        let levels = if debug {
            self.debug_levels()
        } else {
            el.map_or(levels, |level| 1 << level as u8)
        };
        if levels == 0 {
            return true;
        }
        if debug || matches!(code, Code::HLT_EX_EXCEPTION | Code::DRPS_64E_BRANCH_REG) {
            record(SysReg::DLR_EL0, Write, None);
            record(SysReg::DSPSR_EL0, Write, None);
            if code == Code::HLT_EX_EXCEPTION {
                return false;
            }
        }
        let low = (levels & 0b1110).trailing_zeros() as usize;
        record(SysReg::CURRENTEL, Write, Some((2, 2)));
        record(SysReg::SPSEL, Write, rules::source(SysReg::SPSEL));
        let index = if debug {
            self.feature(Feature::S1POE2)
        } else {
            Some(false)
        };
        for level in low..=3 {
            if levels & (1 << level) == 0 {
                continue;
            }
            let [link, saved, syndrome, current, previous, ..] = rules::BANKS[level - 1];
            let definite = levels.is_power_of_two();
            let read = if definite { Read } else { ConditionalRead };
            let write = if definite { Write } else { ConditionalWrite };
            if debug {
                for reg in [link, saved, syndrome] {
                    record(reg, write, None);
                }
                if index != Some(false) {
                    let sure = index == Some(true) && definite;
                    record(current, if sure { Read } else { ConditionalRead }, None);
                    record(previous, if sure { Write } else { ConditionalWrite }, None);
                    record(current, ConditionalWrite, None);
                }
            } else {
                record(saved, read, None);
                if code != Code::DRPS_64E_BRANCH_REG {
                    record(link, read, None);
                }
                if code == Code::TEXIT_TE_BRANCH_REG {
                    record(previous, read, None);
                    record(current, write, None);
                }
            }
        }
        if debug {
            for (feature, reg) in [
                (Feature::UAO, SysReg::UAO),
                (Feature::MTE, SysReg::TCO),
                (Feature::PAN, SysReg::PAN),
            ] {
                if feature == Feature::PAN
                    && (low == 3 || low == 2 && self.env.el2_host == Some(false))
                {
                    continue;
                }
                match self.feature(feature) {
                    Some(false) => (),
                    Some(true) if feature != Feature::PAN => record(reg, Write, rules::source(reg)),
                    _ => record(reg, ConditionalWrite, rules::source(reg)),
                }
            }
            return true;
        }
        record(SysReg::DAIF, Write, rules::source(SysReg::DAIF));
        false
    }

    fn svcr(&self, emit: &mut dyn FnMut(RegisterAccess)) -> bool {
        let inst = self.instruction;
        let lengths = VectorLengths::current(self.env.vl_bytes);
        let svcr = Storage::System(SysReg::SVCR);
        let (fields, value) = match inst.code() {
            Code::MSR_SI_PSTATE => {
                let fields = match inst.operand(0) {
                    Some(Operand::Pstate(PstateField::Svcrsm)) => 1,
                    Some(Operand::Pstate(PstateField::Svcrza)) => 2,
                    Some(Operand::Pstate(PstateField::Svcrsmza)) => 3,
                    _ => return false,
                };
                (
                    fields,
                    Some(if inst.fields & (1 << 8) != 0 { 3 } else { 0 }),
                )
            }
            Code::MSR_SR_SYSTEMMOVE | Code::MRS_RS_SYSTEMMOVE => {
                let write = inst.code() == Code::MSR_SR_SYSTEMMOVE;
                if SysReg::decode((inst.fields >> 5) as u16 | 0x8000, write) != SysReg::SVCR {
                    return false;
                }
                let r = Register {
                    class: RegisterClass::X,
                    number: inst.fields as u8 & 31,
                };
                if let Some(reg) = r.root() {
                    emit(RegisterAccess {
                        storage: Storage::Register(reg),
                        access: if write { Access::Read } else { Access::Write },
                        bits: write.then(|| Selection::Fixed(interval((0, 2)))),
                        lengths,
                    });
                }
                let value = if !write {
                    None
                } else if r.root().is_none() {
                    Some(0)
                } else if self.env.streaming.is_some()
                    || self.env.za.is_some()
                    || self
                        .env
                        .svl_bytes
                        .is_some_and(|svl| lengths.iter().any(|vl| vl != svl))
                {
                    self.values.read(RegisterInput::Register(r))
                } else {
                    None
                };
                (if write { 3 } else { 0 }, value)
            }
            _ => return false,
        };
        let bits = if fields == 0 { 3 } else { fields };
        Coverage::all(bits)
            .accesses(svcr, false, lengths)
            .map(Into::into)
            .for_each(&mut *emit);
        if fields == 0 {
            return true;
        }
        let changed = |old: Option<bool>, bit: u32| {
            old.zip(value)
                .map(|(old, new)| old != (new & (1 << bit) != 0))
        };
        for bit in 0..2 {
            if fields & (1 << bit) == 0 {
                continue;
            }
            let mut present = None;
            for (lengths, change) in lengths.groups(|vl| {
                let old = if bit == 1 {
                    self.env.za
                } else if self.env.svl_bytes.is_some_and(|svl| vl != svl) {
                    Some(false)
                } else {
                    self.env.streaming
                };
                changed(old, bit)
            }) {
                if change == Some(false) {
                    continue;
                }
                let write = |storage, change| RegisterAccess {
                    storage,
                    access: if change == Some(true) {
                        Access::Write
                    } else {
                        Access::ConditionalWrite
                    },
                    bits: None,
                    lengths,
                };
                emit(RegisterAccess {
                    bits: Some(Selection::Fixed(interval((bit, 1)))),
                    ..write(svcr, change)
                });
                let (feature, resource) = if bit == 0 {
                    for class in [RegisterClass::Z, RegisterClass::P] {
                        for number in 0..class.count() {
                            emit(write(Storage::Register(Register { class, number }), change));
                        }
                    }
                    emit(write(Storage::Ffr, change));
                    emit(write(Storage::System(SysReg::FPSR), change));
                    (Feature::FPMR, Storage::System(SysReg::FPMR))
                } else {
                    emit(write(Storage::Za, change));
                    (Feature::SME2, Storage::Zt0)
                };
                match *present.get_or_insert_with(|| self.feature(feature)) {
                    Some(false) => (),
                    Some(true) => emit(write(resource, change)),
                    None => emit(write(resource, None)),
                }
            }
        }
        true
    }
}

impl Transfer {
    fn new(word: u32, (argument, access): (Argument, Access), lengths: VectorLengths) -> Self {
        let first = if matches!(argument, Argument::Link) {
            30
        } else {
            word as u8 & 31
        };
        Self {
            first,
            lengths,
            count: if matches!(argument, Argument::Pair) {
                2
            } else {
                1
            },
            access,
            source: None,
            system: None,
            offset: None,
        }
    }

    pub(super) fn nested(&self) -> Option<(u16, u16, bool)> {
        let load = matches!(self.access, Access::Write | Access::ConditionalWrite);
        Some((self.offset?, 8 * u16::from(self.count), load))
    }

    pub(super) fn registers(self) -> impl Iterator<Item = RegisterAccess<Runs>> {
        let start = self.first;
        (start..(start + self.count).min(31))
            .map(move |number| RegisterAccess {
                lengths: self.lengths,
                storage: Storage::Register(Register {
                    class: RegisterClass::X,
                    number,
                }),
                access: self.access,
                bits: self.source,
            })
            .chain(self.system)
    }
}

impl<V, C: ?Sized> Effects<'_, V, C> {
    fn role(&self, id: u8) -> Option<(Argument, Access)> {
        PLANS[usize::from(id)][self.env.el.map_or(0, |el| el as usize + 1)]
    }

    fn operation(&self, emit: &mut dyn FnMut(RegisterAccess)) {
        let inst = self.instruction;
        let op = SysOp::read(inst.fields);
        let role = if let Some(&id) = rules::OPERATIONS.get(usize::from(op.0)) {
            let gcs = super::gcs::Gcs::system(op);
            if gcs.is_some_and(|g| !g.registers(self.env, emit)) {
                return;
            }
            let Some((arg, mut access)) = self.role(id) else {
                return;
            };
            if gcs.is_some() && self.env.gcs == Some(true) {
                access = match access {
                    Access::ConditionalRead => Access::Read,
                    Access::ConditionalWrite => Access::Write,
                    other => other,
                };
            }
            (arg, access)
        } else {
            let (mask, value) = rules::PRIVATE_OPERATION;
            if ((inst.fields >> 5) as u16) & mask != value {
                return;
            }
            match inst.code {
                Code::SYSL_RC_SYSTEMINSTRS => (Argument::Single, Access::Write),
                Code::SYSP_CR_SYSPAIRINSTRS => (Argument::Pair, Access::ConditionalRead),
                _ => (Argument::Single, Access::ConditionalRead),
            }
        };
        Transfer::new(inst.fields, role, VectorLengths::current(self.env.vl_bytes))
            .registers()
            .map(Into::into)
            .for_each(emit);
    }

    pub(super) fn transfer(&self) -> Option<Transfer> {
        let env = self.env;
        let lengths = VectorLengths::current(env.vl_bytes);
        let word = self.instruction.fields;
        let code = self.instruction.code;
        let (write, pair) = match code {
            Code::MRS_RS_SYSTEMMOVE => (false, false),
            Code::MSR_SR_SYSTEMMOVE => (true, false),
            Code::MRRS_RS_SYSTEMMOVEPR => (false, true),
            Code::MSRR_SR_SYSTEMMOVEPR => (true, true),
            _ => return None,
        };
        let raw = (word >> 5) as u16 | 0x8000;
        let selector = SysReg::decode(raw, write);
        if selector == SysReg::SP_EL0 && env.spsel == Some(false) {
            return None;
        }
        let role = if let Some(one) = rules::MOVES.get(usize::from(selector.0)) {
            let plan = if pair { rules::pair(selector)? } else { *one };
            self.role(plan[usize::from(write)])?
        } else {
            let (mask, value) = rules::PRIVATE_REGISTER;
            if raw & mask != value {
                return None;
            }
            (
                if pair {
                    Argument::Pair
                } else {
                    Argument::Single
                },
                if write { Access::Read } else { Access::Write },
            )
        };
        let mut transfer = Transfer::new(word, role, lengths);
        if write {
            transfer.source = rules::source(selector).map(interval);
        }
        // The flag projection already supplies the NZCV role with its individual bits.
        if selector == SysReg::NZCV {
            return Some(transfer);
        }
        let access = match transfer.access {
            Access::Read => Access::Write,
            Access::Write => Access::Read,
            Access::ConditionalRead => Access::ConditionalWrite,
            Access::ConditionalWrite => Access::ConditionalRead,
        };
        let binding = selector.binding(env, Some(write))?;
        transfer.system = Some(if let Binding::Memory(offset) = binding {
            transfer.offset = Some(offset);
            RegisterAccess {
                lengths,
                storage: Storage::System(SysReg::VNCR_EL2),
                access: Access::Read,
                bits: Some(interval(rules::BASE)),
            }
        } else {
            let bits = if let Some(field) = rules::source(selector) {
                Some(interval(field))
            } else if !pair && rules::pair(selector).is_some() {
                Some(interval((0, 64)))
            } else {
                None
            };
            RegisterAccess {
                storage: binding.storage(selector)?,
                lengths,
                access,
                bits,
            }
        });
        Some(transfer)
    }
}
