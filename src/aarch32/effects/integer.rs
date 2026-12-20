use super::super::{Access, Isa, Mode, Operand, Psr, Register, Shift, ShiftKind, Storage};
use super::{Effects, FlagEffects, RegisterAccess, RegisterInput, RegisterValues};

// Project the consumed result bits back through a barrel shift. Logical
// flag-setting operations also consume the last bit shifted out.
pub(super) fn source(kind: ShiftKind, n: u8, mask: u32, carry: bool) -> u32 {
    use ShiftKind::*;
    let n = u32::from(n);
    if n == 0 {
        return mask;
    }
    let last = u32::from(carry);
    match kind {
        Lsl => ((u64::from(mask) | u64::from(last) << 32) >> n.min(33)) as u32,
        Lsr => mask.checked_shl(n).unwrap_or(0) | last.checked_shl(n - 1).unwrap_or(0),
        Asr => {
            let sign = u32::from(mask.checked_shr(32u32.saturating_sub(n)).unwrap_or(0) != 0) << 31;
            mask.checked_shl(n).unwrap_or(0) | sign | last << (n - 1).min(31)
        }
        Ror => mask.rotate_left(n) | last << ((n - 1) & 31),
    }
}

#[derive(Default)]
pub(super) struct Core {
    reads: [u32; 16],
    used: u16,
    writes: u16,
}

impl Core {
    pub(super) fn read(&mut self, r: Register, bits: u32) {
        self.reads[r as usize] |= bits;
        self.used |= 1 << (r as u8);
    }

    pub(super) fn write(&mut self, r: Register) {
        self.writes |= 1 << (r as u8);
    }

    pub(super) fn possible(
        &self,
        r: Register,
        bits: u32,
        mode: Option<Mode>,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        RegisterAccess::mask(
            r.storage(mode),
            Access::ConditionalRead,
            bits & !self.reads[r as usize],
            emit,
        );
    }

    pub(super) fn emit(
        self,
        mode: Option<Mode>,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let mut all = self.used | self.writes;
        while all != 0 {
            let index = all.trailing_zeros() as usize;
            let storage = Register::ALL[index].storage(mode);
            RegisterAccess::mask(
                storage,
                RegisterAccess::direction(false, conditional),
                self.reads[index],
                emit,
            );
            if self.writes & (1 << index) != 0 {
                emit(RegisterAccess::word(storage, true, conditional));
            }
            all &= all - 1;
        }
    }
}

impl<V> Effects<'_, V> {
    pub(super) fn reg(&self, index: usize) -> Register {
        let Some(Operand::Register(r)) = self.instruction.operand(index) else {
            unreachable!()
        };
        r
    }

    pub(super) fn core(
        &self,
        index: usize,
        write: bool,
        conditional: bool,
        mask: u32,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        RegisterAccess::mask(
            self.reg(index).storage(self.env.mode),
            RegisterAccess::direction(write, conditional),
            mask,
            emit,
        );
    }

    pub(super) fn branch(
        &self,
        link: bool,
        relative: bool,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let mode = self.env.mode;
        let target = (!relative).then(|| self.reg(0));
        if let Some(r) = target {
            emit(RegisterAccess::word(r.storage(mode), false, conditional));
        }
        if target != Some(Register::PC) && (relative || link) {
            let first = u32::from(link && self.instruction.code.isa() == Isa::T32);
            emit(RegisterAccess::new(
                Storage::Register(Register::PC),
                RegisterAccess::direction(false, conditional),
                first,
                32 - first,
            ));
        }
        if link {
            emit(RegisterAccess::word(
                Register::LR.storage(mode),
                true,
                conditional,
            ));
        }
        emit(RegisterAccess::word(
            Storage::Register(Register::PC),
            true,
            conditional,
        ));
    }

    pub(super) fn bit_field(
        &self,
        insert: bool,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let Some(Operand::Bits(range)) = self.instruction.operands().next_back() else {
            unreachable!()
        };
        if !range.valid() {
            self.core(0, true, true, u32::MAX, emit);
            return;
        }
        let low = u32::MAX >> (31 - (range.msb - range.lsb));
        let field = low << range.lsb;
        if !insert || self.instruction.code.slots().len() == 3 {
            self.core(
                1,
                false,
                conditional,
                if insert { low } else { field },
                emit,
            );
        }
        self.core(
            0,
            true,
            conditional,
            if insert { field } else { u32::MAX },
            emit,
        );
    }
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn compare_branch(
        &self,
        nonzero: bool,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let r = self.reg(0);
        emit(RegisterAccess::word(
            r.storage(self.env.mode),
            false,
            conditional,
        ));
        let taken = self
            .values
            .read(RegisterInput::Register(r))
            .map(|v| (v != 0) == nonzero);
        if taken != Some(false) {
            self.branch(false, true, conditional || taken.is_none(), emit);
        }
    }

    pub(super) fn select_bytes(&self, conditional: bool, emit: &mut impl FnMut(RegisterAccess)) {
        if self.reg(1) == self.reg(2) {
            self.core(1, false, conditional, u32::MAX, emit);
        } else {
            let mut selected = [0u32; 2];
            let mut unknown = 0;
            for byte in 0..4 {
                let mask = 0xff << (byte * 8);
                match self.values.read(RegisterInput::Ge(byte)) {
                    Some(v) => selected[usize::from(v & 1 == 0)] |= mask,
                    None => unknown |= mask,
                }
            }
            for (index, mask) in selected.into_iter().enumerate() {
                self.core(index + 1, false, conditional, mask, emit);
                self.core(index + 1, false, true, unknown, emit);
            }
        }
        self.core(0, true, conditional, u32::MAX, emit);
    }

    pub(super) fn integer(
        &self,
        writes: u8,
        reads: &[u32],
        flags: FlagEffects,
        count: Option<u8>,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let inst = self.instruction;
        let mode = self.env.mode;
        let mut core = Core::default();
        let mut operands = inst.operands();
        let mut sources = operands.by_ref().filter_map(|op| match op {
            Operand::Register(r) => Some(r),
            _ => None,
        });
        let (&mask, earlier) = reads.split_last().unwrap();
        for (index, &bits) in earlier.iter().enumerate() {
            let r = sources.next().unwrap();
            if index < usize::from(writes) {
                core.write(r);
            }
            core.read(r, bits);
        }
        let last = sources.next().unwrap();
        if earlier.len() < usize::from(writes) {
            core.write(last);
        }
        let shift = match operands.next() {
            Some(Operand::Shift(s)) => Some(s),
            _ => None,
        };
        let carry = flags.written == FlagEffects::NZC;
        let mut optional = 0;
        let bits = match shift {
            None => mask,
            Some(Shift::Rrx) => (mask << 1) | u32::from(carry),
            Some(Shift::Immediate(k, n)) => source(k, n, mask, carry),
            Some(Shift::Register(k, s)) => {
                core.read(s, 0xff);
                // The flags query already needed this count to resolve the C write.
                let n = if inst.code.shift_count(inst.fields).is_some() && flags.written != 0 {
                    count
                } else if k == ShiftKind::Ror || core.reads[last as usize] == u32::MAX {
                    None
                } else {
                    self.values
                        .read(RegisterInput::Register(s))
                        .map(|v| v as u8)
                };
                if let Some(n) = n {
                    source(k, n, mask, carry)
                } else {
                    optional = mask;
                    match k {
                        ShiftKind::Asr => 1 << 31,
                        ShiftKind::Ror => mask,
                        _ => 0,
                    }
                }
            }
        };
        let mut conditional = conditional;
        if let super::Original::Source(other) = self.original {
            core.read(other, bits);
            conditional = true;
        }
        core.read(last, bits);
        core.possible(last, optional, mode, emit);
        if flags.written == FlagEffects::APSR
            && let Some(status) = Psr::SPSR.storage(mode)
        {
            emit(RegisterAccess::word(status, false, conditional));
        }
        core.emit(mode, conditional, emit);
    }
}
