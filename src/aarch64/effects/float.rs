use super::generated::registers;
use super::generated::registers::fp::*;
use super::predicate::{MIN_PL, Predicate};
use super::ranges::{Access, Coverage, Extension, RegisterAccess, Selection, VectorLengths, fixed};
use super::{Effects, Register, RegisterInput, RegisterValues, Storage, SysReg, generated};
use crate::aarch64::{Operand, Predication, RegList, RegOperand, RegisterClass, Runs};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::aarch64) enum Product {
    Integer,
    Half,
    Float,
    Dot,
    BfloatDot,
    Fp8,
    Scaled(u32),
    ScaledArray,
}

impl Product {
    fn formats(self) -> [u64; 2] {
        match self {
            Self::Fp8 => [F8S1, F8S2],
            Self::Scaled(_) => [0, F8S2],
            Self::ScaledArray => [F8S1, 0],
            _ => [0, 0],
        }
    }

    pub(super) fn sources(self, values: &impl RegisterValues) -> [Option<bool>; 2] {
        self.formats()
            .map(|field| format_known(values, field).then_some(true))
    }
}

fn mode_bit(values: &impl RegisterValues, bit: u32) -> Option<bool> {
    values
        .read(RegisterInput::System {
            register: SysReg::FPMR,
            bit,
        })
        .map(|v| v & 1 != 0)
}

// FPMR reserved formats permit both a defined interpretation and a data-independent
// result. Only 00x rules out the latter (Arm ARM K1.2.19, FPMR).
fn format_known(values: &impl RegisterValues, field: u64) -> bool {
    field == 0
        || (1..3)
            .rev()
            .all(|i| mode_bit(values, field.trailing_zeros() + i) == Some(false))
}

pub(super) fn optional_fields(inst: &crate::aarch64::Instruction, action: &Extension) -> u32 {
    match action {
        Extension::Predicate(super::predicate::Action::Trig) => return AH,
        Extension::Float(_) | Extension::Matrix(_) => (),
        _ => return 0,
    }
    let op = registers::floating(inst);
    let kind = match op.as_ref().map(|op| &op.inputs) {
        Some(Inputs::Multiply(_, kind)) => *kind,
        _ => registers::product(inst.code()),
    };
    let mut bits = match kind {
        Product::Integer => 0,
        Product::BfloatDot => EBF | AH | FIZ,
        Product::Half => AH | FZ16,
        Product::Dot => AH | FZ16 | FIZ,
        Product::Float => AH | FIZ,
        Product::Fp8 | Product::Scaled(_) | Product::ScaledArray => AH,
    };
    if let Some(op) = op {
        bits |= op.control.read | op.control.conditional | op.identity;
    }
    if matches!(action, Extension::Float(Some(_))) {
        bits |= 1 << generated::NEP;
    }
    bits
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn product_controls(
        &self,
        kind: Product,
        half: bool,
        active: Option<bool>,
        lengths: VectorLengths,
        absent: u32,
        mut emit: impl FnMut(RegisterAccess),
    ) {
        use Product::*;
        if active == Some(false) || kind == Integer {
            return;
        }
        let regular = ROUNDING | FIZ | FZ;
        let mut extra = 0;
        let mut scale = 0;
        let control = AH
            | match kind {
                Half => ROUNDING | FZ16,
                Float => regular,
                Dot => regular | FZ16,
                BfloatDot => {
                    let extended = self.control_bit(EBF.trailing_zeros());
                    if extended.is_none() {
                        extra = regular;
                    }
                    EBF | if extended == Some(true) { regular } else { 0 }
                }
                Fp8 => {
                    scale = if half {
                        (LSCALE & (15 << LSCALE.trailing_zeros())) | OSM
                    } else {
                        LSCALE
                    };
                    0
                }
                Scaled(_) | ScaledArray => {
                    scale = OSM;
                    0
                }
                Integer => unreachable!(),
            };
        let [left, right] = kind.formats();
        for (reg, read, conditional) in [
            (
                SysReg::FPCR,
                u64::from(control & !absent),
                u64::from(extra & !absent),
            ),
            (SysReg::FPMR, left | right, scale),
        ] {
            let coverage = Coverage::all(read.into())
                .together(Coverage::all(conditional.into()).when(None))
                .when(active);
            coverage
                .accesses(Storage::System(reg), false, lengths)
                .map(Into::into)
                .for_each(&mut emit);
        }
    }
}

pub(in crate::aarch64) struct Merge {
    pub shift: u8,
    pub accumulator: bool,
    pub sign: Sign,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::aarch64) enum Sign {
    Full,
    Magnitude,
    Absolute,
}

impl Sign {
    fn element(self, width: u32, value: impl FnOnce() -> Option<bool>) -> Coverage {
        let sign = match self {
            Self::Full => Some(true),
            Self::Magnitude => Some(false),
            Self::Absolute => value(),
        };
        Coverage::range(0, width - 1).together(Coverage::range(width - 1, 1).when(sign))
    }
}

#[derive(Clone, Copy)]
struct FpPaths {
    lengths: VectorLengths,
    enabled: VectorLengths,
    restricted: VectorLengths,
}

impl FpPaths {
    fn uniform(self) -> bool {
        self.enabled.0 == 0 || self.restricted.0 == 0 || self.enabled == self.restricted
    }

    fn active(self, bit: u8) -> Option<bool> {
        match (self.enabled.0 & bit != 0, self.restricted.0 & bit != 0) {
            (true, true) => None,
            (enabled, _) => Some(enabled),
        }
    }
}

fn scalar_range(r: RegOperand) -> (u32, u32) {
    use RegisterClass::*;
    let width = match r.register.class() {
        B => 8,
        H => 16,
        S | W => 32,
        D | X => 64,
        V => 8 * u32::from(r.arrangement().unwrap().element_bytes()),
        _ => unreachable!(),
    };
    (u32::from(r.index().unwrap_or(0)) * width, width)
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn element_copy(&self) -> Option<impl Iterator<Item = RegisterAccess<Runs>>> {
        let inst = self.instruction;
        let Operand::Register(dest) = inst.operand(0)? else {
            unreachable!()
        };
        let lengths = VectorLengths::current(self.env.vl_bytes);
        let (first, width) = scalar_range(dest);
        let destination = dest.register.storage(self.env);
        let retained = destination.filter(|_| dest.index().is_some());
        let source = match inst.operand(1)? {
            Operand::Register(r) => {
                let (start, size) = scalar_range(r);
                (
                    r.register.storage(self.env),
                    Coverage::range(start, size.min(width)),
                )
            }
            _ => (None, Coverage::default()),
        };
        let reads = [source, (retained, Coverage::outside(128, first, width))];
        let write = destination.map(|storage| RegisterAccess {
            storage,
            access: Access::Write,
            lengths,
            bits: None,
        });
        Some(fixed(reads, false, lengths).chain(write))
    }

    fn fp_paths(&self) -> Option<FpPaths> {
        let paths = self.paths();
        let vl = VectorLengths::current(self.env.vl_bytes);
        let streaming = vl.0 & VectorLengths::current(self.env.svl_bytes).0;
        let enabled = if paths.normal {
            vl.0
        } else if paths.full {
            streaming
        } else {
            0
        };
        let restricted = if paths.restricted { streaming } else { 0 };
        (enabled | restricted != 0).then_some(FpPaths {
            lengths: VectorLengths(enabled | restricted),
            enabled: VectorLengths(enabled),
            restricted: VectorLengths(restricted),
        })
    }

    fn control_bit(&self, bit: u32) -> Option<bool> {
        self.values
            .read(RegisterInput::System {
                register: SysReg::FPCR,
                bit,
            })
            .map(|v| v & 1 != 0)
    }

    fn nan_sign(
        &self,
        register: Register,
        index: u32,
        width: u32,
        ah: Option<bool>,
    ) -> Option<bool> {
        if ah == Some(false) {
            return Some(false);
        }
        let raw = self.values.read(RegisterInput::VectorElement {
            register,
            index: index as usize,
            bytes: (width / 8) as u8,
        })?;
        let infinity = match width {
            16 => 0x7c00,
            32 => 0x7f80_0000,
            64 => 0x7ff0_0000_0000_0000,
            _ => unreachable!(),
        };
        if raw & ((1u64 << (width - 1)) - 1) > infinity {
            ah
        } else {
            Some(false)
        }
    }

    pub(super) fn scalar_float(
        &self,
        rule: &Merge,
    ) -> Option<impl Iterator<Item = RegisterAccess<Runs>>> {
        let inst = self.instruction;
        let paths = self.fp_paths()?;
        let lengths = paths.lengths;
        let mut operands = inst.operands();
        let Operand::Register(dest) = operands.next()? else {
            unreachable!()
        };
        let destination = dest.register.storage(self.env)?;
        let source = Storage::Register(Register {
            class: RegisterClass::Z,
            number: (inst.fields >> rule.shift) as u8 & 31,
        });
        let width = scalar_range(dest).1;
        let mut terms = [(None, Coverage::default()); 3];
        let mut merged = if rule.accumulator {
            Coverage::range(0, width)
        } else {
            Coverage::default()
        };
        for (term, operand) in terms.iter_mut().zip(operands) {
            if let Operand::Register(r) = operand
                && let Some(storage) = r.register.storage(self.env)
            {
                let (first, size) = scalar_range(r);
                let bits = rule
                    .sign
                    .element(size, || {
                        self.nan_sign(
                            r.register.root().unwrap(),
                            0,
                            size,
                            self.control_bit(AH.trailing_zeros()),
                        )
                    })
                    .shifted(first);
                if storage == source {
                    merged = merged.together(bits);
                } else {
                    *term = (Some(storage), bits);
                }
            }
        }
        let high = Coverage::range(width, 128 - width);
        let nep = if paths.enabled.0 != 0 && merged.together(high) != merged {
            self.control_bit(generated::NEP)
        } else {
            Some(false)
        };
        let reads = lengths
            .group_bits(move |bit| {
                let merge = match (nep, paths.active(bit)) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), enabled) => enabled,
                    _ => None,
                };
                merged.together(high.when(merge))
            })
            .flat_map(move |(ls, bits)| bits.accesses(source, false, ls));
        let result = RegisterAccess {
            storage: destination,
            access: Access::Write,
            lengths,
            bits: None,
        };
        Some(reads.chain(fixed(terms, false, lengths)).chain([result]))
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::aarch64) enum Rule {
    #[default]
    Fixed,
    Extremum,
    Number,
    Add,
    Arithmetic,
    Estimate,
    Reciprocal,
    Convert,
    FromHalf,
    ToHalf,
    ToBfloat,
    BfloatProduct,
    Compare,
    CompareTotal,
    CompareMagnitude,
    ToFixed,
    FromFixed {
        rounds_to_normal: bool,
    },
    Round,
}

#[derive(Clone, Copy, Default)]
pub(in crate::aarch64) struct Controls {
    pub kind: Rule,
    pub read: u32,
    pub conditional: u32,
    pub status: u32,
}

impl Controls {
    pub(in crate::aarch64) fn from_fixed(
        inst: &crate::aarch64::Instruction,
        significant: u32,
        bytes: u32,
    ) -> Self {
        let precision = match bytes {
            2 => 11,
            4 => 24,
            8 => 53,
            _ => unreachable!(),
        };
        if significant <= precision
            || matches!(inst.operand(1),Some(Operand::Register(r)) if r.register.root().is_none())
        {
            return Self::default();
        }
        let mut c = Self {
            kind: Rule::Fixed,
            read: ROUNDING,
            conditional: IXE,
            status: IXC,
        };
        if bytes == 2 {
            let frac = match inst.operand(2) {
                Some(Operand::Immediate(n)) => n as u32,
                _ => 0,
            };
            if significant >= 16 + frac {
                c.conditional |= OFE;
                c.status |= OFC;
            }
            if frac > 14 {
                // Just below the smallest normal, unbounded binary16 spacing is 2^-25.
                c.kind = Rule::FromFixed {
                    rounds_to_normal: frac > 25,
                };
                c.read |= FZ16;
                c.conditional |= AH | UFE;
                if frac > 24 {
                    c.status |= UFC;
                }
            }
        }
        c
    }

    fn refine<V: RegisterValues>(&mut self, e: &Effects<'_, V>, paths: FpPaths) -> u32 {
        use Rule::*;
        let get = |mask: u32| e.control_bit(mask.trailing_zeros());
        let traps = paths.enabled.0 != 0;
        let mut direct = 0;
        match self.kind {
            Estimate | Reciprocal => {
                let alt = get(AH);
                let half = self.read & FZ16 != 0;
                if alt != Some(true)
                    && (self.status & IDC != 0
                        || self.kind == Reciprocal
                        || self.conditional & UFE != 0)
                {
                    let flush = get(if half { FZ16 } else { FZ });
                    if !half && flush == Some(false) {
                        self.conditional &= !IDE;
                        self.status &= !IDC;
                    }
                    if self.kind == Reciprocal {
                        if flush != Some(false) {
                            direct |= UFC;
                        }
                        if flush == Some(true) || !half && get(FIZ) == Some(true) {
                            self.conditional &= !(ROUNDING | OFE | IXE);
                            self.status &= !(OFC | IXC);
                        }
                    } else if self.conditional & UFE != 0 && flush != Some(false) {
                        direct |= UFC;
                        if flush == Some(true) {
                            self.conditional &= !UFE;
                        }
                    }
                }
                // Alternative estimates force input flushing and rounding, and suppress exceptions.
                if alt != Some(false) {
                    let standard = self.read & (FZ | FIZ | ROUNDING);
                    self.read &= !standard;
                    if alt.is_none() {
                        self.conditional |= standard;
                    } else {
                        self.conditional &= DN;
                        self.status = 0;
                    }
                }
            }
            FromFixed { rounds_to_normal } => match get(FZ16) {
                Some(true) => {
                    self.conditional &= !UFE;
                    direct |= UFC;
                }
                Some(false) if !rounds_to_normal => self.conditional &= !AH,
                Some(false) => (),
                None => direct |= UFC,
            },
            Compare | ToFixed | Round => {
                if self.read & FZ16 != 0 {
                    // Every finite binary16 input is an integer multiple of 2^-24.
                    if self.kind == ToFixed
                        && matches!(e.instruction.operand(2),Some(Operand::Immediate(n)) if n>=24)
                    {
                        self.conditional &= !IXE;
                        self.status &= !IXC;
                    }
                    if self.conditional & AH != 0 && get(DN) == Some(false) {
                        self.conditional &= !AH;
                    }
                } else {
                    let alt = get(AH);
                    if alt != Some(false) {
                        self.read &= !FZ;
                        if alt.is_none() {
                            self.conditional |= FZ;
                        }
                    }
                    let denormal = alt != Some(true) && get(FZ) != Some(false)
                        || self.kind == Compare && alt != Some(false) && get(FIZ) != Some(true);
                    if !denormal {
                        self.conditional &= !IDE;
                        self.status &= !IDC;
                    }
                }
            }
            ToBfloat | BfloatProduct => {
                let alt = get(AH);
                if alt != Some(false) {
                    self.read &= !(FZ | FIZ | ROUNDING);
                    if alt == Some(true) {
                        self.conditional = DN;
                        self.status = 0;
                    } else {
                        self.conditional |= FZ | FIZ | ROUNDING;
                    }
                }
                if alt != Some(true) {
                    let flush = get(FZ);
                    if flush == Some(false) {
                        self.conditional &= !IDE;
                        self.status &= !IDC;
                    }
                    if self.kind == BfloatProduct && flush != Some(false) {
                        direct |= UFC;
                    }
                    if flush == Some(true) || self.kind == ToBfloat && get(FIZ) == Some(true) {
                        self.conditional &= !UFE;
                        self.status &= !UFC;
                    }
                }
            }
            FromHalf => {
                // With AHP set, all half inputs are finite and widen exactly.
                if self.read & AHP != 0 && get(AHP) == Some(true) {
                    self.read = AHP;
                    self.conditional = 0;
                    self.status = 0;
                } else {
                    self.read &= !AH;
                    if get(DN) != Some(false) {
                        self.conditional |= AH;
                    }
                }
            }
            Fixed | CompareTotal | CompareMagnitude => (),
            _ if self.read & FZ16 != 0 && self.read & FZ == 0 => {
                if self.kind == Extremum && get(AH) == Some(true) {
                    self.conditional &= !DN;
                }
                if matches!(self.kind, Add | Arithmetic) || traps {
                    let flush = get(FZ16);
                    if flush == Some(true) {
                        self.conditional &= !UFE;
                    }
                    if matches!(self.kind, Add | Arithmetic) && flush != Some(false) {
                        direct |= UFC;
                    }
                }
            }
            Extremum | Number | Add | Arithmetic | Convert | ToHalf => {
                if self.kind == ToHalf && self.read & AHP != 0 && get(AHP) == Some(true) {
                    self.conditional &= !(OFE | DN);
                    self.status &= !OFC;
                }
                let alt = get(AH);
                if self.kind == Extremum {
                    // Alternative Max/Min uses the second NaN operand and disables output flushing.
                    if alt != Some(false) {
                        self.read &= !FZ;
                        if alt.is_none() {
                            self.conditional |= FZ;
                        }
                    }
                    if alt == Some(true) {
                        self.conditional &= !DN;
                    }
                }
                let rounded = matches!(self.kind, Add | Arithmetic)
                    || self.kind == Convert && self.status & UFC != 0;
                let flush = if alt != Some(true) || self.kind == Number || rounded {
                    get(FZ)
                } else {
                    None
                };
                let numeric = self.kind == Number && alt != Some(false) && flush != Some(false);
                let input_flush = alt != Some(true) && flush != Some(false);
                let exact = traps
                    && (self.kind == Extremum && (alt != Some(false) || flush != Some(true))
                        || self.kind == Number && flush != Some(true));
                let fiz = if numeric || exact || !input_flush && alt != Some(false) {
                    get(FIZ)
                } else {
                    None
                };
                if !input_flush && (alt == Some(false) || fiz == Some(true)) {
                    self.conditional &= !IDE;
                    self.status &= !IDC;
                }
                if self.kind == Number {
                    if numeric && fiz != Some(true) {
                        direct |= UFC;
                    } else {
                        self.conditional &= !IXE;
                        self.status &= !IXC;
                    }
                } else if rounded && flush != Some(false) {
                    direct |= UFC;
                }
                if match self.kind {
                    Extremum | Number => !exact || fiz == Some(true),
                    Add | Arithmetic | Convert => flush == Some(true),
                    _ => false,
                } {
                    self.conditional &= !UFE;
                }
            }
        }
        // Same-format sums and selections cannot lose precision by underflow.
        // Only a flush writes UFC directly. Narrowing also has an inexact path.
        if matches!(self.kind, Add | Number) {
            self.status &= !UFC;
        }
        let mut suppressed = 0;
        if paths.enabled.0 & !paths.restricted.0 != 0 {
            let mut traps = self.conditional & TRAPS & ((self.status & !direct) << ENABLE);
            while traps != 0 {
                let bit = traps.isolate_lowest_one();
                if get(bit) == Some(true) {
                    suppressed |= bit >> ENABLE;
                }
                traps ^= bit;
            }
        }
        self.status |= direct;
        suppressed
    }

    fn effective(mut self, active: Option<bool>, merge: bool, suppressed: u32) -> Self {
        match active {
            Some(true) => {
                self.status &= !suppressed;
                if merge {
                    self.read |= 1 << generated::NEP;
                }
            }
            Some(false) => self.conditional &= !TRAPS,
            None if merge => self.conditional |= 1 << generated::NEP,
            None => (),
        }
        self
    }
}

#[derive(Clone, Copy)]
pub(in crate::aarch64) enum Multiplicands {
    Whole,
    Half(u32),
    Interleaved(u32),
}

pub(in crate::aarch64) enum Placement {
    Whole,
    Half(bool),
    Odd,
    Expand(u32),
}

pub(in crate::aarch64) enum Inputs {
    Fp8(u64, u64, Placement),
    Multiply(Multiplicands, Product),
    None,
    General,
    Simd,
    SimdAccumulate,
    Half(bool, bool),
    TopSource,
    TopDestination,
    Complex(bool),
    Serial,
    Accumulate,
    Matrix,
    Sources,
    TrigSign,
    Part(u32),
    Predicated,
    Vectors,
    Merge,
    Pairs,
    Reduction,
}

pub(in crate::aarch64) struct Floating {
    pub sign: Sign,
    pub inputs: Inputs,
    pub control: Controls,
    pub predicate: Option<u8>,
    pub step: u32,
    pub identity: u32,
    pub segments: bool,
}

impl Floating {
    fn fp8(
        &mut self,
        effects: &Effects<'_, impl RegisterValues>,
        lengths: VectorLengths,
        mut emit: impl FnMut(RegisterAccess),
    ) {
        let Inputs::Fp8(format, scale, ref placement) = self.inputs else {
            unreachable!()
        };
        let values = &effects.values;
        let valid = format_known(values, format);
        let narrow = format == F8D;
        let low = scale.trailing_zeros();
        let extra = scale | if narrow { OSC } else { 0 };
        Coverage::all(format.into())
            .together(Coverage::all(extra.into()).when(None))
            .accesses(Storage::System(SysReg::FPMR), false, lengths)
            .map(Into::into)
            .for_each(&mut emit);
        if !narrow && scale.count_ones() == 4 {
            // The smallest E4M3/E5M2 values are 2^-9 and 2^-16. Half's ulp
            // below the normal range is 2^-24, even at maximum downscaling.
            let e4 = valid && mode_bit(values, format.trailing_zeros()) == Some(true);
            let possible = |i| mode_bit(values, low + i) != Some(false);
            let high = possible(3);
            if e4 || !high || !(0..3).any(possible) {
                self.control.status &= !(UFC | IXC);
                self.control.conditional &= !IXE;
                if e4 && !high && !(possible(2) && possible(1)) {
                    self.control.conditional &= !UFE;
                }
            }
        }
        let mut ops = effects.instruction.operands();
        let dest = ops.next().unwrap().group();
        let scalable = dest.first.register.class() == RegisterClass::Z;
        let mut reads = [(None, Coverage::default()); 5];
        let old = match placement {
            Placement::Half(true) if narrow => Coverage::range(0, 64),
            Placement::Odd => Coverage::lanes(0, 8, 16, 128),
            _ => Coverage::default(),
        };
        reads[0] = (dest.first.register.storage(effects.env), old);
        for (slot, r) in reads[1..]
            .iter_mut()
            .zip(ops.map(Operand::group).flat_map(RegList::registers))
        {
            let data = match *placement {
                Placement::Half(top) if !narrow => Coverage::range(u32::from(top) * 64, 64),
                Placement::Expand(part) => Coverage::lanes(part * 8, part * 8 + 8, 16, 128),
                _ if scalable => Coverage::all(u128::MAX),
                _ => Coverage::range(0, super::simd::shape(r).1),
            };
            *slot = (
                r.register.storage(effects.env),
                data.when(valid.then_some(true)),
            );
        }
        for term in fixed(reads, false, lengths) {
            if scalable {
                super::simd::repeat(term, 0, &mut emit)
            } else {
                emit(term.into())
            }
        }
        for r in dest.registers() {
            emit(RegisterAccess {
                storage: Storage::Register(r.register.root().unwrap()),
                access: Access::Write,
                lengths,
                bits: None,
            });
        }
    }

    fn vectors(
        &self,
        effects: &Effects<'_, impl RegisterValues>,
        vl: Option<u32>,
        lengths: VectorLengths,
        mask: Option<&Predicate>,
        mut emit: impl FnMut(RegisterAccess),
    ) {
        use Access::*;
        if matches!(self.inputs, Inputs::None | Inputs::General) {
            return;
        }
        let mut ops = effects.instruction.operands();
        let dest = ops.next().unwrap().group();
        let role = |r: Register, access, bits, lengths| RegisterAccess {
            storage: Storage::Register(r.root().unwrap()),
            access,
            bits,
            lengths,
        };
        match self.inputs {
            Inputs::None | Inputs::General | Inputs::Fp8(..) => unreachable!(),
            Inputs::Multiply(layout, kind) => {
                let (width, total) = super::simd::shape(dest.first);
                let scalable = dest.first.register.class() == RegisterClass::Z;
                let total = if scalable { 128 } else { total };
                let mut terms = [(None, Coverage::default()); 3];
                terms[0] = (
                    dest.first.register.storage(effects.env),
                    Coverage::range(0, total),
                );
                for ((slot, o), format) in terms[1..].iter_mut().zip(ops).zip(kind.formats()) {
                    let r = o.group().first;
                    let unit = super::simd::shape(r).0;
                    let bits = if let Some(index) = r.index() {
                        let size = if matches!(layout, Multiplicands::Whole) {
                            width
                        } else {
                            unit
                        };
                        Coverage::range(u32::from(index) * size, size)
                    } else {
                        match layout {
                            Multiplicands::Whole => Coverage::range(0, total),
                            Multiplicands::Half(part) => {
                                Coverage::range(part * (total / 2), total / 2)
                            }
                            Multiplicands::Interleaved(part) => {
                                Coverage::lanes(part * unit, (part + 1) * unit, width, total)
                            }
                        }
                    };
                    let root = r.register.storage(effects.env);
                    let covered = root == dest.first.register.storage(effects.env)
                        && bits.together(Coverage::range(0, total)) == Coverage::range(0, total);
                    if !covered {
                        *slot = (
                            root,
                            bits.when(format_known(&effects.values, format).then_some(true)),
                        );
                    }
                }
                for term in fixed(terms, false, lengths) {
                    if scalable {
                        super::simd::repeat(term, 0, &mut emit)
                    } else {
                        emit(term.into())
                    }
                }
            }
            Inputs::Simd | Inputs::SimdAccumulate => {
                let mut reads = [(None, Coverage::default()); 3];
                if matches!(self.inputs, Inputs::SimdAccumulate) {
                    reads[2] = (
                        dest.first.register.storage(effects.env),
                        Coverage::range(0, super::simd::shape(dest.first).1),
                    );
                }
                for (term, o) in reads.iter_mut().zip(ops) {
                    let Operand::Register(r) = o else { continue };
                    let root = r.register.root().unwrap();
                    let (width, total) = super::simd::shape(r);
                    let bits = match self.sign {
                        Sign::Full => Coverage::range(0, total),
                        Sign::Magnitude => Coverage::lanes(0, width - 1, width, total),
                        Sign::Absolute => {
                            let ah = effects.control_bit(AH.trailing_zeros());
                            (0..total / width).fold(Coverage::default(), |all, lane| {
                                let element = self
                                    .sign
                                    .element(width, || effects.nan_sign(root, lane, width, ah));
                                all.together(element.shifted(lane * width))
                            })
                        }
                    };
                    *term = (
                        Some(Storage::Register(root)),
                        bits.shifted(u32::from(r.index().unwrap_or(0)) * width),
                    );
                }
                fixed(reads, false, lengths)
                    .map(Into::into)
                    .for_each(&mut emit);
            }
            Inputs::Serial | Inputs::Accumulate => {
                let pred = mask.unwrap();
                let p = ops.next().unwrap().group().first.register;
                emit(role(p, Read, Predicate::governing(vl, self.step), lengths));
                let d = dest.first.register.root().unwrap();
                let serial = matches!(self.inputs, Inputs::Serial);
                let width = self.step * 8;
                let mut seen = 0;
                if !serial {
                    emit(role(d, Read, None, lengths));
                    seen = 1u32 << d.number();
                } else {
                    emit(role(
                        d,
                        Read,
                        Some(Selection::Fixed(Runs {
                            first: 0,
                            size: width,
                            stride: 0,
                            count: 1,
                        })),
                        lengths,
                    ));
                }
                for o in ops {
                    let r = o.group().first.register;
                    let bit = 1u32 << r.number();
                    if seen & bit != 0 {
                        continue;
                    }
                    seen |= bit;
                    if serial && r == d {
                        pred.after_first().vector(r, vl, self.step, &mut emit);
                    } else {
                        pred.vector(r, vl, self.step, &mut emit);
                    }
                }
            }
            Inputs::Complex(multiply) => {
                let width = self.step * 8;
                let scalable = dest.first.register.class() == RegisterClass::Z;
                let d = dest.first.register.root().unwrap();
                let len = if scalable {
                    vl.unwrap_or(MIN_PL) * 8
                } else {
                    super::simd::shape(dest.first).1
                };
                if mask.is_some() {
                    let p = ops.next().unwrap().group().first.register;
                    emit(role(p, Read, Predicate::governing(vl, self.step), lengths));
                }
                let n = if multiply {
                    ops.next().unwrap().group().first.register.root().unwrap()
                } else {
                    d
                };
                let rhs = ops.next().unwrap().group().first;
                let m = rhs.register.root().unwrap();
                let Some(Operand::Immediate(angle)) = ops.next() else {
                    unreachable!()
                };
                let part = (angle as u32 / 90) & 1;
                let full = (!scalable).then_some(Selection::Fixed(Runs {
                    first: 0,
                    size: len,
                    stride: 0,
                    count: 1,
                }));
                emit(role(d, Read, full, lengths));
                for r in [n, m]
                    .into_iter()
                    .take(if n == m { 1 } else { 2 })
                    .filter(|&r| r != d)
                {
                    let chunks = |block| {
                        let mut bits = Coverage::default();
                        for j in (0..(128 / width).min(len / width)).step_by(2) {
                            for out in 0..2 {
                                let active = mask.map_or(Some(true), |p| {
                                    p.state(block * (128 / width) + j + out)
                                });
                                if r == n {
                                    bits = bits.together(
                                        Coverage::range((j + part) * width, width).when(active),
                                    );
                                }
                                if r == m {
                                    let base = rhs.index().map_or(j, |i| u32::from(i) * 2);
                                    let select = if multiply { out ^ part } else { 1 - out };
                                    bits = bits.together(
                                        Coverage::range((base + select) * width, width)
                                            .when(active),
                                    );
                                }
                            }
                        }
                        bits
                    };
                    for (access, run) in Coverage::sequence((0..len.div_ceil(128)).map(chunks)) {
                        emit(role(r, access, Some(Selection::Fixed(run)), lengths));
                    }
                    if scalable && vl.is_none() {
                        for (conditional, run) in chunks(1).runs() {
                            super::simd::repeat(
                                RegisterAccess {
                                    storage: Storage::Register(r),
                                    access: if conditional { ConditionalRead } else { Read },
                                    bits: Some(run),
                                    lengths: VectorLengths::above(MIN_PL),
                                },
                                128,
                                &mut emit,
                            );
                        }
                    }
                }
            }
            Inputs::Half(narrow, upper) => {
                let r = ops.next().unwrap().group().first;
                let first = if !narrow && upper { 64 } else { 0 };
                let data = Coverage::range(first, if narrow { 128 } else { 64 });
                let old = Coverage::range(0, if narrow && upper { 64 } else { 0 });
                fixed(
                    [
                        (r.register.storage(effects.env), data),
                        (dest.first.register.storage(effects.env), old),
                    ],
                    false,
                    lengths,
                )
                .map(Into::into)
                .for_each(&mut emit);
            }
            Inputs::TopSource | Inputs::TopDestination => {
                let p = ops.next().unwrap().group().first;
                let source = ops.next().unwrap().group().first.register;
                let d = dest.first.register;
                let pred = mask.unwrap();
                let merge = p.predication() == Some(Predication::Merge);
                let width = self.step * 8;
                let narrow = matches!(self.inputs, Inputs::TopDestination);
                emit(role(
                    p.register,
                    Read,
                    Predicate::governing(vl, self.step),
                    lengths,
                ));
                for r in [source, d]
                    .into_iter()
                    .take(if source == d { 1 } else { 2 })
                {
                    let low = Coverage::range(0, width / 2);
                    let high = Coverage::range(width / 2, width / 2);
                    let mut on = Coverage::default();
                    let mut off = Coverage::default();
                    if r == source {
                        on = if narrow { low.together(high) } else { high };
                    }
                    if r == d {
                        if narrow {
                            on = on.together(low);
                            off = low;
                        }
                        if merge {
                            off = low.together(high);
                        }
                    }
                    let chunks = |b| {
                        (0..128 / width).fold(Coverage::default(), |all, j| {
                            let data = match pred.state(b * (128 / width) + j) {
                                Some(true) => on,
                                Some(false) => off,
                                None => on.either(off),
                            };
                            all.together(data.shifted(j * width))
                        })
                    };
                    for (access, run) in
                        Coverage::sequence((0..vl.unwrap_or(MIN_PL) / 16).map(chunks))
                    {
                        emit(role(r, access, Some(Selection::Fixed(run)), lengths));
                    }
                    if vl.is_none() {
                        for (optional, run) in chunks(1).runs() {
                            super::simd::repeat(
                                RegisterAccess {
                                    storage: Storage::Register(r),
                                    access: if optional { ConditionalRead } else { Read },
                                    lengths: VectorLengths::above(MIN_PL),
                                    bits: Some(run),
                                },
                                128,
                                &mut emit,
                            );
                        }
                    }
                }
            }
            Inputs::TrigSign => {
                let a = ops.next().unwrap().group().first.register;
                let b = ops.next().unwrap().group().first.register;
                emit(role(a, Read, None, lengths));
                if b != a {
                    let width = self.step * 8;
                    for j in 0..vl.unwrap_or(MIN_PL) / 16 {
                        let mut bits = Coverage::default();
                        for lane in 0..128 / width {
                            let nan =
                                effects.nan_sign(a, j * (128 / width) + lane, width, Some(true));
                            bits = bits
                                .together(Coverage::range(lane * width, 1).when(nan.map(|v| !v)));
                        }
                        for (conditional, mut run) in bits.runs() {
                            run.first += j * 128;
                            emit(role(
                                b,
                                if conditional { ConditionalRead } else { Read },
                                Some(Selection::Fixed(run)),
                                lengths,
                            ));
                        }
                    }
                    if vl.is_none() {
                        emit(role(
                            b,
                            ConditionalRead,
                            Some(Selection::Elements {
                                first: 128,
                                size: 1,
                                stride: width,
                            }),
                            VectorLengths::above(MIN_PL),
                        ));
                    }
                }
            }
            Inputs::Part(part) => {
                let r = ops.next().unwrap().group().first.register;
                let size = self.step * 4;
                emit(role(
                    r,
                    Read,
                    Some(Selection::Elements {
                        first: part * size,
                        size,
                        stride: size * 2,
                    }),
                    lengths,
                ));
            }
            Inputs::Predicated => {
                let p = ops.next().unwrap().group().first;
                let pred = mask.unwrap();
                let width = self.step * 8;
                let merge = p.predication() == Some(Predication::Merge);
                let mut seen = None;
                let mut ah = None;
                emit(role(
                    p.register,
                    Read,
                    Predicate::governing(vl, self.step),
                    lengths,
                ));
                for operand in ops {
                    let Operand::Register(source) = operand else {
                        continue;
                    };
                    let r = source.register;
                    let size = u32::from(source.arrangement().unwrap().element_bytes()) * 8;
                    if seen == Some(r) {
                        continue;
                    }
                    seen = Some(r);
                    let tied = merge && dest.first.register == r;
                    let common = vl.unwrap_or(MIN_PL);
                    for block in 0..common / 16 {
                        let mut bits = Coverage::default();
                        for k in 0..128 / width {
                            let lane = block * (128 / width) + k;
                            let active = pred.state(lane);
                            let on = self.sign.element(size, || {
                                if active == Some(false) {
                                    return Some(false);
                                }
                                let alt = *ah.get_or_insert_with(|| {
                                    effects.control_bit(AH.trailing_zeros())
                                });
                                if tied && active.is_none() && alt.is_none() {
                                    return None;
                                }
                                effects.nan_sign(r, lane, width, alt)
                            });
                            let off = if tied {
                                Coverage::range(0, width)
                            } else {
                                Coverage::default()
                            };
                            let uses = match active {
                                Some(true) => on,
                                Some(false) => off,
                                None => on.either(off),
                            };
                            bits = bits.together(uses.shifted(k * width));
                        }
                        for (access, mut run) in bits.runs() {
                            run.first += 128 * block;
                            emit(role(
                                r,
                                if access { ConditionalRead } else { Read },
                                Some(Selection::Fixed(run)),
                                lengths,
                            ));
                        }
                    }
                    if vl.is_none() {
                        let longer = VectorLengths::above(MIN_PL);
                        let tail = |first, size| {
                            Some(Selection::Elements {
                                first: MIN_PL * 8 + first,
                                size,
                                stride: width,
                            })
                        };
                        if tied && (self.sign != Sign::Full || size < width) {
                            let low = size - u32::from(self.sign != Sign::Full);
                            emit(role(r, Read, tail(0, low), longer));
                            emit(role(r, ConditionalRead, tail(low, width - low), longer));
                        } else {
                            let sign = match self.sign {
                                Sign::Full => true,
                                Sign::Magnitude => false,
                                Sign::Absolute => {
                                    *ah.get_or_insert_with(|| {
                                        effects.control_bit(AH.trailing_zeros())
                                    }) != Some(false)
                                }
                            };
                            emit(role(
                                r,
                                if tied { Read } else { ConditionalRead },
                                tail(0, size - u32::from(!sign)),
                                longer,
                            ));
                        }
                    }
                }
                if merge && seen != Some(dest.first.register) {
                    pred.vector_bits(dest.first.register, vl, self.step, false, false, &mut emit);
                }
            }
            Inputs::Vectors | Inputs::Sources | Inputs::Matrix => {
                let mut seen = 0u32;
                let bits = (self.sign == Sign::Magnitude).then_some(Selection::Elements {
                    first: 0,
                    size: self.step * 8 - 1,
                    stride: self.step * 8,
                });
                for r in matches!(self.inputs, Inputs::Vectors | Inputs::Matrix)
                    .then_some(dest)
                    .into_iter()
                    .chain(
                        ops.filter(|o| matches!(o, Operand::List(_) | Operand::Register(_)))
                            .map(Operand::group),
                    )
                    .flat_map(|g| g.registers())
                {
                    let bit = 1 << r.register.number();
                    if seen & bit == 0 {
                        seen |= bit;
                        let source = r
                            .index()
                            .map(|index| Selection::SegmentLane {
                                index,
                                element: r.arrangement().unwrap(),
                            })
                            .or(bits);
                        emit(role(r.register, Read, source, lengths));
                    }
                }
            }
            Inputs::Merge | Inputs::Pairs | Inputs::Reduction => {
                let p = ops.next().unwrap().group().first.register;
                emit(role(p, Read, Predicate::governing(vl, self.step), lengths));
                let left = if matches!(self.inputs, Inputs::Reduction) {
                    ops.next().unwrap().group().first.register
                } else {
                    dest.first.register
                };
                let right = match ops.next() {
                    Some(Operand::Register(r)) => Some(r.register),
                    _ => None,
                };
                let tied = right == Some(left);
                let pred = mask.unwrap();
                for (is_left, r) in [(true, Some(left)), (false, right)] {
                    let Some(r) = r else { continue };
                    if tied && !is_left {
                        continue;
                    }
                    if tied || is_left && matches!(self.inputs, Inputs::Merge) {
                        emit(role(r, Read, None, lengths));
                        continue;
                    }
                    if matches!(self.inputs, Inputs::Pairs) {
                        pred.pair(r, vl, self.step, is_left, &mut emit);
                    } else {
                        pred.vector(r, vl, self.step, &mut emit);
                    }
                }
            }
        }
        for r in dest.registers() {
            emit(role(r.register, Write, None, lengths));
        }
    }

    fn controls(&self, vl: u32, mask: Option<&Predicate>) -> Controls {
        let Some(mask) = mask else {
            return self.control;
        };
        // Reducing a single segment returns its value or the inactive identity verbatim.
        if self.segments && vl == 16 {
            let mut input = Controls::default();
            match mask.inactive(vl, self.step) {
                Some(true) => input.read = self.identity,
                None => input.conditional = self.identity,
                Some(false) => (),
            }
            return input;
        }
        match mask.any(vl, self.step) {
            Some(true) => self.control,
            Some(false) => Controls {
                read: self.identity,
                ..Controls::default()
            },
            None => Controls {
                read: self.identity,
                conditional: (self.control.read | self.control.conditional) & !self.identity,
                status: self.control.status,
                ..self.control
            },
        }
    }
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn floating(&self, emit: &mut impl FnMut(RegisterAccess), absent: u32, merge: bool) {
        let Some(mut op) = registers::floating(self.instruction) else {
            return;
        };
        let Some(mut paths) = self.fp_paths() else {
            return;
        };
        if matches!(op.inputs, Inputs::Matrix) {
            paths.lengths.0 &= VectorLengths::above(4 * op.step - 1).0;
            if paths.lengths.0 == 0 {
                return;
            }
        }
        let vl = self.env.vl_bytes;
        let lengths = paths.lengths;
        let mask = op.predicate.map(|number| {
            Predicate::mask(
                &self.values,
                Register {
                    class: RegisterClass::P,
                    number,
                },
                vl.unwrap_or(MIN_PL),
                op.step,
                0,
            )
        });
        if matches!(op.inputs, Inputs::Fp8(..)) {
            op.fp8(self, lengths, &mut *emit);
        } else {
            op.vectors(self, vl, lengths, mask.as_ref(), &mut *emit);
        }
        if let Inputs::Multiply(_, kind) = op.inputs
            && kind != Product::Integer
        {
            let Some(Operand::Register(dest)) = self.instruction.operand(0) else {
                unreachable!()
            };
            self.product_controls(
                kind,
                super::simd::shape(dest).0 == 16,
                Some(true),
                lengths,
                absent,
                emit,
            );
            return;
        }
        let kind = op.control.kind;
        let compare = !merge
            && matches!(op.inputs, Inputs::None)
            && matches!(
                kind,
                Rule::Compare | Rule::CompareTotal | Rule::CompareMagnitude
            );
        let taken = if compare && let Some(condition) = self.instruction.condition() {
            super::input::condition(&self.values, condition)
        } else {
            Some(true)
        };
        if taken == Some(false) {
            return;
        }
        let executes = mask.as_ref().is_none_or(|m| {
            vl.is_none()
                || !(op.segments && vl == Some(16)) && m.any(vl.unwrap(), op.step) != Some(false)
        });
        let suppressed = if executes {
            op.control.refine(self, paths)
        } else {
            0
        };
        if taken.is_none() {
            op.control.conditional |= op.control.read;
            op.control.read = 0;
        }
        let current = op.controls(vl.unwrap_or(MIN_PL), mask.as_ref());
        // With unknown VL only the common prefix is sampled. Longer vectors
        // all have an unknown suffix and more than one 128-bit segment.
        let split = vl.is_none() && mask.is_some();
        let longer = if split {
            op.controls(registers::LENGTHS[1], mask.as_ref())
        } else {
            current
        };
        let mut write = None;
        if compare || matches!(op.inputs, Inputs::General) {
            let mut inputs = [(None, Coverage::default()); 2];
            let mut operands = self.instruction.operands();
            if !compare && let Some(Operand::Register(dest)) = operands.next() {
                write = dest
                    .register
                    .storage(self.env)
                    .map(|storage| RegisterAccess {
                        storage,
                        access: Access::Write,
                        bits: None,
                        lengths,
                    });
            }
            for (slot, o) in inputs.iter_mut().zip(operands) {
                if let Operand::Register(r) = o {
                    *slot = (
                        r.register.storage(self.env),
                        Coverage::range(0, op.step * 8 - u32::from(kind == Rule::CompareMagnitude))
                            .when(taken),
                    );
                }
            }
            fixed(inputs, false, lengths)
                .map(Into::into)
                .for_each(&mut *emit);
        }
        let effective = |bit| {
            let c = if bit == 1 { current } else { longer };
            c.effective(paths.active(bit), merge, suppressed)
        };
        let common = (!split && paths.uniform()).then(|| effective(lengths.0.isolate_lowest_one()));
        for (r, access) in [
            (SysReg::FPCR, Access::Read),
            (SysReg::FPCR, Access::ConditionalRead),
            (SysReg::FPSR, Access::ConditionalWrite),
        ] {
            let bits = |c: Controls| match access {
                Access::Read => c.read & !absent,
                Access::ConditionalRead => c.conditional & !absent,
                _ => c.status,
            };
            let mut send = |(lengths, bits): (VectorLengths, u32)| {
                for bits in Runs::from_mask(bits.into()) {
                    emit(RegisterAccess {
                        storage: Storage::System(r),
                        access,
                        lengths,
                        bits: Some(Selection::Fixed(bits)),
                    });
                }
            };
            if let Some(c) = common {
                send((lengths, bits(c)));
            } else {
                lengths
                    .group_bits(|bit| bits(effective(bit)))
                    .for_each(send);
            }
        }
        if let Some(dest) = write {
            emit(dest);
        }
    }
}
