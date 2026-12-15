use super::generated::registers;
use super::generated::registers::fp::*;
use super::predicate::{MIN_PL, Predicate};
use super::ranges::{Access, Coverage, RegisterAccess, Selection, VectorLengths, fixed};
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

pub(super) fn optional_fields(inst: &crate::aarch64::Instruction) -> u32 {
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
    if registers::merge(inst.code()).is_some() {
        bits |= 1 << generated::NEP;
    }
    if matches!(
        registers::predicate(inst.code()),
        Some(super::predicate::Action::Trig)
    ) {
        bits |= AH;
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
    fn active(self, vl: u32) -> Option<bool> {
        match (self.enabled.contains(vl), self.restricted.contains(vl)) {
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
        if !registers::element_copy(inst.code()) {
            return None;
        }
        let Operand::Register(dest) = inst.operand(0)? else {
            unreachable!()
        };
        let lengths = VectorLengths::current(self.mode.vl_bytes);
        let (first, width) = scalar_range(dest);
        let destination = dest.register.storage(self.mode);
        let retained = destination.filter(|_| dest.index().is_some());
        let source = match inst.operand(1)? {
            Operand::Register(r) => {
                let (start, size) = scalar_range(r);
                (
                    r.register.storage(self.mode),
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
        let vl = VectorLengths::current(self.mode.vl_bytes);
        let streaming = vl.0 & VectorLengths::current(self.mode.svl_bytes).0;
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

    pub(super) fn scalar_float(&self) -> Option<impl Iterator<Item = RegisterAccess<Runs>>> {
        let inst = self.instruction;
        let rule = registers::merge(inst.code())?;
        let paths = self.fp_paths()?;
        let lengths = paths.lengths;
        let mut operands = inst.operands();
        let Operand::Register(dest) = operands.next()? else {
            unreachable!()
        };
        let destination = dest.register.storage(self.mode)?;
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
                && let Some(storage) = r.register.storage(self.mode)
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
            .groups(move |vl| {
                let merge = match (nep, paths.active(vl)) {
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
    FromFixed,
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
            kind: Rule::FromFixed,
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
            FromFixed => {
                if self.read & FZ16 != 0 {
                    match get(FZ16) {
                        Some(true) => {
                            self.conditional &= !UFE;
                            direct |= UFC;
                        }
                        Some(false) => self.conditional &= !AH,
                        None => direct |= UFC,
                    }
                }
            }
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
