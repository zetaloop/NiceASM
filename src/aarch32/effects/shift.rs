use super::super::{Access, Operand, Storage, SysReg, VReg, generated};
use super::vector::repeated;
use super::{Effects, RegisterAccess, RegisterInput, RegisterValues};
use crate::arm::shifted_bits;

#[derive(Clone, Copy)]
pub(in crate::aarch32) enum Motion {
    Variable,
    Narrow,
    Left,
    Right,
    Accumulate,
    InsertLeft,
    InsertRight,
}

#[derive(Clone, Copy)]
pub(in crate::aarch32) struct ShiftRule {
    pub kind: Motion,
    pub width: u8,
    pub signed: bool,
    pub rounded: bool,
    pub saturate: bool,
    pub convert: bool,
}

fn low(n: u32) -> u128 {
    (1u128 << n) - 1
}

impl ShiftRule {
    fn data(&self, count: i64) -> u128 {
        let width = u32::from(self.width);
        let bits = shifted_bits(width, count, self.signed, self.rounded, self.saturate);
        low(bits.end) ^ low(bits.start)
    }

    fn fixed(&self, n: u32) -> (u128, u128, bool) {
        use Motion::*;
        let width = u32::from(self.width);
        let all = low(width);
        let (src, old, qc) = match self.kind {
            Left => (
                self.data(n.into()),
                0,
                self.saturate && (n != 0 || self.convert),
            ),
            InsertLeft => (low(width - n), low(n), false),
            InsertRight => (all ^ low(n), all ^ low(width - n), false),
            Right | Accumulate => (
                self.data(-i64::from(n)),
                if matches!(self.kind, Accumulate) {
                    all
                } else {
                    0
                },
                false,
            ),
            Narrow => {
                let end = if self.saturate { width } else { width / 2 + n };
                let first = n - u32::from(self.rounded);
                let qc = self.saturate && (self.convert || self.rounded || n < width / 2);
                (low(end) ^ low(first), 0, qc)
            }
            Variable => unreachable!(),
        };
        (repeated(src, self.width), repeated(old, self.width), qc)
    }
}

fn view(r: VReg) -> u128 {
    u128::MAX >> (128 - r.bits())
}

impl<V: RegisterValues, C: ?Sized> Effects<'_, V, C> {
    pub(super) fn vector_shift(
        &self,
        rule: ShiftRule,
        conditional: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let mut operands = self.instruction.operands();
        let (Some(Operand::Vector(d)), Some(Operand::Vector(src))) =
            (operands.next(), operands.next())
        else {
            unreachable!()
        };
        let read = RegisterAccess::direction(false, conditional);
        let mut source = 0;
        let mut possible = 0;
        let mut qc = false;
        match operands.next() {
            Some(Operand::Immediate(v)) => {
                let (data, old, saturated) = rule.fixed(v.value() as u32);
                qc = saturated;
                source = data & view(src);
                if d == src {
                    source |= old & view(d);
                } else if old != 0 {
                    RegisterAccess::mask(
                        d.storage(),
                        read,
                        (old & view(d)) << d.bit_offset(),
                        emit,
                    );
                }
            }
            Some(Operand::Vector(counts)) => {
                let Storage::Vector(q) = counts.storage() else {
                    unreachable!()
                };
                let control = repeated(255, rule.width) & view(counts);
                if src == counts {
                    source = control;
                } else {
                    RegisterAccess::mask(
                        counts.storage(),
                        read,
                        control << counts.bit_offset(),
                        emit,
                    );
                }
                let width = u32::from(rule.width);
                for pos in (0..u32::from(src.bits())).step_by(width as usize) {
                    if src == counts && width == 8 && (!rule.saturate || qc) {
                        break;
                    }
                    let count = self
                        .values
                        .read(RegisterInput::VectorElement {
                            register: q,
                            index: ((counts.bit_offset() + pos) / 8) as usize,
                            bytes: 1,
                        })
                        .map(|v| v as i8);
                    qc |= rule.saturate && count.is_none_or(|n| n > 0);
                    if let Some(n) = count {
                        source |= rule.data(n.into()) << pos;
                    } else {
                        possible |= low(width) << pos;
                        if rule.signed && rule.saturate && !rule.rounded {
                            source |= 1 << (pos + width - 1);
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
        RegisterAccess::mask(src.storage(), read, source << src.bit_offset(), emit);
        RegisterAccess::mask(
            src.storage(),
            Access::ConditionalRead,
            (possible & !source) << src.bit_offset(),
            emit,
        );
        emit(RegisterAccess::new(
            d.storage(),
            RegisterAccess::direction(true, conditional),
            d.bit_offset(),
            u32::from(d.bits()),
        ));
        if qc {
            RegisterAccess::mask(
                Storage::System(SysReg::FPSCR),
                Access::ConditionalWrite,
                generated::fpscr::QC,
                emit,
            );
        }
    }
}
