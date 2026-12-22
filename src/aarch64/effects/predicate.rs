use super::{Effects, Register, RegisterInput, RegisterValues, generated::registers::LENGTHS};
use super::{
    Storage,
    ranges::{Access, Coverage, RegisterAccess, Selection, VectorLengths},
};
use crate::Runs;
use crate::aarch64::{Operand, PredicateSlice, Predication, RegisterClass};

pub(super) const MIN_PL: u32 = LENGTHS[0];
const MAX_PL: u32 = LENGTHS[LENGTHS.len() - 1];
type Plane = [u64; (MAX_PL as usize).div_ceil(64)];

#[derive(Clone, Copy)]
pub(in crate::aarch64) enum Action {
    Index,
    Move,
    BitDeposit,
    BitExtract,
    BitGroup,
    Exponent([u8; 3]),
    Trig,
    Write,
    While,
    Update(Option<u32>),
    Counter,
    Test,
    First,
    Next,
    Last { after: bool, conditional: bool },
    Propagate,
    Break { after: bool },
    Search(bool),
    Logic,
    Count,
    Scalar { insert: bool },
    Extract { segmented: bool },
    Reduction,
    Accumulate,
    Pairs,
    Compare(u32),
    Field(u32, u32),
    Expand,
    Splice,
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn predicate(
        &self,
        action: Action,
        absent: u32,
        mut emit: impl FnMut(RegisterAccess),
    ) {
        let vl = self.env.vl_bytes;
        let lengths = VectorLengths::current(vl);
        let reg = |o| match o {
            Operand::Register(r) => r,
            _ => unreachable!(),
        };
        let field = |size| {
            Selection::Fixed(Runs {
                first: 0,
                size,
                stride: 0,
                count: 1,
            })
        };
        let role = |r, access, bits, lengths| RegisterAccess {
            storage: Storage::Register(r),
            access,
            bits,
            lengths,
        };
        let mut ops = self.instruction.operands();
        let dest = ops.next().unwrap().group();
        let pair = |ops: &mut dyn Iterator<Item = Operand>| match ops.next().unwrap() {
            Operand::List(g) => [g.first.register, g.registers().nth(1).unwrap().register],
            Operand::Register(b) if matches!(action, Action::Extract { .. } | Action::Splice) => {
                [dest.first.register, b.register]
            }
            Operand::Register(a) => [a.register, reg(ops.next().unwrap()).register],
            _ => unreachable!(),
        };
        match action {
            Action::Write => (),
            Action::Index => {
                let size = u32::from(dest.first.arrangement().unwrap().element_bytes()) * 8;
                let mut previous = None;
                for op in ops {
                    if let Operand::Register(r) = op
                        && let Some(root) = r.register.root()
                        && previous != Some(root)
                    {
                        emit(role(root, Access::Read, Some(field(size)), lengths));
                        previous = Some(root);
                    }
                }
            }
            Action::Move => {
                let src = reg(ops.next().unwrap());
                let to_vector = src.register.class() == RegisterClass::P;
                let (p, z) = if to_vector {
                    (src, dest.first)
                } else {
                    (dest.first, src)
                };
                let step = u32::from(p.arrangement().unwrap().element_bytes());
                let index = u32::from(z.index().unwrap_or(0));
                if to_vector {
                    emit(role(
                        p.register,
                        Access::Read,
                        Predicate::governing(vl, step),
                        lengths,
                    ));
                }
                if !to_vector || index != 0 {
                    for n in lengths.iter() {
                        let size = n / step;
                        let first = size * index;
                        let ls = VectorLengths::current(Some(n));
                        let mut span = |start, size| {
                            emit(role(
                                z.register,
                                Access::Read,
                                Some(Selection::Fixed(Runs {
                                    first: start,
                                    size,
                                    count: 1,
                                    stride: 0,
                                })),
                                ls,
                            ))
                        };
                        if to_vector {
                            span(0, first);
                            span(first + size, n * 8 - first - size);
                        } else {
                            span(first, size)
                        }
                    }
                }
            }
            Action::Exponent(widths) => {
                let src = reg(ops.next().unwrap());
                let step = u32::from(src.arrangement().unwrap().element_bytes());
                let size = u32::from(widths[step.ilog2() as usize - 1]);
                emit(role(
                    src.register,
                    Access::Read,
                    Some(Selection::Elements {
                        first: 0,
                        size,
                        stride: step * 8,
                    }),
                    lengths,
                ));
            }
            Action::BitDeposit | Action::BitExtract | Action::BitGroup | Action::Trig => {
                use super::generated::registers::fp::AH;
                let [src, mask] = pair(&mut ops);
                let width = u32::from(dest.first.arrangement().unwrap().element_bytes()) * 8;
                let trig = matches!(action, Action::Trig);
                let tied = src == mask;
                let step = if trig {
                    Some(Selection::Elements {
                        first: 0,
                        size: 2,
                        stride: width,
                    })
                } else {
                    None
                };
                emit(role(mask, Access::Read, step, lengths));
                if matches!(action, Action::BitGroup) {
                    if !tied {
                        emit(role(src, Access::Read, None, lengths));
                    }
                } else if !tied || trig {
                    let common = vl.unwrap_or(MIN_PL);
                    let mut negate = Some(false);
                    let start = if tied { 2 } else { 0 };
                    for j in 0..common / 16 {
                        let mut reads = Coverage::default();
                        for k in (0..128).step_by(width as usize) {
                            let value = |offset| {
                                self.values
                                    .read(RegisterInput::Vector {
                                        register: mask,
                                        bit: 128 * j + k + offset,
                                    })
                                    .map(|v| v & 1 != 0)
                            };
                            let bits = if trig {
                                let data = value(0).map(|v| !v);
                                if absent & AH == 0 && data != Some(false) && negate != Some(true) {
                                    negate = choose(
                                        choose(data, value(1), Some(false)),
                                        Some(true),
                                        negate,
                                    );
                                }
                                Coverage::range(start, width - start).when(data)
                            } else {
                                let mut selection = Coverage::default();
                                let mut used = 0;
                                let mut possible = 0;
                                for b in 0..width {
                                    let active = value(b);
                                    if matches!(action, Action::BitDeposit) {
                                        used += u32::from(active == Some(true));
                                        possible += u32::from(active != Some(false));
                                    } else {
                                        selection =
                                            selection.together(Coverage::range(b, 1).when(active));
                                    }
                                }
                                selection
                                    .together(Coverage::range(0, used))
                                    .together(Coverage::optional(possible))
                            };
                            reads = reads.together(bits.shifted(k));
                        }
                        for (optional, mut range) in reads.runs() {
                            range.first += j * 128;
                            emit(role(
                                src,
                                if optional {
                                    Access::ConditionalRead
                                } else {
                                    Access::Read
                                },
                                Some(Selection::Fixed(range)),
                                lengths,
                            ));
                        }
                    }
                    if vl.is_none() {
                        emit(role(
                            src,
                            Access::ConditionalRead,
                            Some(Selection::Elements {
                                first: 128 + start,
                                size: width - start,
                                stride: width,
                            }),
                            VectorLengths::above(common),
                        ));
                    }
                    if trig && absent & AH == 0 {
                        for (ls, v) in lengths.groups(|n| {
                            if n > common && negate != Some(true) {
                                None
                            } else {
                                negate
                            }
                        }) {
                            Coverage::all(AH.into())
                                .when(v)
                                .accesses(Storage::System(super::SysReg::FPCR), false, ls)
                                .map(Into::into)
                                .for_each(&mut emit);
                        }
                    }
                }
            }
            Action::Scalar { insert } => {
                let size = u32::from(dest.first.arrangement().unwrap().element_bytes()) * 8;
                let src = reg(ops.next().unwrap()).register;
                if insert {
                    for n in lengths.iter() {
                        emit(role(
                            dest.first.register,
                            Access::Read,
                            Some(field(n * 8 - size)),
                            VectorLengths::current(Some(n)),
                        ));
                    }
                }
                if let Some(storage) = src.storage(self.env)
                    && (!insert || storage != Storage::Register(dest.first.register))
                {
                    emit(RegisterAccess {
                        storage,
                        access: Access::Read,
                        bits: Some(field(size)),
                        lengths,
                    });
                }
            }
            Action::Extract { segmented } => {
                let [a, b] = pair(&mut ops);
                let Operand::Immediate(offset) = ops.next().unwrap() else {
                    unreachable!()
                };
                for (ls, start) in lengths.groups(|n| {
                    if a == b || offset >= u64::from(n) {
                        0
                    } else {
                        offset as u32 * 8
                    }
                }) {
                    if start == 0 {
                        emit(role(a, Access::Read, None, ls));
                    } else if segmented {
                        for (reg, first, size) in [(a, start, 128 - start), (b, 0, start)] {
                            emit(role(
                                reg,
                                Access::Read,
                                Some(Selection::Elements {
                                    first,
                                    size,
                                    stride: 128,
                                }),
                                ls,
                            ));
                        }
                    } else {
                        emit(role(
                            a,
                            Access::Read,
                            Some(Selection::VectorTail { first: start }),
                            ls,
                        ));
                        emit(role(b, Access::Read, Some(field(start)), ls));
                    }
                }
            }
            Action::Splice => {
                let guard = reg(ops.next().unwrap()).register;
                let [a, b] = pair(&mut ops);
                let step = u32::from(dest.first.arrangement().unwrap().element_bytes());
                let mut search = Search::new(guard, a, vl);
                for size in lengths.iter() {
                    search.splice(&self.values, size, step, b, &mut emit);
                }
            }
            Action::Reduction
            | Action::Accumulate
            | Action::Compare(_)
            | Action::Pairs
            | Action::Field(..)
            | Action::Expand => {
                let p = reg(ops.next().unwrap());
                let guard = p.register;
                let a = if matches!(action, Action::Pairs) {
                    dest.first
                } else {
                    reg(ops.next().unwrap())
                };
                let source = a.register;
                let second = match ops.next() {
                    Some(Operand::Register(r)) => Some(r.register),
                    _ => None,
                };
                let d = dest.first.register;
                let layout = if matches!(action, Action::Reduction) {
                    a
                } else {
                    dest.first
                };
                let step = u32::from(layout.arrangement().unwrap().element_bytes());
                emit(role(
                    guard,
                    Access::Read,
                    Predicate::governing(vl, step),
                    lengths,
                ));
                let common = vl.unwrap_or(MIN_PL);
                let mask = || Predicate::mask(&self.values, guard, common, step, 0);
                match action {
                    Action::Accumulate => {
                        emit(role(d, Access::Read, None, lengths));
                        let mut pred = None;
                        for r in [Some(source), second.filter(|&r| r != source)]
                            .into_iter()
                            .flatten()
                            .filter(|&r| r != d)
                        {
                            pred.get_or_insert_with(mask).vector(r, vl, step, &mut emit);
                        }
                    }
                    Action::Pairs => {
                        if second == Some(source) {
                            emit(role(source, Access::Read, None, lengths));
                        } else {
                            let pred = mask();
                            pred.pair(source, vl, step, true, &mut emit);
                            pred.pair(second.unwrap(), vl, step, false, &mut emit);
                        }
                    }
                    Action::Field(first, size) => {
                        let merge = p.predication() == Some(Predication::Merge);
                        let pred = mask();
                        let width = step * 8;
                        let tied = merge && d == source;
                        for r in [Some(source), (merge && !tied).then_some(d)]
                            .into_iter()
                            .flatten()
                        {
                            let chunks = (0..common / 16).map(|j| {
                                let mut bits = Coverage::default();
                                for lane in 0..128 / width {
                                    let start = lane * width;
                                    let on = if r == source {
                                        Coverage::range(start + first, size)
                                    } else {
                                        Coverage::default()
                                    };
                                    let off = if merge && r == d {
                                        Coverage::range(start, width)
                                    } else {
                                        Coverage::default()
                                    };
                                    bits =
                                        bits.together(match pred.state(j * (128 / width) + lane) {
                                            Some(true) => on,
                                            Some(false) => off,
                                            None => on.either(off),
                                        });
                                }
                                bits
                            });
                            for (access, bits) in Coverage::sequence(chunks) {
                                emit(role(r, access, Some(Selection::Fixed(bits)), lengths));
                            }
                            if vl.is_none() {
                                let mut tail = |offset, size, access| {
                                    if size != 0 {
                                        emit(role(
                                            r,
                                            access,
                                            Some(Selection::Elements {
                                                first: common * 8 + offset,
                                                size,
                                                stride: width,
                                            }),
                                            VectorLengths::above(common),
                                        ));
                                    }
                                };
                                if r == source {
                                    tail(
                                        first,
                                        size,
                                        if tied {
                                            Access::Read
                                        } else {
                                            Access::ConditionalRead
                                        },
                                    );
                                    if tied {
                                        tail(0, first, Access::ConditionalRead);
                                        tail(
                                            first + size,
                                            width - first - size,
                                            Access::ConditionalRead,
                                        );
                                    }
                                } else {
                                    tail(0, width, Access::ConditionalRead);
                                }
                            }
                        }
                    }
                    Action::Compare(group) => {
                        let pred = mask();
                        if second != Some(source) || group <= step {
                            pred.vector(source, vl, step, &mut emit);
                        }
                        if let Some(r) = second {
                            if group > step {
                                pred.grouped(common / step, group / step)
                                    .vector(r, vl, group, &mut emit);
                            } else if r != source {
                                pred.vector(r, vl, step, &mut emit);
                            }
                        }
                    }
                    Action::Reduction => mask().vector(source, vl, step, &mut emit),
                    Action::Expand => {
                        let pred = mask();
                        let Predicate::Mask { set, clear } = pred else {
                            unreachable!()
                        };
                        let count = |plane: Plane| {
                            plane.into_iter().map(u64::count_ones).sum::<u32>() * step * 8
                        };
                        let (certain, skipped) = (count(set), count(clear));
                        if certain != 0 {
                            emit(role(source, Access::Read, Some(field(certain)), lengths));
                        }
                        for n in lengths.iter() {
                            let size = n * 8 - skipped - certain;
                            if size != 0 {
                                emit(role(
                                    source,
                                    Access::ConditionalRead,
                                    Some(Selection::Fixed(Runs {
                                        first: certain,
                                        size,
                                        stride: 0,
                                        count: 1,
                                    })),
                                    VectorLengths::current(Some(n)),
                                ));
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            Action::While => {
                let mut seen = None;
                for o in ops.take(2) {
                    let r = reg(o).register;
                    if let Some(root) = r.root()
                        && seen != Some(root)
                    {
                        let size = if r.class() == RegisterClass::W {
                            32
                        } else {
                            64
                        };
                        emit(role(root, Access::Read, Some(field(size)), lengths));
                        seen = Some(root);
                    }
                }
            }
            Action::Update(width) => {
                if let Some(root) = dest.first.register.root() {
                    emit(role(root, Access::Read, width.map(field), lengths));
                }
                if let Some(Operand::Register(r)) = ops.next()
                    && r.register.class() == RegisterClass::P
                {
                    let step = u32::from(r.arrangement().unwrap().element_bytes());
                    emit(role(
                        r.register,
                        Access::Read,
                        Predicate::governing(vl, step),
                        lengths,
                    ));
                }
            }
            Action::Counter => {
                let r = reg(ops.next().unwrap()).register.root().unwrap();
                let mask = Predicate::counter(&self.values, r, vl, false);
                for i in 0..3 {
                    if let Some(term) = Predicate::counter_read(r, Some(&mask), vl, i) {
                        emit(term);
                    }
                }
            }
            Action::Break { after } => {
                let p = reg(ops.next().unwrap());
                let a = reg(ops.next().unwrap()).register;
                let b = ops.next().map(|v| reg(v).register);
                let control = p.register;
                emit(role(control, Access::Read, None, lengths));
                let source = b.unwrap_or(a);
                let previous = if b.is_some() {
                    Some(a)
                } else {
                    (p.predication() == Some(Predication::Merge)).then_some(dest.first.register)
                };
                if source != control || previous.is_some_and(|r| r != control) {
                    let common = vl.unwrap_or(MIN_PL);
                    let pred = Predicate::mask(&self.values, control, common, 1, 0);
                    let mut observed = [None; MAX_PL as usize];
                    let mut last = [None; MAX_PL as usize];
                    let mut read = |r, bit: u32| {
                        if bit >= common {
                            return None;
                        }
                        if r == control {
                            return pred.state(bit);
                        }
                        let slot = if r == source {
                            &mut observed
                        } else {
                            &mut last
                        };
                        *slot[bit as usize].get_or_insert_with(|| {
                            self.values
                                .read(RegisterInput::Predicate { register: r, bit })
                                .map(|v| v & 1 != 0)
                        })
                    };
                    let partition = Partition {
                        control,
                        source,
                        previous,
                        propagate: b.is_some(),
                        after,
                    };
                    for n in lengths.iter() {
                        partition.reads(&pred, n, &mut read, &mut emit);
                    }
                }
            }
            Action::Last { after, conditional } => {
                let guard = reg(ops.next().unwrap()).register;
                let src = reg(ops.last().unwrap());
                let mut search = Search::new(guard, src.register, vl);
                let select = Last {
                    dest: dest.first.register,
                    step: u32::from(src.arrangement().unwrap().element_bytes()),
                    conditional,
                    after,
                };
                for size in lengths.iter() {
                    search.last(&self.values, size, select, &mut emit);
                }
            }
            Action::Search(_) | Action::Test | Action::Propagate | Action::First | Action::Next => {
                let test = matches!(action, Action::Test);
                let guard = if test {
                    dest.first.register
                } else {
                    reg(ops.next().unwrap()).register
                };
                let src = if matches!(action, Action::First | Action::Next) {
                    dest.first
                } else {
                    reg(ops.next().unwrap())
                };
                let step = u32::from(src.arrangement().unwrap().element_bytes());
                let mut search = Search::new(guard, src.register, vl);
                for size in lengths.iter() {
                    match action {
                        Action::First => search.first(&self.values, size, &mut emit),
                        Action::Next => search.next(&self.values, size, step, &mut emit),
                        Action::Propagate => {
                            search.propagate(&self.values, size, dest.first.register, &mut emit)
                        }
                        _ => search.scan(&self.values, size, step, &action, &mut emit),
                    }
                }
                if test {
                    return;
                }
            }
            Action::Logic | Action::Count => {
                let p = reg(ops.next().unwrap()).register;
                let a = reg(ops.next().unwrap());
                let step = u32::from(a.arrangement().unwrap().element_bytes());
                emit(role(
                    p,
                    Access::Read,
                    Predicate::governing(vl, step),
                    lengths,
                ));
                let mut mask = None;
                let b = ops
                    .next()
                    .map(|op| reg(op).register)
                    .filter(|&r| r != a.register);
                for r in [Some(a.register), b]
                    .into_iter()
                    .flatten()
                    .filter(|&r| r != p)
                {
                    let common = vl.unwrap_or(MIN_PL);
                    let pred = mask
                        .get_or_insert_with(|| Predicate::mask(&self.values, p, common, step, 0));
                    let mut first = 0;
                    while let Some((certain, bits)) = pred.selected(common, 0, step, 1, true, first)
                    {
                        let active = if step == 1 {
                            first = bits.first + (bits.count - 1) * bits.stride + bits.size;
                            Selection::Fixed(bits)
                        } else {
                            first = bits.first + bits.size;
                            Selection::Fixed(Runs {
                                first: bits.first * step,
                                size: 1,
                                stride: step,
                                count: bits.size,
                            })
                        };
                        emit(role(
                            r,
                            if certain {
                                Access::Read
                            } else {
                                Access::ConditionalRead
                            },
                            Some(active),
                            lengths,
                        ));
                    }
                    if vl.is_none() {
                        emit(role(
                            r,
                            Access::ConditionalRead,
                            Some(Selection::PredicateBits {
                                first: common,
                                stride: step,
                            }),
                            VectorLengths::above(common),
                        ));
                    }
                }
            }
        }
        for r in dest.registers() {
            if let Some(root) = r.register.root() {
                emit(role(root, Access::Write, None, lengths));
            }
        }
    }
}

type PredicateBits = [Coverage; (MAX_PL as usize).div_ceil(128)];

struct Partition {
    control: Register,
    source: Register,
    previous: Option<Register>,
    propagate: bool,
    after: bool,
}

fn choose(test: Option<bool>, yes: Option<bool>, no: Option<bool>) -> Option<bool> {
    match test {
        Some(true) => yes,
        Some(false) => no,
        None if yes == no => yes,
        None => None,
    }
}

impl Partition {
    fn reads(
        &self,
        pred: &Predicate,
        vl: u32,
        read: &mut impl FnMut(Register, u32) -> Option<bool>,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let Self {
            control,
            source,
            previous,
            propagate,
            after,
        } = *self;
        let prev = previous.unwrap_or(source);
        let mut reads = [PredicateBits::default(); 2];
        let mut later = Some(false);
        // Conditional on a nonempty suffix, the highest active bit alone determines propagation.
        let mut enabled = Some(true);
        let mut suffix = [(None, None); MAX_PL as usize];
        let mut add = |r, bit: u32, active: Option<bool>| {
            if r == control || active == Some(false) {
                return;
            }
            let slot = &mut reads[usize::from(r != source)][(bit / 128) as usize];
            *slot = slot.together(Coverage::range(bit % 128, 1).when(active));
        };
        for j in (0..vl).rev() {
            let g = pred.state(j);
            suffix[j as usize] = (later, enabled);
            if g == Some(false) || later == Some(true) {
                continue;
            }
            if propagate {
                let state = if prev == control {
                    Some(true)
                } else {
                    read(prev, j)
                };
                enabled = choose(later, enabled, state);
                if prev != source {
                    add(
                        prev,
                        j,
                        (g == Some(true) && later == Some(false)).then_some(true),
                    );
                }
            }
            later = choose(g, Some(true), later);
        }
        let mut live = Some(true);
        for bit in 0..vl {
            let g = pred.state(bit);
            let (future, link) = suffix[bit as usize];
            let earlier = choose(live, link, Some(false));
            // When the sources coincide, testing the propagation bit is itself a read.
            let last = if propagate && prev == source {
                Some(true)
            } else if after || g == Some(false) || future == Some(true) {
                Some(false)
            } else if !propagate || prev == control {
                live
            } else {
                choose(live, read(prev, bit), Some(false))
            };
            let active = choose(future, earlier, last);
            let retain = !propagate && previous == Some(source);
            add(source, bit, choose(g, active, Some(retain)));
            if !propagate && previous.is_some() && prev != source {
                add(prev, bit, g.map(|x| !x));
            }
            if live != Some(false)
                && g != Some(false)
                && future != Some(false)
                && link != Some(false)
            {
                let v = if source == control {
                    Some(true)
                } else {
                    read(source, bit)
                };
                live = choose(choose(g, v, Some(false)), Some(false), live);
            }
        }
        emit_reads([source, prev], reads, vl, emit);
    }
}

fn emit_reads<const N: usize>(
    registers: [Register; N],
    reads: [PredicateBits; N],
    vl: u32,
    emit: &mut impl FnMut(RegisterAccess),
) {
    for (r, parts) in registers.into_iter().zip(reads) {
        for (access, bits) in Coverage::sequence(parts.into_iter().take(vl.div_ceil(128) as usize))
        {
            emit(RegisterAccess {
                storage: Storage::Register(r),
                access,
                bits: Some(Selection::Fixed(bits)),
                lengths: VectorLengths::current(Some(vl)),
            });
        }
    }
}

struct Search {
    guard: Register,
    data: Register,
    common: u32,
    // A lookup that returned unknown must also be shared by both scans and all VLs.
    cache: [[Option<Option<bool>>; MIN_PL as usize]; 2],
}

#[derive(Clone, Copy)]
struct Last {
    dest: Register,
    step: u32,
    conditional: bool,
    after: bool,
}

impl Search {
    fn new(guard: Register, data: Register, vl: Option<u32>) -> Self {
        Self {
            guard,
            data,
            common: vl.unwrap_or(MIN_PL),
            cache: [[None; MIN_PL as usize]; 2],
        }
    }

    fn bit(&mut self, values: &impl RegisterValues, r: Register, bit: u32) -> Option<bool> {
        if bit >= self.common {
            return None;
        }
        let ask = || {
            values
                .read(RegisterInput::Predicate { register: r, bit })
                .map(|v| v & 1 != 0)
        };
        if bit < MIN_PL {
            *self.cache[usize::from(r != self.guard)][bit as usize].get_or_insert_with(ask)
        } else {
            ask()
        }
    }

    fn splice(
        &mut self,
        values: &impl RegisterValues,
        vl: u32,
        step: u32,
        right: Register,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let count = vl / step;
        let lengths = VectorLengths::current(Some(vl));
        let mut guard = PredicateBits::default();
        let mut active = Plane::default();
        let mut first = [count; 2];
        let mut end = [0; 2];
        for i in 0..count {
            let state = self.bit(values, self.guard, i * step);
            if state != Some(false) {
                active[i as usize / 64] |= 1 << (i % 64);
                first[0] = first[0].min(i);
                end[0] = i + 1;
            }
            if state == Some(true) {
                first[1] = i;
                end[1] = i + 1;
                break;
            }
        }
        for i in (end[1]..count).rev() {
            if end[1] == 0 {
                break;
            }
            let state = self.bit(values, self.guard, i * step);
            if state != Some(false) {
                active[i as usize / 64] |= 1 << (i % 64);
                end[0] = end[0].max(i + 1);
            }
            if state == Some(true) {
                end[1] = i + 1;
                break;
            }
        }
        for i in 0..count {
            let edge = |j: usize| i <= first[j] || i + 1 >= end[j];
            if edge(1) {
                let bit = i * step;
                let slot = &mut guard[(bit / 128) as usize];
                *slot = slot.together(Coverage::range(bit % 128, 1).when(edge(0).then_some(true)));
            }
        }
        emit_reads([self.guard], [guard], vl, emit);
        let mut range = |r, lo: u32, hi: u32, access| {
            if hi > lo {
                emit(RegisterAccess {
                    storage: Storage::Register(r),
                    access,
                    lengths,
                    bits: Some(Selection::Fixed(Runs {
                        first: lo * step * 8,
                        size: (hi - lo) * step * 8,
                        stride: 0,
                        count: 1,
                    })),
                });
            }
        };
        let extent = |j: usize| count - end[j].saturating_sub(first[j]);
        if self.data == right {
            // [first,end) and [0,count-end+first) always meet. For a given end,
            // the smallest possible first minimizes the length of their union.
            let mut minimum = count;
            for e in end[1].max(1)..=end[0] {
                let i = e - 1;
                if active[i as usize / 64] >> (i % 64) & 1 != 0 {
                    minimum = minimum.min(e.max(count - e + first[0]));
                }
            }
            range(right, 0, minimum, Access::Read);
            range(
                right,
                minimum,
                end[0].max(extent(1)),
                Access::ConditionalRead,
            );
        } else {
            range(
                self.data,
                first[0],
                first[1].min(end[0]),
                Access::ConditionalRead,
            );
            range(self.data, first[1], end[1], Access::Read);
            range(
                self.data,
                end[1].max(first[1]),
                end[0],
                Access::ConditionalRead,
            );
            range(right, 0, extent(0), Access::Read);
            range(right, extent(0), extent(1), Access::ConditionalRead);
        }
    }

    fn last(
        &mut self,
        values: &impl RegisterValues,
        vl: u32,
        select: Last,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let Last {
            dest,
            step,
            conditional,
            after,
        } = select;
        let lengths = VectorLengths::current(Some(vl));
        let width = step * 8;
        let lanes = vl / step;
        let mut mask = Plane::default();
        let mut guard = PredicateBits::default();
        let mut empty = true;
        let mut count = 0;
        for j in (0..lanes).rev() {
            let bit = j * step;
            let row = &mut guard[(bit / 128) as usize];
            *row = row.together(Coverage::range(bit % 128, 1).when((count == 0).then_some(true)));
            let active = self.bit(values, self.guard, bit);
            if active == Some(false) {
                continue;
            }
            let index = (j + u32::from(after)) % lanes;
            mask[index as usize / 64] |= 1 << (index % 64);
            count += 1;
            if active == Some(true) {
                empty = false;
                break;
            }
        }
        emit_reads([self.guard], [guard], vl, emit);
        // An empty mask and a last-lane hit select the same element in LASTA/B.
        if empty && !conditional {
            let index = if after { 0 } else { lanes - 1 };
            let bit = 1 << (index % 64);
            let row = &mut mask[index as usize / 64];
            count += u32::from(*row & bit == 0);
            *row |= bit;
        }
        let retain = empty && conditional;
        let tied = dest.root() == Some(self.data);
        let old = if dest.class() == RegisterClass::Z {
            vl * 8
        } else {
            width
        };
        if retain
            && !tied
            && let Some(r) = dest.root()
        {
            emit(RegisterAccess {
                storage: Storage::Register(r),
                lengths,
                access: if count == 0 {
                    Access::Read
                } else {
                    Access::ConditionalRead
                },
                bits: Some(Selection::Fixed(Runs {
                    first: 0,
                    size: old,
                    count: 1,
                    stride: 0,
                })),
            });
        }
        let chunks = (0..vl / 16).map(|j| {
            let mut bits = Coverage::default();
            if count != 0 {
                for k in 0..128 / width {
                    let lane = j * (128 / width) + k;
                    if mask[lane as usize / 64] >> (lane % 64) & 1 != 0 {
                        bits = bits.together(
                            Coverage::range(k * width, width).when((count == 1).then_some(true)),
                        );
                    }
                }
            }
            if retain {
                let prior = Coverage::range(
                    0,
                    if tied {
                        old.saturating_sub(j * 128).min(128)
                    } else {
                        0
                    },
                );
                if count == 0 {
                    prior
                } else {
                    bits.either(prior)
                }
            } else {
                bits
            }
        });
        for (access, bits) in Coverage::sequence(chunks) {
            emit(RegisterAccess {
                storage: Storage::Register(self.data),
                access,
                bits: Some(Selection::Fixed(bits)),
                lengths,
            });
        }
    }

    fn first(
        &mut self,
        values: &impl RegisterValues,
        vl: u32,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let mut reads = [PredicateBits::default(); 2];
        let mut found = Some(false);
        for bit in 0..vl {
            let pos = (bit / 128) as usize;
            let item = Coverage::range(bit % 128, 1);
            reads[0][pos] = reads[0][pos].together(item);
            if self.guard != self.data {
                let retain = if found == Some(true) {
                    found
                } else {
                    let active = self.bit(values, self.guard, bit);
                    let old = choose(active, found, Some(true));
                    found = choose(active, Some(true), found);
                    old
                };
                reads[1][pos] = reads[1][pos].together(item.when(retain));
            }
        }
        emit_reads([self.guard, self.data], reads, vl, emit);
    }

    fn next(
        &mut self,
        values: &impl RegisterValues,
        vl: u32,
        step: u32,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let mut reads = [PredicateBits::default(); 2];
        let mut start = [0; 2];
        if self.guard != self.data {
            for bit in (0..vl).step_by(step as usize).rev() {
                let item = Coverage::range(bit % 128, 1).when((start[1] == 0).then_some(true));
                let old = &mut reads[1][(bit / 128) as usize];
                *old = old.together(item);
                if bit == 0 && step == vl {
                    break;
                }
                let set = self.bit(values, self.data, bit);
                if set != Some(false) && start[1] == 0 {
                    start[1] = bit + step;
                }
                if set == Some(true) {
                    start[0] = bit + step;
                    break;
                }
            }
        } else {
            start = [vl; 2];
        }
        // PredTest visits the prefix through the selected position and the suffix
        // from the last active position. Only the gap between them is skipped.
        let mut first = [vl; 2];
        let mut last = [0; 2];
        if start[0] + 2 * step < vl {
            for bit in (start[0]..vl).step_by(step as usize) {
                let active = self.bit(values, self.guard, bit);
                for j in 0..2 {
                    if active.unwrap_or(j == 0) {
                        if bit >= start[j] {
                            first[j] = first[j].min(bit)
                        }
                        last[j] = bit;
                    }
                }
            }
        }
        for bit in (0..vl).step_by(step as usize) {
            let gap = |j: usize| first[j] < bit && bit < last[j];
            let used = if gap(1) {
                Some(false)
            } else {
                (!gap(0)).then_some(true)
            };
            let row = &mut reads[0][(bit / 128) as usize];
            *row = row.together(Coverage::range(bit % 128, 1).when(used));
        }
        emit_reads([self.guard, self.data], reads, vl, emit);
    }

    fn propagate(
        &mut self,
        values: &impl RegisterValues,
        vl: u32,
        dest: Register,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let regs = [self.guard, self.data, dest];
        let data = usize::from(self.data != self.guard);
        let old = regs.iter().position(|&r| r == dest).unwrap();
        let mut reads: Option<[PredicateBits; 3]> = None;
        // Each possible last active position selects both the tested bit and the copy path.
        for bit in (0..=vl).rev() {
            let pos = bit.checked_sub(1);
            let active = pos.and_then(|i| self.bit(values, self.guard, i));
            if active == Some(false) {
                continue;
            }
            let copy = match pos {
                None => Some(false),
                Some(_) if data == 0 => Some(true),
                Some(i) => self.bit(values, self.data, i),
            };
            let mut path = [PredicateBits::default(); 3];
            for j in 0..vl.div_ceil(128) as usize {
                let start = j as u32 * 128;
                let width = (vl - start).min(128);
                let low = pos.unwrap_or(0).saturating_sub(start).min(width);
                path[0][j] = Coverage::range(low, width - low);
                if let Some(i) = pos
                    && (start..start + width).contains(&i)
                {
                    path[data][j] = path[data][j].together(Coverage::range(i - start, 1));
                }
                path[old][j] = path[old][j].together(Coverage::range(0, width).when(copy));
            }
            if let Some(previous) = reads {
                for (out, bits) in path
                    .as_flattened_mut()
                    .iter_mut()
                    .zip(previous.as_flattened())
                {
                    *out = out.either(*bits);
                }
            }
            reads = Some(path);
            if active == Some(true) {
                break;
            }
        }
        emit_reads(regs, reads.unwrap(), vl, emit);
    }

    fn scan(
        &mut self,
        values: &impl RegisterValues,
        vl: u32,
        step: u32,
        action: &Action,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let test = matches!(action, Action::Test);
        let reverse = matches!(action, Action::Search(true));
        let tied = self.guard == self.data;
        let mut pg = [None; MAX_PL as usize];
        let mut reads = [PredicateBits::default(); 2];
        let mut visit = |bit: u32, always: bool, active: Option<bool>| {
            let j = (bit / 128) as usize;
            let range = Coverage::range(bit % 128, 1).when(always.then_some(true));
            reads[0][j] = reads[0][j].together(range);
            if !tied {
                reads[1][j] = reads[1][j].together(range.when(active));
            }
        };
        // FirstActive stops no later than NoneActive. LastActive also visits the final bit.
        let end = vl / step - u32::from(test);
        let mut visited = 0;
        let mut mandatory = 0;
        let mut always = true;
        for j in 0..end {
            let bit = if reverse {
                vl - (j + 1) * step
            } else {
                j * step
            };
            let last = j + 1 == end;
            let active = if tied && last && !test {
                None
            } else {
                self.bit(values, self.guard, bit)
            };
            pg[j as usize] = active;
            visit(bit, always, active);
            visited = j + 1;
            if always {
                mandatory = visited
            }
            if last || active == Some(false) {
                continue;
            }
            let value = if tied {
                active
            } else if !always && active.is_none() {
                continue;
            } else {
                self.bit(values, self.data, bit)
            };
            if active == Some(true) && value == Some(true) {
                break;
            }
            always &= value == Some(false);
        }
        if test {
            let mut always = true;
            for j in (mandatory..vl / step).rev() {
                let active = if j < visited {
                    pg[j as usize]
                } else if tied && j == mandatory {
                    None
                } else {
                    self.bit(values, self.guard, j * step)
                };
                visit(j * step, always, active);
                if active == Some(true) {
                    break;
                }
                always &= active == Some(false);
            }
        }
        emit_reads([self.guard, self.data], reads, vl, emit);
    }
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn tile_add(
        &self,
        [lane, other]: [Register; 2],
        source: Register,
        step: u32,
        mut emit: impl FnMut(RegisterAccess),
    ) {
        let vl = self.env.vl_bytes;
        let common = vl.unwrap_or(MIN_PL);
        let lengths = VectorLengths::current(vl);
        let role = |r, access, bits, lengths| RegisterAccess {
            storage: Storage::Register(r),
            access,
            bits,
            lengths,
        };
        emit(role(
            lane,
            Access::Read,
            Predicate::governing(vl, step),
            lengths,
        ));
        let mask = Predicate::mask(&self.values, lane, common, step, 0);
        if lane == other {
            mask.vector(source, vl, step, &mut emit);
            return;
        }
        emit(role(
            other,
            Access::Read,
            Predicate::governing(vl, step),
            lengths,
        ));
        if vl.is_some() && mask.any(common, step) == Some(false) {
            return;
        }
        let mut any = Some(false);
        for bit in (0..common).step_by(step as usize) {
            match self.values.read(RegisterInput::Predicate {
                register: other,
                bit,
            }) {
                Some(v) if v & 1 != 0 => {
                    any = Some(true);
                    break;
                }
                None => any = None,
                _ => (),
            }
        }
        for (ls, extra) in lengths.groups(|n| n > common) {
            if !extra && any == Some(false) {
                continue;
            }
            let unit = step * 8;
            let mut first = 0;
            while let Some((certain, r)) = mask.selected(common, 0, step, unit, true, first) {
                first = (r.first + (r.count - 1) * r.stride + r.size) / unit;
                let access = if certain && any == Some(true) {
                    Access::Read
                } else {
                    Access::ConditionalRead
                };
                emit(role(source, access, Some(Selection::Fixed(r)), ls));
            }
            if extra {
                emit(role(
                    source,
                    Access::ConditionalRead,
                    Some(Selection::VectorTail { first: common * 8 }),
                    ls,
                ));
            }
        }
    }

    pub(super) fn product(
        &self,
        predicates: [Register; 2],
        sources: [Register; 2],
        step: u32,
        group: u32,
        (kind, absent): (super::float::Product, u32),
        mut emit: impl FnMut(RegisterAccess),
    ) {
        let vl = self.env.vl_bytes;
        let common = vl.unwrap_or(MIN_PL);
        let lengths = VectorLengths::current(vl);
        let tied = sources[0] == sources[1];
        let mut control = |p| {
            emit(RegisterAccess {
                storage: Storage::Register(p),
                access: Access::Read,
                lengths,
                bits: Predicate::governing(vl, step),
            });
        };
        control(predicates[0]);
        let distinct = predicates[1] != predicates[0];
        if distinct {
            control(predicates[1]);
        }
        let left = Predicate::mask(&self.values, predicates[0], common, step, 0);
        if vl.is_some() && left.any(common, step) == Some(false) {
            return;
        }
        let right = distinct.then(|| Predicate::mask(&self.values, predicates[1], common, step, 0));
        let inputs = [&left, right.as_ref().unwrap_or(&left)];
        let output = |r, access, bits, lengths| RegisterAccess {
            storage: Storage::Register(r),
            access,
            bits,
            lengths,
        };
        if !inputs.iter().any(|p| p.has_values()) {
            emit(output(sources[0], Access::ConditionalRead, None, lengths));
            if !tied {
                emit(output(sources[1], Access::ConditionalRead, None, lengths));
            }
            self.product_controls(kind, step * group == 2, None, lengths, absent, &mut emit);
            return;
        }
        let unit = step * 8;
        // Each row element pairs only with columns at the same position in the dot product.
        let mut enabled = None;
        for (ls, extra) in lengths.groups(|n| n > common) {
            let pair = inputs.map(|p| p.partners(common / step, group, extra));
            let active = if pair[0].0 & pair[1].0 != 0 {
                Some(true)
            } else if pair[0].1 & pair[1].1 == 0 {
                Some(false)
            } else {
                None
            };
            self.product_controls(kind, step * group == 2, active, ls, absent, &mut emit);
            if active == Some(false) {
                continue;
            }
            let formats = enabled.get_or_insert_with(|| kind.sources(&self.values));
            let dot = if kind == super::float::Product::Integer {
                1
            } else {
                group
            };
            for (side, &r) in sources.iter().enumerate() {
                if side == 1 && tied {
                    continue;
                }
                let mut active = inputs[side].paired(pair[1 - side], dot);
                if formats[side].is_none()
                    && let Predicate::Mask { set, .. } = &mut active
                {
                    set.fill(0);
                }
                if tied {
                    let mut other = inputs[1].paired(pair[0], dot);
                    if formats[1].is_none()
                        && let Predicate::Mask { set, .. } = &mut other
                    {
                        set.fill(0);
                    }
                    active.union(&other);
                }
                let mut first = 0;
                while let Some((certain, bits)) =
                    active.selected(common, 0, step, unit, true, first)
                {
                    first = (bits.first + bits.stride * (bits.count - 1) + bits.size) / unit;
                    let access = if certain {
                        Access::Read
                    } else {
                        Access::ConditionalRead
                    };
                    emit(output(r, access, Some(Selection::Fixed(bits)), ls));
                }
                if extra {
                    emit(output(
                        r,
                        Access::ConditionalRead,
                        Some(Selection::VectorTail { first: common * 8 }),
                        ls,
                    ));
                }
            }
        }
    }
}

impl PredicateSlice {
    // An unknown index can test any element. If the predicates coincide, the only
    // bit which could prevent a full copy is itself read on every path.
    fn test(
        self,
        vl: u32,
        index: Option<u32>,
        tied: bool,
        values: &impl RegisterValues,
    ) -> (Option<u32>, Option<bool>) {
        let read = |bit| {
            values
                .read(RegisterInput::Predicate {
                    register: self.register,
                    bit,
                })
                .map(|v| v & 1 != 0)
        };
        if let Some(i) = index {
            let bit = self.bit(vl, i).unwrap();
            return (Some(bit), read(bit));
        }
        let mut any = false;
        let mut missing = 0;
        let mut last = 0;
        for bit in (0..vl).step_by(usize::from(self.element.element_bytes())) {
            let v = read(bit);
            any |= v != Some(false);
            if v != Some(true) {
                missing += 1;
                last = bit;
            }
            if any && missing > u32::from(tied) {
                return (None, None);
            }
        }
        (
            (tied && missing == 1).then_some(last),
            (!any || missing == 0).then_some(any),
        )
    }
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn predicate_slice(&self) -> Option<impl Iterator<Item = RegisterAccess>> {
        use Access::{ConditionalRead, Read, Write};
        let inst = self.instruction;
        let Operand::PredicateSlice(s) = inst.operand(2)? else {
            return None;
        };
        let (Some(Operand::Register(d)), Some(Operand::Register(n))) =
            (inst.operand(0), inst.operand(1))
        else {
            unreachable!()
        };
        let tied = s.register == n.register;
        let vl = self.env.vl_bytes;
        let lengths = VectorLengths::current(vl);
        let input = s.index.root()?;
        let index = self
            .values
            .read(RegisterInput::Register(input))
            .map(|v| v as u32);
        let test = s.test(vl.unwrap_or(MIN_PL), index, tied, &self.values);
        let fixed = |first, size| {
            Selection::Fixed(Runs {
                first,
                size,
                stride: 0,
                count: 1,
            })
        };
        let index_bits = match vl {
            Some(n) => fixed(0, (n / u32::from(s.element.element_bytes())).ilog2()),
            None => Selection::VectorIndex(s.element),
        };
        let role = |register, access, bits, lengths| RegisterAccess {
            storage: Storage::Register(register),
            access,
            bits,
            lengths,
        };
        let selected = move |len| {
            let (bit, condition) = if vl.is_some() || len == MIN_PL {
                test
            } else if let Some(i) = index {
                let bit = s.bit(len, i);
                (bit, if bit == test.0 { test.1 } else { None })
            } else {
                (None, None)
            };
            if tied && condition == Some(true) {
                (None, condition)
            } else {
                (bit, condition)
            }
        };
        let controls = lengths
            .groups(move |n| {
                let (bit, condition) = selected(n);
                if tied && condition == Some(true) {
                    (Read, None)
                } else if let Some(bit) = bit {
                    (Read, Some(fixed(bit, 1)))
                } else if tied && condition.is_none() {
                    (ConditionalRead, None)
                } else {
                    (
                        ConditionalRead,
                        Predicate::governing(vl, u32::from(s.element.element_bytes())),
                    )
                }
            })
            .map(move |(ls, (access, bits))| role(s.register, access, bits, ls));
        let copies = lengths
            .groups(move |len| {
                let (bit, condition) = selected(len);
                if !tied {
                    return (condition != Some(false)).then_some((
                        if condition.is_some() {
                            Read
                        } else {
                            ConditionalRead
                        },
                        None,
                    ));
                }
                bit.filter(|_| condition.is_none())
                    .map(|b| (ConditionalRead, Some(b)))
            })
            .flat_map(move |(ls, action)| {
                let mut prefix = None;
                let mut tail = None;
                if let Some((access, except)) = action {
                    if let Some(bit) = except {
                        if bit > 0 {
                            prefix = Some(role(n.register, access, Some(fixed(0, bit)), ls));
                        }
                        let first = bit + 1;
                        let rest = VectorLengths(ls.0 & VectorLengths::above(first).0);
                        if rest.0 != 0 {
                            let bits = vl
                                .map_or(Selection::PredicateBits { first, stride: 1 }, |n| {
                                    fixed(first, n - first)
                                });
                            tail = Some(role(n.register, access, Some(bits), rest));
                        }
                    } else {
                        prefix = Some(role(n.register, access, None, ls));
                    }
                }
                prefix.into_iter().chain(tail)
            });
        Some(
            core::iter::once(role(input, Read, Some(index_bits), lengths))
                .chain(controls)
                .chain(copies)
                .chain([role(d.register, Write, None, lengths)]),
        )
    }
}

pub(in crate::aarch64) enum Ffr {
    Read(Register, Option<Register>),
    Write(Option<Register>),
}

impl<V: RegisterValues> Effects<'_, V> {
    pub(super) fn ffr(&self) -> Option<impl Iterator<Item = RegisterAccess> + use<V>> {
        let action = super::generated::registers::ffr(self.instruction)?;
        let vl = self.env.vl_bytes;
        use Access::*;
        use Storage::Register as Reg;
        let (src, dest, guard) = match action {
            Ffr::Read(d, p) => (Some(Storage::Ffr), Reg(d), p),
            Ffr::Write(n) => (n.map(Reg), Storage::Ffr, None),
        };
        let mask = guard.map(|p| Predicate::mask(&self.values, p, vl.unwrap_or(MIN_PL), 1, 0));
        let lengths = VectorLengths::current(vl);
        let mut first = 0;
        let mut source = src;
        let reads = core::iter::from_fn(move || {
            let storage = source?;
            let (access, bits) = if let Some(ref p) = mask {
                if let Some((certain, run)) = p.selected(vl.unwrap_or(MIN_PL), 0, 1, 1, true, first)
                {
                    first = run.first + (run.count - 1) * run.stride + run.size;
                    (
                        if certain { Read } else { ConditionalRead },
                        Some(Selection::Fixed(run)),
                    )
                } else if vl.is_none() {
                    source = None;
                    (
                        ConditionalRead,
                        Some(Selection::PredicateBits {
                            first: MIN_PL,
                            stride: 1,
                        }),
                    )
                } else {
                    return None;
                }
            } else {
                source = None;
                (Read, None)
            };
            Some(RegisterAccess {
                storage,
                access,
                lengths: if matches!(bits, Some(Selection::PredicateBits { .. })) {
                    VectorLengths::above(MIN_PL)
                } else {
                    lengths
                },
                bits,
            })
        });
        Some(
            guard
                .map(|r| RegisterAccess {
                    lengths,
                    storage: Reg(r),
                    access: Read,
                    bits: None,
                })
                .into_iter()
                .chain(reads)
                .chain([RegisterAccess {
                    lengths,
                    storage: dest,
                    access: Write,
                    bits: None,
                }]),
        )
    }
}

pub(super) enum Predicate {
    Mask { set: Plane, clear: Plane },
    Counter { min: u32, max: u32 },
}

/// Merge equal PN source ranges while walking each supported VL in bit order.
#[derive(Default)]
pub(super) struct CounterLanes([u16; LENGTHS.len()]);

impl CounterLanes {
    pub(super) fn next(
        &mut self,
        predicate: &Predicate,
        member: u8,
        step: u32,
        active: bool,
    ) -> Option<(VectorLengths, Access, Runs)> {
        let (lengths, certain, r) = self.selection(predicate, member, 1, step, active)?;
        let unit = 8 * step;
        Some((
            lengths,
            if certain {
                Access::Read
            } else {
                Access::ConditionalRead
            },
            Runs {
                first: r.first * unit,
                size: r.size * unit,
                stride: r.stride * unit,
                count: r.count,
            },
        ))
    }

    pub(super) fn selection(
        &mut self,
        predicate: &Predicate,
        member: u8,
        vectors: u8,
        step: u32,
        active: bool,
    ) -> Option<(VectorLengths, bool, Runs)> {
        let mut next: Option<(bool, Runs)> = None;
        let mut lengths = 0;
        for (i, vl) in LENGTHS.into_iter().enumerate() {
            let span = vl * u32::from(vectors);
            let first = u32::from(self.0[i]);
            if first >= span / step {
                continue;
            }
            let Some(part) = predicate
                .at_length(vl)
                .selected(span, member, step, 1, active, first)
            else {
                self.0[i] = (span / step) as u16;
                continue;
            };
            if next.is_none_or(|(_, r)| part.1.first < r.first) {
                next = Some(part);
                lengths = 0;
            }
            if next == Some(part) {
                lengths |= 1 << i;
            }
        }
        let (certain, r) = next?;
        let end = r.first + (r.count - 1) * r.stride + r.size;
        for (i, first) in self.0.iter_mut().enumerate() {
            if lengths & (1 << i) != 0 {
                *first = end as u16;
            }
        }
        Some((VectorLengths(lengths), certain, r))
    }
}

impl Predicate {
    fn grouped(&self, elements: u32, lanes: u32) -> Self {
        let mut set = Plane::default();
        let mut clear = set;
        for g in 0..elements / lanes {
            let mut active = Some(false);
            for j in g * lanes..(g + 1) * lanes {
                active = choose(self.state(j), Some(true), active);
                if active == Some(true) {
                    break;
                }
            }
            if let Some(v) = active {
                let plane = if v { &mut set } else { &mut clear };
                plane[g as usize / 64] |= 1 << (g % 64);
            }
        }
        Self::Mask { set, clear }
    }

    pub(super) fn vector(
        &self,
        register: Register,
        vl: Option<u32>,
        step: u32,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        self.vector_bits(register, vl, step, true, false, emit);
    }

    pub(super) fn pair(
        &self,
        register: Register,
        vl: Option<u32>,
        step: u32,
        left: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        self.pairwise(left)
            .vector_bits(register, vl, step, true, left, emit);
    }

    pub(super) fn vector_bits(
        &self,
        register: Register,
        vl: Option<u32>,
        step: u32,
        active: bool,
        even: bool,
        emit: &mut impl FnMut(RegisterAccess),
    ) {
        let unit = step * 8;
        let mut first = 0;
        let storage = Storage::Register(register);
        while let Some((certain, bits)) =
            self.selected(vl.unwrap_or(MIN_PL), 0, step, unit, active, first)
        {
            first = (bits.first + bits.stride * (bits.count - 1) + bits.size) / unit;
            emit(RegisterAccess {
                storage,
                access: if certain {
                    Access::Read
                } else {
                    Access::ConditionalRead
                },
                bits: Some(Selection::Fixed(bits)),
                lengths: VectorLengths::current(vl),
            });
        }
        if vl.is_none() {
            let lengths = VectorLengths::above(MIN_PL);
            if even {
                for (offset, access) in [(0, Access::Read), (unit, Access::ConditionalRead)] {
                    emit(RegisterAccess {
                        storage,
                        access,
                        bits: Some(Selection::Elements {
                            first: MIN_PL * 8 + offset,
                            size: unit,
                            stride: 2 * unit,
                        }),
                        lengths,
                    });
                }
            } else {
                emit(RegisterAccess {
                    storage,
                    access: Access::ConditionalRead,
                    bits: Some(Selection::VectorTail { first: MIN_PL * 8 }),
                    lengths,
                });
            }
        }
    }

    pub(super) fn state(&self, lane: u32) -> Option<bool> {
        let Self::Mask { set, clear } = self else {
            unreachable!()
        };
        let j = (lane / 64) as usize;
        let b = 1 << (lane % 64);
        ((set[j] | clear[j]) & b != 0).then_some(set[j] & b != 0)
    }
    pub(super) fn after_first(&self) -> Self {
        let Self::Mask { mut set, mut clear } = *self else {
            unreachable!()
        };
        set[0] &= !1;
        clear[0] |= 1;
        Self::Mask { set, clear }
    }
    fn pairwise(&self, left: bool) -> Self {
        let Self::Mask { set, clear } = self else {
            unreachable!()
        };
        const EVEN: u64 = u64::MAX / 3;
        if left {
            // Even outputs always consume their old value. Odd inputs also supply the even result.
            let left = |yes: u64, no: u64| EVEN | ((yes & EVEN) << 1) | (no & !EVEN);
            Self::Mask {
                set: core::array::from_fn(|i| left(set[i], clear[i])),
                clear: core::array::from_fn(|i| !left(!clear[i], !set[i])),
            }
        } else {
            let right = |bits: u64| (bits & !EVEN) | ((bits & !EVEN) >> 1);
            Self::Mask {
                set: set.map(right),
                clear: clear.map(right),
            }
        }
    }

    fn partners(&self, count: u32, group: u32, extra: bool) -> (u64, u64) {
        let Self::Mask { set, clear } = self else {
            unreachable!()
        };
        let mut possible = if extra { u64::MAX } else { 0 };
        let mut certain = 0;
        for block in 0..count.div_ceil(64) as usize {
            certain |= set[block];
            possible |= !clear[block] & (u64::MAX >> (64 - (count - block as u32 * 64).min(64)));
        }
        let repeat = |mut bits: u64| {
            let mut shift = group;
            while shift < 64 {
                bits |= bits.rotate_left(shift);
                shift *= 2;
            }
            bits
        };
        (repeat(certain), repeat(possible))
    }

    fn paired(&self, (certain, possible): (u64, u64), dot: u32) -> Self {
        let Self::Mask { set, clear } = self else {
            unreachable!()
        };
        // A floating dot evaluates all enabled inputs of a group containing a pair.
        let expand = |mut bits: u64| {
            let mut n = 1;
            while n < dot {
                let low = u64::MAX / ((1 << n) + 1);
                bits |= ((bits & low) << n) | ((bits & !low) >> n);
                n *= 2;
            }
            bits
        };
        Self::Mask {
            set: set.map(|v| v & expand(v & certain)),
            clear: clear.map(|v| v | !expand(!v & possible)),
        }
    }

    fn union(&mut self, other: &Self) {
        let (Self::Mask { set, clear }, Self::Mask { set: b, clear: c }) = (self, other) else {
            unreachable!()
        };
        for j in 0..set.len() {
            set[j] |= b[j];
            clear[j] &= c[j];
        }
    }

    pub(super) fn has_values(&self) -> bool {
        match self {
            Self::Mask { set, clear } => set.iter().chain(clear).any(|&v| v != 0),
            Self::Counter { min, max } => *min != 0 || *max != Self::counter_mask(MAX_PL),
        }
    }

    pub(super) fn governing(vl: Option<u32>, stride: u32) -> Option<Selection> {
        if stride == 1 {
            return None;
        }
        Some(match vl {
            Some(n) => Selection::Fixed(Runs {
                first: 0,
                size: 1,
                stride,
                count: n / stride,
            }),
            None => Selection::PredicateBits { first: 0, stride },
        })
    }

    pub(super) fn possible(&self, lane: u32) -> bool {
        let Self::Mask { clear, .. } = self else {
            unreachable!()
        };
        clear[lane as usize / 64] & (1 << (lane % 64)) == 0
    }

    pub(super) fn mask(
        values: &impl RegisterValues,
        register: Register,
        vl: u32,
        step: u32,
        first: u32,
    ) -> Self {
        // Both arms use the same predicate. Ask once per controlling bit, including unknowns.
        let mut set = Plane::default();
        let mut clear = set;
        for lane in first / step..vl / step {
            let bit = lane * step;
            if let Some(v) = values.read(RegisterInput::Predicate { register, bit }) {
                let plane = if v & 1 != 0 { &mut set } else { &mut clear };
                plane[lane as usize / 64] |= 1 << (lane % 64);
            }
        }
        Self::Mask { set, clear }
    }

    pub(super) fn counter(
        values: &impl RegisterValues,
        register: Register,
        vl: Option<u32>,
        data: bool,
    ) -> Self {
        let mut min = 0;
        let mut max = 0;
        for bit in (0..=(vl.unwrap_or(MAX_PL) * 4).ilog2()).chain([15]) {
            if bit == 4 && (!data || max == 0) {
                break;
            }
            match values
                .read(RegisterInput::Predicate { register, bit })
                .map(|v| v & 1)
            {
                Some(0) => continue,
                Some(_) => min |= 1 << bit,
                None => (),
            }
            max |= 1 << bit;
        }
        Self::Counter { min, max }
    }

    // The count field ends at floor(log2(4 * PL)); bit 15 is always the inversion bit.
    fn counter_mask(vl: u32) -> u32 {
        0x8000 | (vl * 8 - 1)
    }

    fn at_length(&self, vl: u32) -> Self {
        let Self::Counter { min, max } = self else {
            unreachable!()
        };
        let mask = Self::counter_mask(vl);
        Self::Counter {
            min: min & mask,
            max: max & mask,
        }
    }

    pub(super) fn activity(&self, vl: u32, count: u32, step: u32) -> Option<bool> {
        match self {
            Self::Counter { .. } => self.at_length(vl).any(vl * count, step),
            Self::Mask { .. } => self.any(vl, step),
        }
    }

    fn nonempty_tag(&self) -> Option<bool> {
        match *self {
            Self::Counter { min, max } if min & 15 != 0 || max & 15 == 0 => Some(min & 15 != 0),
            _ => None,
        }
    }

    pub(super) fn counter_read(
        register: Register,
        mask: Option<&Self>,
        vl: Option<u32>,
        index: u32,
    ) -> Option<RegisterAccess> {
        let access = match mask.and_then(Self::nonempty_tag) {
            Some(false) if index != 0 => return None,
            None if index != 0 => Access::ConditionalRead,
            _ => Access::Read,
        };
        let bits = match index {
            0 => Selection::Fixed(Runs {
                first: 0,
                size: 4,
                count: 1,
                stride: 0,
            }),
            1 => match vl {
                Some(n) => Selection::Fixed(Runs {
                    first: 4,
                    size: (n * 4).ilog2() - 3,
                    stride: 0,
                    count: 1,
                }),
                None => Selection::CounterCount,
            },
            2 => Selection::Fixed(Runs {
                first: 15,
                size: 1,
                count: 1,
                stride: 0,
            }),
            _ => return None,
        };
        Some(RegisterAccess {
            lengths: VectorLengths::current(vl),
            storage: Storage::Register(register),
            access,
            bits: Some(bits),
        })
    }

    // A fixed tag and inversion select a prefix or suffix. Its endpoints suffice
    // for both lane coverage and the existence of any active address.
    fn counters(min: u32, max: u32, mut visit: impl FnMut(u32, u32, bool)) {
        if min & 15 == 0 {
            visit(1, 0, false);
        }
        for spacing in [1u32, 2, 4, 8] {
            if min & (spacing - 1) != 0 {
                break;
            }
            if max & spacing == 0 {
                continue;
            }
            let mask = 0x7fff & !(2 * spacing - 1);
            for invert in (min >> 15)..=(max >> 15) {
                visit(spacing, (min & mask) / 2, invert != 0);
                if (min ^ max) & mask != 0 {
                    visit(spacing, (max & mask) / 2, invert != 0);
                }
            }
        }
    }

    fn counter_bits(min: u32, max: u32, base: u32, step: u32) -> (u64, u64) {
        let mut set = u64::MAX;
        let mut clear = u64::MAX;
        Self::counters(min, max, |spacing, end, invert| {
            let stride = (spacing / step).max(1);
            let positions = u64::MAX / ((1 << stride) - 1);
            let count = end.saturating_sub(base).div_ceil(step);
            let mask = !u64::MAX.checked_shl(count).unwrap_or(0);
            let active = positions & if invert { !mask } else { mask };
            set &= active;
            clear &= !active;
        });
        (set, clear)
    }

    pub(super) fn any(&self, vl: u32, step: u32) -> Option<bool> {
        match self {
            Self::Mask { set, clear } => {
                if set.iter().any(|&v| v != 0) {
                    return Some(true);
                }
                (clear.iter().map(|v| v.count_ones()).sum::<u32>() == vl / step).then_some(false)
            }
            Self::Counter { min, max } => {
                let mut any = false;
                let mut all = true;
                Self::counters(*min, *max, |spacing, end, invert| {
                    let active = if invert {
                        end <= vl - spacing.max(step)
                    } else {
                        end != 0
                    };
                    any |= active;
                    all &= active;
                });
                (any == all).then_some(all)
            }
        }
    }

    pub(super) fn inactive(&self, vl: u32, step: u32) -> Option<bool> {
        let Self::Mask { set, clear } = self else {
            unreachable!()
        };
        if clear.iter().any(|&x| x != 0) {
            return Some(true);
        }
        (set.iter().map(|x| x.count_ones()).sum::<u32>() == vl / step).then_some(false)
    }

    pub(super) fn block(&self, vl: u32, member: u8, element: u32, block: u32) -> (u64, u64) {
        match self {
            Self::Mask { set, clear } => (set[block as usize], clear[block as usize]),
            Self::Counter { min, max } => Self::counter_bits(
                *min,
                *max,
                u32::from(member) * vl + block * 64 * element,
                element,
            ),
        }
    }

    pub(super) fn active_lanes(
        &self,
        vl: u32,
        member: u8,
        element: u32,
    ) -> impl Iterator<Item = (Access, Runs)> {
        let n = vl / element;
        Coverage::sequence((0..n.div_ceil(128)).map(move |i| {
            let mut chunk = Coverage::default();
            for block in 2 * i..(2 * i + 2).min(n.div_ceil(64)) {
                let (set, clear) = self.block(vl, member, element, block);
                let valid = u64::MAX >> (64 - (n - block * 64).min(64));
                let lanes = Coverage::all((valid & set).into())
                    .together(Coverage::all((valid & !clear).into()).when(None));
                chunk = chunk.together(lanes.shifted((block & 1) * 64));
            }
            chunk
        }))
    }

    pub(super) fn selected(
        &self,
        vl: u32,
        member: u8,
        element: u32,
        unit: u32,
        active: bool,
        first: u32,
    ) -> Option<(bool, Runs)> {
        let n = vl / element;
        for block in first / 64..n.div_ceil(64) {
            let start = block * 64;
            let (yes, no) = self.block(vl, member, element, block);
            let (take, skip) = if active { (yes, no) } else { (no, yes) };
            let remaining = (u64::MAX >> (64 - (n - start).min(64)))
                & (u64::MAX << first.saturating_sub(start));
            let possible = remaining & !skip;
            if possible == 0 {
                continue;
            }
            let certain = possible.isolate_lowest_one() & take != 0;
            let other = if certain {
                possible & !take
            } else {
                possible & take
            };
            let chunk = possible & other.isolate_lowest_one().wrapping_sub(1);
            let r = Runs::from_mask(chunk.into()).next()?;
            return Some((
                certain,
                Runs {
                    first: (r.first + start) * unit,
                    size: r.size * unit,
                    stride: r.stride * unit,
                    count: r.count,
                },
            ));
        }
        None
    }
}
