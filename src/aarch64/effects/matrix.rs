use super::predicate::{MIN_PL, Predicate};
use super::ranges::{Access, Coverage, RegisterAccess, Selection, VectorLengths};
use super::{Effects, RegisterInput, RegisterValues, Storage, generated};
use crate::aarch64::{Arrangement, Operand, RegList, RegOperand, Register, Runs, Tile, Zt0};

#[derive(Default)]
struct Sources {
    whole: u32,
    required: u32,
    part: Option<(Register, Coverage)>,
}

impl Sources {
    fn add(&mut self, r: Register, enabled: Option<bool>) {
        self.whole |= 1 << r.number();
        if enabled == Some(true) {
            self.required |= 1 << r.number();
        }
    }

    fn emit(self, lengths: VectorLengths, mut emit: impl FnMut(RegisterAccess)) {
        let mut whole = self.whole;
        if let Some((r, mut bits)) = self.part {
            let bit = 1 << r.number();
            if self.required & bit == 0 {
                if whole & bit != 0 {
                    bits = bits.together(Coverage::optional(128));
                    whole &= !bit;
                }
                for term in bits.accesses(Storage::Register(r), false, lengths) {
                    super::simd::repeat(term, 0, &mut emit);
                }
            }
        }
        while whole != 0 {
            let bit = whole.isolate_lowest_one();
            let r = Register::new(crate::aarch64::RegisterClass::Z, bit.trailing_zeros() as u8)
                .unwrap();
            emit(RegisterAccess {
                storage: Storage::Register(r),
                lengths,
                bits: None,
                access: if self.required & bit != 0 {
                    Access::Read
                } else {
                    Access::ConditionalRead
                },
            });
            whole ^= bit;
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::aarch64) enum Matrix {
    Transfer,
    Slice {
        read: bool,
        write: bool,
        half: Option<u8>,
    },
    Add {
        horizontal: bool,
    },
}

// Low nibble: selected source elements. High nibble: tested control bits.
#[derive(Clone, Copy, Default)]
struct Choices {
    every: u8,
    some: u8,
    changes: [u8; 4],
}

impl Choices {
    // Each ternary digit denotes an unknown, clear or set control bit. The
    // last row is used when no data element overlaps the control field.
    const fn table<const ROWS: usize, const STATES: usize>() -> [[Self; STATES]; ROWS] {
        let width = ROWS - 1;
        let mut table = [[Self {
            every: 0,
            some: 0,
            changes: [0; 4],
        }; STATES]; ROWS];
        let mut alias = 0;
        while alias < ROWS {
            let mut reads = [0u8; 16];
            let mut value = 0u32;
            while value < 1 << width {
                let mut used = 0;
                let mut j = 0;
                while j < width && used < width / 2 {
                    reads[value as usize] |= 16 << j;
                    if value & (1 << j) != 0 {
                        reads[value as usize] |= 1 << j;
                        used += 1;
                        if j == alias {
                            reads[value as usize] |= ((1 << width) - 1) << 4;
                        }
                    }
                    j += 1;
                }
                value += 1;
            }
            let mut state = 0;
            while state < STATES {
                let mut known = 0;
                let mut ones = 0;
                let mut j = 0;
                while j < width {
                    let trit = state / 3usize.pow(j as u32) % 3;
                    if trit != 0 {
                        known |= 1 << j;
                    }
                    if trit == 2 {
                        ones |= 1 << j;
                    }
                    j += 1;
                }
                let row = &mut table[alias][state];
                row.every = u8::MAX;
                let mut v = 0;
                while v < 1 << width {
                    if v & known == ones {
                        row.every &= reads[v];
                        row.some |= reads[v];
                        let mut j = 0;
                        while j < width {
                            row.changes[j] |= reads[v] ^ reads[v ^ (1 << j)];
                            j += 1;
                        }
                    }
                    v += 1;
                }
                state += 1;
            }
            alias += 1;
        }
        table
    }

    #[inline]
    fn resolve<const N: usize>(
        table: &[Self; N],
        covered: u8,
        mut read: impl FnMut(u32) -> Option<u64>,
    ) -> Self {
        let mut state = 0;
        for (j, weight) in [1, 3, 9, 27].into_iter().enumerate() {
            if table[state].changes[j] & !covered != 0
                && let Some(value) = read(j as u32)
            {
                state += weight * (1 + (value as usize & 1));
            }
        }
        table[state]
    }
}

impl<V: RegisterValues> Effects<'_, V> {
    fn sparse(
        &self,
        tile: Tile,
        pair: RegList,
        right: Register,
        control: RegOperand,
        [lhs, rhs]: [Option<bool>; 2],
        mut emit: impl FnMut(RegisterAccess),
    ) {
        let bytes = u32::from(pair.first.arrangement().unwrap().element_bytes());
        let width = u32::from(tile.element().element_bytes());
        let lanes = width / bytes;
        let field = (2 * lanes).min(4);
        const PAIRS: [[Choices; 9]; 3] = Choices::table();
        const QUADS: [[Choices; 81]; 5] = Choices::table();
        let index = u32::from(control.index().unwrap());
        let k = control.register;
        let lengths = VectorLengths::current(self.env.vl_bytes);
        let read = |r| RegisterAccess {
            storage: Storage::Register(r),
            access: Access::Read,
            lengths,
            bits: None,
        };
        let registers = [
            pair.first.register,
            pair.registers().nth(1).unwrap().register,
        ];
        let alias = registers.iter().position(|&r| r == k);
        let covered_right = rhs == Some(true);
        if covered_right || !registers.contains(&right) && right != k {
            emit(RegisterAccess {
                access: if covered_right {
                    Access::Read
                } else {
                    Access::ConditionalRead
                },
                ..read(right)
            });
        }
        let visible = self.env.vl_bytes.unwrap_or(super::predicate::MIN_PL) * 8;
        let occupied = registers
            .iter()
            .position(|&r| r == right)
            .map_or(0u8, |r| ((1 << lanes) - 1) << (r as u32 * lanes));
        let initial = if covered_right { occupied } else { 0 };
        let mut certain = initial;
        let mut possible = occupied;
        let mut controls = [Coverage::default();
            (generated::registers::LENGTHS.last().copied().unwrap() as usize).div_ceil(64)];
        let mut prefix = 0;
        let mut unknown = true;
        for vl in lengths.iter() {
            let count = 2 * vl / bytes;
            let start = index * count;
            // With index zero a longer vector extends exactly the preceding control segment.
            if index != 0 {
                controls.fill(Coverage::default());
                certain = initial;
                possible = occupied;
                unknown = true;
            }
            for base in (prefix..count).step_by(field as usize) {
                let first = start + base;
                let slot = base % (2 * lanes);
                // The entire control field lies in one data element. Reading that
                // element can cover a test skipped on the very same path.
                let mut covered = (certain >> slot) & ((1 << field) - 1);
                let mut row = field;
                if k == right && covered_right {
                    covered |= 0xf0;
                } else if let Some(r) = alias
                    && lhs == Some(true)
                {
                    let source = r as u32 * lanes + first / (8 * bytes) % lanes;
                    if certain & (1 << source) != 0 {
                        covered |= 0xf0;
                    } else if (slot..slot + field).contains(&source) {
                        row = source - slot;
                    }
                }
                let value = |j| {
                    let bit = first + j;
                    if bit >= visible {
                        return None;
                    }
                    self.values.read(RegisterInput::Vector { register: k, bit })
                };
                let cases = if field == 2 {
                    Choices::resolve(&PAIRS[row as usize], covered, value)
                } else {
                    Choices::resolve(&QUADS[row as usize], covered, value)
                };
                if lhs == Some(true) {
                    certain |= (cases.every & 15) << slot;
                }
                possible |= (cases.some & 15) << slot;
                let tested = Coverage::all(u128::from(cases.every >> 4))
                    .together(Coverage::all(u128::from(cases.some >> 4)).when(None));
                let chunk = &mut controls[(base / 128) as usize];
                *chunk = chunk.together(tested.shifted(base % 128));
                unknown &= cases.every & 15 == 0 && cases.some & 15 == (1 << field) - 1;
            }
            if index == 0 {
                prefix = count;
            }
            let lengths = VectorLengths::current(Some(vl));
            if unknown && (alias.is_none() || k == right) && (k != right || covered_right) {
                for r in registers {
                    if r != right || !covered_right {
                        emit(RegisterAccess {
                            access: Access::ConditionalRead,
                            lengths,
                            ..read(r)
                        });
                    }
                }
                if k != right {
                    for (access, first) in [
                        (Access::Read, start),
                        (Access::ConditionalRead, start + field / 2),
                    ] {
                        emit(RegisterAccess {
                            access,
                            lengths,
                            bits: Some(Selection::Fixed(Runs {
                                first,
                                size: field / 2,
                                stride: field,
                                count: count / field,
                            })),
                            ..read(k)
                        });
                    }
                }
                continue;
            }
            for (side, r) in registers
                .into_iter()
                .chain(alias.is_none().then_some(k))
                .enumerate()
            {
                if r == right && covered_right {
                    continue;
                }
                let mut data = if r == right {
                    Coverage::optional(128)
                } else {
                    Coverage::default()
                };
                if side < 2 {
                    for j in 0..lanes {
                        let lo = j * bytes * 8;
                        let bits = Coverage::lanes(lo, lo + bytes * 8, width * 8, 128);
                        let bit = 1 << (side as u32 * lanes + j);
                        data =
                            data.together(bits.when(
                                ((certain ^ possible) & bit == 0).then_some(certain & bit != 0),
                            ));
                    }
                }
                let chunks = (0..vl / 16).map(|chunk| {
                    let first = chunk * 128;
                    let mut bits = data;
                    if r == k && first < start + count && first + 128 > start {
                        let offset = first.saturating_sub(start);
                        let local = start.saturating_sub(first);
                        let mask = controls[(offset / 128) as usize];
                        bits = bits.together(mask.shifted(local));
                    }
                    bits
                });
                for (access, run) in Coverage::sequence(chunks) {
                    emit(RegisterAccess {
                        storage: Storage::Register(r),
                        access,
                        lengths,
                        bits: Some(Selection::Fixed(run)),
                    });
                }
            }
        }
    }

    fn slices(
        &self,
        read: bool,
        write: bool,
        half: Option<u8>,
        absent: u32,
        mut emit: impl FnMut(RegisterAccess),
    ) {
        use Access::*;
        let mut ops = self.instruction.operands();
        let first = ops.next().unwrap();
        let extracting = !matches!(first, Operand::ArraySlice(_) | Operand::TileSlice(_));
        let slice = if extracting {
            ops.next_back().unwrap()
        } else {
            first
        };
        let (index, count, span, region) = match slice {
            Operand::ArraySlice(s) => (
                s.index,
                s.count,
                s.count * s.groups,
                Selection::ArraySlice {
                    slice: s,
                    svl: self.env.svl_bytes,
                },
            ),
            Operand::TileSlice(s) => (
                s.index,
                s.count,
                s.count * s.tile.element().element_bytes(),
                Selection::Slices(s),
            ),
            _ => unreachable!(),
        };
        let vl = self.env.vl_bytes;
        let mut lengths = VectorLengths::current(vl);
        lengths.0 &= VectorLengths::above(u32::from(span) - 1).0;
        if lengths.0 == 0 {
            return;
        }
        let role = |storage, access, bits| RegisterAccess {
            storage,
            access,
            bits,
            lengths,
        };
        let mut enabled = None;
        if let Operand::TileSlice(s) = slice
            && ops.len() == 1 + usize::from(!extracting)
        {
            let Operand::Register(p) = ops.next().unwrap() else {
                unreachable!()
            };
            let Operand::Register(z) = (if extracting {
                first
            } else {
                ops.next().unwrap()
            }) else {
                unreachable!()
            };
            let step = u32::from(s.tile.element().element_bytes());
            let common = vl.unwrap_or(MIN_PL);
            emit(role(
                Storage::Register(p.register),
                Read,
                Predicate::governing(vl, step),
            ));
            let mask = Predicate::mask(&self.values, p.register, common, step, 0);
            mask.vector_bits(z.register, vl, step, !extracting, false, &mut emit);
            if extracting {
                emit(role(Storage::Register(z.register), Write, None));
                enabled = Some(mask.any(common, step));
            }
            let mut start = 0;
            while let Some((certain, r)) = mask.selected(common, 0, step, 1, extracting, start) {
                let bits = Selection::TileElements {
                    slice: s,
                    first: r.first,
                    count: Some(r.size),
                    svl: vl,
                };
                emit(role(
                    Storage::Za,
                    if certain { Read } else { ConditionalRead },
                    Some(bits),
                ));
                start = r.first + r.size;
            }
            if vl.is_none() {
                let tail = Selection::TileElements {
                    slice: s,
                    first: common / step,
                    count: None,
                    svl: None,
                };
                emit(RegisterAccess {
                    lengths: VectorLengths::above(common),
                    ..role(Storage::Za, ConditionalRead, Some(tail))
                });
            }
        } else {
            if read {
                emit(role(Storage::Za, Read, Some(region)));
            }
            let kind = generated::registers::product(self.instruction.code());
            if let Operand::ArraySlice(s) = slice {
                self.product_controls(
                    kind,
                    s.element == Some(Arrangement::H),
                    Some(true),
                    lengths,
                    absent,
                    &mut emit,
                );
            }
            let mut sources = Sources::default();
            let enabled = kind.sources(&self.values);
            for (j, op) in extracting
                .then_some(first)
                .into_iter()
                .chain(ops)
                .enumerate()
            {
                let active = enabled.get(j).copied().unwrap_or(Some(true));
                let group = op.group();
                for r in group.registers() {
                    if extracting {
                        emit(role(Storage::Register(r.register), Write, None));
                        continue;
                    }
                    if let Some(index) = r.index() {
                        let Operand::ArraySlice(s) = slice else {
                            unreachable!()
                        };
                        let element = if matches!(kind, super::float::Product::ScaledArray) {
                            Arrangement::S
                        } else if count == 1 {
                            s.element.unwrap()
                        } else {
                            r.arrangement().unwrap()
                        };
                        let size = if half.is_some() {
                            16
                        } else {
                            u32::from(element.element_bytes()) * 8
                        };
                        let first = u32::from(half.map_or(index, |p| index * 2 + p)) * size;
                        sources.part =
                            Some((r.register, Coverage::range(first, size).when(active)));
                    } else {
                        sources.add(r.register, active);
                    }
                }
            }
            sources.emit(lengths, &mut emit);
        }
        for n in lengths.iter() {
            let size = (n / u32::from(span)).ilog2();
            let needed = match enabled {
                Some(Some(false)) if n == vl.unwrap_or(MIN_PL) => continue,
                Some(None | Some(false)) => ConditionalRead,
                _ => Read,
            };
            if size != 0 {
                emit(RegisterAccess {
                    storage: index.storage(self.env).unwrap(),
                    lengths: VectorLengths::current(Some(n)),
                    access: needed,
                    bits: Some(Selection::Fixed(Runs {
                        first: count.ilog2(),
                        size,
                        stride: 0,
                        count: 1,
                    })),
                });
            }
        }
        if write {
            emit(role(Storage::Za, Write, Some(region)));
        }
    }

    pub(super) fn matrix_transfer(
        &self,
        op: Matrix,
        mut emit: impl FnMut(RegisterAccess),
        absent: u32,
    ) {
        use Access::{Read, Write};
        use Storage::{Za, Zt0 as Table};
        let env = self.env;
        let lengths = VectorLengths::current(env.vl_bytes);
        let role = |storage, access, bits| RegisterAccess {
            storage,
            access,
            bits,
            lengths,
        };
        let fixed = |first, size| {
            Some(Selection::Fixed(Runs {
                first,
                size,
                stride: 0,
                count: 1,
            }))
        };
        let mut operands = self.instruction.operands();
        match op {
            Matrix::Slice { read, write, half } => {
                return self.slices(read, write, half, absent, emit);
            }
            Matrix::Add { horizontal } => {
                let Some(Operand::Tile(tile)) = operands.next() else {
                    unreachable!()
                };
                let mut next = || match operands.next().unwrap() {
                    Operand::Register(r) => r.register,
                    _ => unreachable!(),
                };
                let (a, b, z) = (next(), next(), next());
                let step = u32::from(tile.element().element_bytes());
                let region = Some(Selection::tile(tile, env.svl_bytes));
                emit(role(Za, Read, region));
                emit(role(Za, Write, region));
                self.tile_add(if horizontal { [b, a] } else { [a, b] }, z, step, emit);
                return;
            }
            Matrix::Transfer => (),
        }
        match (operands.next(), operands.next()) {
            (Some(Operand::TileMask(mask)), None) => {
                for tile in mask.tiles() {
                    emit(role(Za, Write, Some(Selection::tile(tile, env.svl_bytes))));
                }
            }
            (Some(Operand::Tile(tile)), Some(first)) => {
                let kind = generated::registers::product(self.instruction.code());
                let region = Some(Selection::tile(tile, env.svl_bytes));
                emit(role(Za, Read, region));
                let second = operands.next().unwrap();
                let third = operands.next();
                if let Some(Operand::Register(n)) = third
                    && let Some(Operand::Register(m)) = operands.next()
                {
                    let (Operand::Register(a), Operand::Register(b)) = (first, second) else {
                        unreachable!()
                    };
                    let step = u32::from(n.arrangement().unwrap().element_bytes());
                    self.product(
                        [a.register, b.register],
                        [n.register, m.register],
                        step,
                        u32::from(tile.element().element_bytes()) / step,
                        (kind, absent),
                        &mut emit,
                    );
                } else {
                    self.product_controls(
                        kind,
                        tile.element() == Arrangement::H,
                        Some(true),
                        lengths,
                        absent,
                        &mut emit,
                    );
                    let enabled = kind.sources(&self.values);
                    if let (
                        Operand::List(pair),
                        Operand::Register(right),
                        Some(Operand::Register(control)),
                    ) = (first, second, third)
                        && control.index().is_some()
                    {
                        self.sparse(tile, pair, right.register, control, enabled, &mut emit);
                        emit(role(Za, Write, region));
                        return;
                    }
                    let mut sources = Sources::default();
                    for (source, active) in [first, second].into_iter().zip(enabled) {
                        let list = source.group();
                        for r in list.registers() {
                            sources.add(r.register, active);
                        }
                    }
                    if let super::float::Product::Scaled(part) = kind
                        && let Some(Operand::Register(r)) = third
                    {
                        sources.part =
                            Some((r.register, Coverage::lanes(part * 8, part * 8 + 8, 16, 128)));
                    }
                    sources.emit(lengths, &mut emit);
                }
                emit(role(Za, Write, region));
            }
            (Some(Operand::ArraySlice(slice)), None) => {
                let first = slice.count.ilog2();
                let scale = u32::from(slice.groups) * u32::from(slice.count);
                for (lengths, size) in lengths.groups(|vl| (vl / scale).ilog2()) {
                    if size != 0 {
                        emit(RegisterAccess {
                            lengths,
                            ..role(slice.index.storage(env).unwrap(), Read, fixed(first, size))
                        });
                    }
                }
                emit(role(
                    Za,
                    Write,
                    Some(Selection::ArraySlice {
                        slice,
                        svl: env.svl_bytes,
                    }),
                ));
            }
            (Some(Operand::Zt0(Zt0::Whole)), None) => emit(role(Table, Write, None)),
            (Some(Operand::Register(r)), Some(Operand::Zt0(Zt0::ByteOffset(n)))) => {
                emit(role(Table, Read, fixed(u32::from(n) * 8, 64)));
                if let Some(storage) = r.register.storage(env) {
                    emit(role(storage, Write, None));
                }
            }
            (Some(Operand::Zt0(table)), Some(Operand::Register(r))) => {
                let source = r.register.storage(env);
                for (lengths, (first, size, preserve)) in lengths.groups(|vl| match table {
                    Zt0::ByteOffset(offset) => (u32::from(offset) * 8, 64, true),
                    Zt0::VectorLength(imm) => {
                        let width = (vl * 8).min(512);
                        (u32::from(imm) * width % 512, width, imm != 0)
                    }
                    _ => unreachable!(),
                }) {
                    if let Some(storage) = source {
                        emit(RegisterAccess {
                            lengths,
                            ..role(storage, Read, fixed(0, size))
                        });
                    }
                    if preserve {
                        for range in [0..first, first + size..512] {
                            if !range.is_empty() {
                                emit(RegisterAccess {
                                    lengths,
                                    ..role(Table, Read, fixed(range.start, range.end - range.start))
                                });
                            }
                        }
                    }
                }
                emit(role(Table, Write, None));
            }
            _ => unreachable!(),
        }
    }
}
