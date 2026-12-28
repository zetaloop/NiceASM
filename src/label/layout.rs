use alloc::{
    collections::{BTreeMap, BTreeSet},
    vec,
    vec::Vec,
};
use core::ops::Range;

// A label names a boundary between steps. Binding replaces that boundary
// with the last independent position and adds the intervening fixed bytes.
#[derive(Clone, Copy, Default)]
pub(crate) struct Address {
    point: usize,
    base: u64,
}

impl Address {
    pub fn offset(self, n: i64) -> Self {
        Self {
            base: self.base.wrapping_add_signed(n),
            ..self
        }
    }
}

impl From<u64> for Address {
    fn from(base: u64) -> Self {
        Self { point: 0, base }
    }
}

// Both endpoints are members. All members share the low bits of lo selected by mask.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Span {
    lo: i64,
    hi: i64,
    mask: i64,
}

impl Span {
    const EMPTY: Self = Self::bounds(1, 0, 0);

    const fn single(x: i64) -> Self {
        Self::bounds(x, x, -1)
    }

    const fn bounds(lo: i64, hi: i64, mask: i64) -> Self {
        let mask = if lo == hi { -1 } else { mask };
        Self { lo, hi, mask }
    }

    fn empty(self) -> bool {
        self.lo > self.hi
    }

    fn clip(self, lo: i64, hi: i64) -> Self {
        if lo <= self.lo && hi >= self.hi {
            return self;
        }
        let lo = self.lo.max(lo);
        let hi = self.hi.min(hi);
        if lo > hi {
            return Self::EMPTY;
        }
        Self::bounds(
            lo + ((self.lo - lo) & self.mask),
            hi - ((hi - self.lo) & self.mask),
            self.mask,
        )
    }

    fn aligned(self, value: i64, mask: i64) -> Self {
        if self.empty() || (self.lo ^ value) & self.mask & mask != 0 {
            return Self::EMPTY;
        }
        if mask & !self.mask == 0 {
            return self;
        }
        let lo = self.lo + (value.wrapping_sub(self.lo) & mask);
        let hi = self.hi - (self.hi.wrapping_sub(value) & mask);
        Self::bounds(lo, hi, mask)
    }

    #[inline]
    fn intersect(self, b: Self) -> Self {
        if (self.lo ^ b.lo) & self.mask & b.mask != 0 {
            return Self::EMPTY;
        }
        if self.mask == b.mask {
            return Self::bounds(self.lo.max(b.lo), self.hi.min(b.hi), self.mask);
        }
        if self.mask & !b.mask != 0 {
            self.clip(b.lo, b.hi)
        } else {
            b.clip(self.lo, self.hi)
        }
    }

    fn include(&mut self, b: Self) {
        if self.empty() {
            *self = b;
            return;
        }
        let diff = self.lo ^ b.lo;
        self.mask &= b.mask & diff.isolate_lowest_one().wrapping_sub(1);
        self.lo = self.lo.min(b.lo);
        self.hi = self.hi.max(b.hi);
    }

    fn plus(self, b: Self) -> Self {
        Self {
            lo: self.lo + b.lo,
            hi: self.hi + b.hi,
            mask: self.mask & b.mask,
        }
    }

    fn minus(self, b: Self) -> Self {
        Self {
            lo: self.lo - b.hi,
            hi: self.hi - b.lo,
            mask: self.mask & b.mask,
        }
    }

    fn contains(self, x: i64) -> bool {
        self.lo <= x && x <= self.hi && (x ^ self.lo) & self.mask == 0
    }
}

pub(crate) struct Form {
    size: i8,
    origin: Origin,
    alignment: u16,
    lower: u64,
    extent: u64,
    mask: u64,
}

#[derive(Clone, Copy)]
enum Origin {
    Source,
    #[cfg(feature = "x86")]
    Absolute,
    #[cfg(feature = "x86")]
    Outside(i8),
}

impl Form {
    pub fn relative(size: i8, min: i64, max: i64, bits: u8) -> Self {
        Self {
            size,
            origin: Origin::Source,
            alignment: 0,
            lower: min as u64,
            extent: max.wrapping_sub(min) as u64,
            mask: u64::MAX >> (64 - bits),
        }
    }

    pub fn fixed(size: i8) -> Self {
        Self::relative(size, i64::MIN, i64::MAX, 64)
    }

    #[cfg(any(feature = "aarch32", feature = "aarch64"))]
    pub fn aligned(mut self, mask: u16) -> Self {
        self.alignment = mask;
        self
    }

    #[cfg(feature = "x86")]
    pub fn target(size: i8, min: u64, max: u64, mask: u64) -> Self {
        Self {
            origin: Origin::Absolute,
            lower: min,
            extent: max.wrapping_sub(min),
            mask,
            ..Self::fixed(size)
        }
    }

    // Complement of a reachable interval, measured with the other encoding.
    #[cfg(feature = "x86")]
    pub fn outside(self, shift: i8) -> Self {
        Self {
            origin: Origin::Outside(shift),
            lower: self.lower.wrapping_add(self.extent + 1),
            extent: self.mask - self.extent - 1,
            ..self
        }
    }

    fn absolute(&self) -> bool {
        match self.origin {
            #[cfg(feature = "x86")]
            Origin::Absolute => true,
            _ => false,
        }
    }

    fn origin<T: Default>(&self, source: T) -> T {
        if self.absolute() {
            T::default()
        } else {
            source
        }
    }

    #[inline]
    fn targets(&self, span: Span, base: u64) -> Span {
        if self.alignment == 0 {
            span
        } else {
            span.aligned(base.wrapping_neg() as i64, i64::from(self.alignment))
        }
    }

    fn covers(&self, d: Span) -> bool {
        let first = (d.lo as u64).wrapping_sub(self.lower) & self.mask;
        self.extent >= self.mask
            || first <= self.extent && (d.hi - d.lo) as u64 <= self.extent - first
    }

    // Clip both ends to encodable displacements, including intervals crossing IP zero.
    fn clip(&self, d: Span) -> Span {
        let first = (d.lo as u64).wrapping_sub(self.lower) & self.mask;
        let mut lo = d.lo;
        if first > self.extent {
            if first & d.mask as u64 > self.extent {
                return Span::EMPTY;
            }
            let gap = first.wrapping_neg() & self.mask;
            if gap > (d.hi - d.lo) as u64 {
                return Span::EMPTY;
            }
            lo += gap as i64;
        }
        let last = (d.hi as u64).wrapping_sub(self.lower) & self.mask;
        d.clip(lo, d.hi - last.saturating_sub(self.extent) as i64)
    }

    fn project(&self, mut x: Span, mut y: Span, gap: Option<Span>) -> Option<(Span, Span)> {
        let possible = y.minus(x);
        if self.absolute() || self.covers(possible) {
            return Some((x, y));
        }
        let d = gap.map_or(possible, |gap| possible.intersect(gap));
        if d.empty() {
            return None;
        }
        let d = self.clip(d);
        if d.empty() {
            return None;
        }
        x = x.intersect(y.minus(d));
        if x.empty() {
            return None;
        }
        y = y.intersect(x.plus(d));
        (!y.empty()).then_some((x, y))
    }
}

#[derive(Clone, Copy)]
struct Point {
    producer: usize,
    span: Span,
    // Fields responsible for the two bounds, for diagnostics.
    limits: [usize; 2],
    // The field imposing alignment, or the step that produced the position.
    #[cfg(any(feature = "aarch32", feature = "aarch64"))]
    alignment: usize,
}

impl Point {
    fn new(producer: usize, span: Span) -> Self {
        Self {
            producer,
            span,
            limits: [producer.saturating_sub(1); 2],
            #[cfg(any(feature = "aarch32", feature = "aarch64"))]
            alignment: producer.saturating_sub(1),
        }
    }

    fn narrow(&mut self, span: Span, site: usize) -> bool {
        let old = self.span;
        if old == span {
            return false;
        }
        debug_assert!(old.intersect(span) == span);
        self.span = span;
        if span.lo != old.lo {
            self.limits[0] = site;
        }
        if span.hi != old.hi {
            self.limits[1] = site;
        }
        true
    }
}

struct Step {
    source: Address,
    target: Address,
    output: Address,
    first: bool,
    local: bool,
    forms: Range<usize>,
    align: u32,
    period: u32,
    gap: usize,
    start: i64,
    state: u8,
    selected: usize,
}

impl Step {
    fn end(&self, x: i64, size: i8) -> i64 {
        let after = x + i64::from(size);
        let ip = self.source.base.wrapping_add_signed(after) & u64::from(self.period - 1);
        after + super::padding(ip, self.align) as i64
    }

    fn padding(&self, source: Span) -> Span {
        let mask = i64::from(self.period - 1);
        if mask & !source.mask == 0 {
            return Span::single(self.end(source.lo, 0) - source.lo);
        }
        // A wider alignment can cross IP zero. Its low bits still repeat
        // at the address space period.
        Span::bounds(0, i64::from(self.align - 1), 0).aligned(
            self.source
                .base
                .wrapping_add_signed(source.lo)
                .wrapping_neg() as i64,
            mask & source.mask,
        )
    }

    fn ends(&self, source: Span, width: Span) -> Span {
        let end = source.plus(width);
        if self.period == 1 {
            end
        } else {
            end.aligned(
                self.source.base.wrapping_neg() as i64,
                i64::from(self.period - 1),
            )
        }
    }

    fn inputs(&self) -> [usize; 3] {
        [self.source.point, self.target.point, self.output.point]
    }

    // A reference to either boundary moves with the instruction.
    fn distance(&self, width: Span) -> Option<Span> {
        let [s, t, next] = self.inputs();
        if t == s {
            Some(Span::single(0))
        } else {
            (t == next).then_some(width)
        }
    }

    // Prefix sums of minimum and maximum widths cancel the part shared by
    // both endpoints. For a forward reference, add this form's width later.
    fn between(&self, prefix: &[[i64; 2]], forward: bool) -> Option<Span> {
        let [s, t, next] = self.inputs();
        if !self.local || prefix.is_empty() || forward != (t < s) {
            return None;
        }
        Some(if forward {
            Span::bounds(prefix[t][1] - prefix[s][1], prefix[t][0] - prefix[s][0], 0)
        } else {
            Span::bounds(
                prefix[t][0] - prefix[next][0],
                prefix[t][1] - prefix[next][1],
                0,
            )
        })
    }

    fn project(
        &self,
        points: &[Point],
        forms: &[Form],
        between: Option<Span>,
    ) -> ([Span; 3], Span, Range<usize>) {
        let [s, t, next] = self.inputs();
        let mut out = [Span::EMPTY; 3];
        let mut widths = Span::EMPTY;
        let mut viable = self.forms.end..self.forms.end;
        let source = points[s].span;
        let target = points[t].span;
        let end = points[next].span;
        if self.align > 1 {
            let width = self.padding(source);
            let x = source.intersect(end.minus(width));
            if !x.empty() {
                let z = end.intersect(self.ends(x, width));
                if !z.empty() {
                    out = [x, Span::EMPTY, z];
                    widths = width;
                    viable = self.forms.clone();
                }
            }
            return (out, widths, viable);
        }
        for k in self.forms.clone() {
            let f = &forms[k];
            let width = Span::single(i64::from(f.size));
            let mut y = f.targets(target, self.target.base);
            if f.absolute() {
                y = f.clip(y);
            }
            if y.empty() {
                continue;
            }
            let start = if t == s { y } else { source };
            let limit = if t == next { y } else { end };
            let mut x = start.intersect(limit.minus(width));
            if x.empty() {
                continue;
            }
            if let Some(d) = self.distance(width) {
                if !f.absolute() && !f.covers(d) {
                    continue;
                }
            } else {
                let gap = between.map(|gap| if t > s { gap.plus(width) } else { gap });
                let Some((start, dest)) = f.project(x, y, gap) else {
                    continue;
                };
                x = start;
                out[1].include(dest);
            }
            out[0].include(x);
            out[2].include(x.plus(width));
            widths.include(width);
            viable.start = viable.start.min(k);
            viable.end = k + 1;
        }
        (out, widths, viable)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Violation {
    Displacement,
    #[cfg(any(feature = "aarch32", feature = "aarch64"))]
    Alignment,
    #[cfg(feature = "aarch32")]
    State,
}

#[derive(Clone, Copy)]
pub(crate) struct Failure {
    pub site: usize,
    reason: Violation,
    // End of the interval whose padding was read to compare another length.
    through: usize,
}

impl Failure {
    fn new(site: usize, reason: Violation) -> Self {
        Self {
            site,
            reason,
            through: 0,
        }
    }
}

pub(crate) struct Trial<'a> {
    pub form: usize,
    pub state: u8,
    pub ip: u64,
    site: usize,
    layout: &'a Layout,
    start: i64,
    end: i64,
    complete: bool,
}

impl Trial<'_> {
    pub fn fail(&self, reason: Violation) -> Failure {
        Failure::new(self.site, reason)
    }

    fn offset(&self, point: usize) -> Option<i64> {
        if point == self.layout.steps[self.site].source.point {
            return Some(self.start);
        }
        if point == self.layout.steps[self.site].output.point {
            return Some(self.end);
        }
        self.layout.known(point, self.complete)
    }

    pub fn target(&self) -> Option<u64> {
        let addr = self.layout.steps[self.site].target;
        Some(addr.base.wrapping_add_signed(self.offset(addr.point)?))
    }

    // Re-evaluate a forward label with a different length at this site.
    // Only alignment gaps can change the shift before it reaches the label.
    #[cfg(feature = "x86")]
    pub fn check_shift(
        &self,
        mut shift: i64,
        accepts: impl FnOnce(u64) -> bool,
    ) -> Result<(), Failure> {
        let Some(target) = self.target() else {
            return Ok(());
        };
        let point = self.layout.steps[self.site].target.point;
        let mut failure = self.fail(Violation::Displacement);
        let end = self.layout.points[point].producer;
        if self.layout.steps[self.site].local && end > self.site {
            for (i, gap) in self.layout.gaps(self.site, end) {
                let Some(x) = self.offset(gap.source.point) else {
                    return Ok(());
                };
                failure.through = i + 1;
                shift = gap.end(x + shift, 0) - gap.end(x, 0);
                if shift == 0 {
                    break;
                }
            }
        } else {
            shift = 0;
        }
        accepts(target.wrapping_add_signed(shift))
            .then_some(())
            .ok_or(failure)
    }

    #[cfg(feature = "aarch32")]
    pub fn exclude(&self, block: usize, bytes: Range<usize>) -> Result<(), Failure> {
        let Some(entries) = self.layout.entries.get(block) else {
            return Ok(());
        };
        if bytes.is_empty() || entries.is_empty() {
            return Ok(());
        }
        let start = (self.ip as u32).wrapping_add(bytes.start as u32);
        let len = bytes.len() as u32;
        let step = &self.layout.steps[self.site];
        // The current choice supplies two more coordinates besides the
        // addresses already fixed in this projection.
        let source = (step.source.point, self.start);
        let end = (step.output.point, self.end);
        let unresolved = core::iter::once(source)
            .chain((end.0 != source.0).then_some(end))
            .filter(|&(p, _)| self.layout.known(p, self.complete).is_none());
        for (point, offset) in core::iter::once((0, 0)).chain(unresolved) {
            let first = start.wrapping_sub(offset as u32);
            let key = |site| self.layout.entry_key(site, self.complete);
            for lower in [first, 0] {
                let n = entries.partition_point(|&site| key(site) < (point, lower));
                if let Some(&site) = entries.get(n) {
                    let (p, addr) = key(site);
                    if p == point && addr.wrapping_sub(first) < len {
                        return Err(Failure::new(site, Violation::State));
                    }
                }
                if first.checked_add(len - 1).is_some() {
                    break;
                }
            }
        }
        Ok(())
    }

    fn check(&self, check: &Check<'_>) -> Result<u8, Failure> {
        let layout = self.layout;
        let step = &layout.steps[self.site];
        let t = step.target.point;
        let form = &layout.forms[self.form];
        let target = self.offset(t).map_or(layout.points[t].span, Span::single);
        let y = form.targets(target, step.target.base);
        #[cfg(any(feature = "aarch32", feature = "aarch64"))]
        if y.empty() {
            return Err(self.fail(Violation::Alignment));
        }
        let d = y.minus(Span::single(form.origin(self.start)));
        if form.clip(d).empty() {
            return Err(self.fail(Violation::Displacement));
        }
        check(self)
    }
}

type Check<'a> = dyn Fn(&Trial<'_>) -> Result<u8, Failure> + 'a;
type Change = (usize, Point, usize);
type Conflict = (Failure, BTreeSet<usize>);

struct Split {
    point: usize,
    mark: usize,
    original: Span,
    upper: Option<Span>,
    causes: BTreeSet<usize>,
}

pub(crate) struct Layout {
    blocks: Vec<usize>,
    steps: Vec<Step>,
    forms: Vec<Form>,
    points: Vec<Point>,
    entries: Vec<Vec<usize>>,
}

impl Layout {
    pub fn new(counts: impl Iterator<Item = usize>) -> Self {
        let mut n = 0;
        let blocks = counts
            .map(|count| {
                n += count;
                n - count
            })
            .collect();
        Self {
            blocks,
            steps: Vec::with_capacity(n),
            forms: Vec::with_capacity(n),
            points: vec![Point::new(0, Span::single(0))],
            entries: Vec::new(),
        }
    }

    pub fn address(&self, block: usize, index: usize, base: u64) -> Address {
        Address {
            point: if index == 0 {
                0
            } else {
                self.blocks[block] + index
            },
            base,
        }
    }

    pub fn step(&mut self, block: usize, ip: u64, target: Address, align: u32, mask: u64) {
        let start = self.forms.len();
        let local = target.point > self.blocks[block]
            && self
                .blocks
                .get(block + 1)
                .is_none_or(|&end| target.point <= end);
        self.steps.push(Step {
            source: ip.into(),
            target,
            output: 0.into(),
            first: self.steps.len() == self.blocks[block],
            local,
            forms: start..start,
            align,
            period: 1 + ((align - 1) & mask as u32),
            gap: 0,
            start: 0,
            state: 0,
            selected: start,
        });
    }

    pub fn add(&mut self, form: Form) {
        self.forms.push(form);
        self.steps.last_mut().unwrap().forms.end += 1;
    }

    fn failure(&self, site: usize) -> Failure {
        #[cfg(any(feature = "aarch32", feature = "aarch64"))]
        {
            let step = &self.steps[site];
            let [s, t, next] = step.inputs();
            let end = &self.points[next];
            if end.alignment != site && s != next {
                // An imposed alignment explains the conflict only if the field can reach.
                let possible = self.points[t].span.minus(self.points[s].span);
                if self.forms[step.forms.clone()].iter().any(|f| {
                    let width = Span::single(i64::from(f.size));
                    !f.clip(step.distance(width).unwrap_or(possible)).empty()
                }) {
                    return Failure::new(end.alignment, Violation::Alignment);
                }
            }
        }
        Failure::new(site, Violation::Displacement)
    }

    pub fn site(&self, block: usize, index: usize) -> usize {
        self.blocks[block] + index
    }

    fn gaps(&self, site: usize, end: usize) -> impl Iterator<Item = (usize, &Step)> {
        let mut i = self.steps[site].gap;
        core::iter::from_fn(move || {
            if i >= end {
                return None;
            }
            let gap = (i, &self.steps[i]);
            i = gap.1.gap;
            Some(gap)
        })
    }

    #[cfg(feature = "aarch32")]
    pub fn entry(&mut self, block: usize, site: usize) {
        if self.entries.is_empty() {
            self.entries.resize_with(self.blocks.len(), Vec::new);
        }
        self.entries[block].push(site);
    }

    fn known(&self, point: usize, complete: bool) -> Option<i64> {
        if complete {
            return Some(self.value(point));
        }
        let span = self.points[point].span;
        (span.lo == span.hi).then_some(span.lo)
    }

    fn entry_key(&self, site: usize, complete: bool) -> (usize, u32) {
        let a = self.steps[site].target;
        match self.known(a.point, complete) {
            Some(offset) => (0, a.base.wrapping_add_signed(offset) as u32),
            None => (a.point, a.base as u32),
        }
    }

    fn index_entries(&mut self, complete: bool) {
        let mut entries = core::mem::take(&mut self.entries);
        for sites in &mut entries {
            sites.sort_unstable_by_key(|&i| self.entry_key(i, complete));
        }
        self.entries = entries;
    }

    pub fn location(&self, failure: Failure) -> (usize, usize, Violation) {
        let site = failure.site;
        let b = self.blocks.partition_point(|&i| i <= site) - 1;
        (b, site - self.blocks[b], failure.reason)
    }

    pub fn selected(&self, block: usize, index: usize) -> usize {
        self.steps[self.site(block, index)].selected
    }

    #[cfg(feature = "x86")]
    pub fn growth(&self, block: usize, index: usize) -> i64 {
        if index == 0 {
            return 0;
        }
        let end = self.steps[self.site(block, index - 1)].output;
        end.base as i64 + self.value(end.point)
    }

    fn value(&self, point: usize) -> i64 {
        if point == 0 {
            return 0;
        }
        let prev = &self.steps[self.points[point].producer - 1];
        prev.end(prev.start, self.forms[prev.selected].size)
    }

    // Only a choice of lengths or variable padding introduces a position.
    fn positions(&mut self) {
        self.points.reserve(self.forms.len() - self.steps.len());
        let mut prefix = Address::from(0);
        for (i, step) in self.steps.iter_mut().enumerate() {
            if step.first {
                prefix = 0.into();
            }
            let source = self.points[prefix.point].span;
            step.source = prefix.offset(step.source.base as i64);
            let forms = &mut self.forms[step.forms.clone()];
            let width = if step.align > 1 {
                debug_assert!(matches!(forms, [f] if f.size == 0));
                step.padding(source)
            } else {
                let mut width = Span::EMPTY;
                for f in forms.iter() {
                    width.include(Span::single(i64::from(f.size)));
                }
                width
            };
            if width.lo == width.hi {
                prefix = prefix.offset(width.lo);
                step.align = 1;
                step.period = 1;
                for f in forms {
                    f.size = 0;
                }
            } else {
                prefix.point = self.points.len();
                self.points
                    .push(Point::new(i + 1, step.ends(source, width)));
            }
            step.output = prefix;
        }
    }

    fn bind(&mut self) -> Result<(), Failure> {
        self.positions();
        // After alignment, a shift is a multiple of that alignment. Only
        // a stricter one can change it again.
        let mut gap = self.steps.len();
        for i in (0..self.steps.len()).rev() {
            while gap < self.steps.len() && self.steps[gap].align <= self.steps[i].align {
                gap = self.steps[gap].gap;
            }
            self.steps[i].gap = gap;
            if self.steps[i].align > 1 {
                gap = i;
            }
        }
        for i in 0..self.steps.len() {
            let mut target = self.steps[i].target;
            if target.point != 0 {
                target = self.steps[target.point - 1]
                    .output
                    .offset(target.base as i64);
                self.steps[i].target = target;
            }
            let step = &self.steps[i];
            for k in step.forms.clone() {
                #[cfg(feature = "x86")]
                if let Origin::Outside(shift) = self.forms[k].origin
                    && step.local
                    && self.points[target.point].producer > i
                {
                    // A gap rounds a length change to either adjacent multiple.
                    let gaps = self.gaps(i, self.points[target.point].producer);
                    let mask = i64::from(gaps.map(|(_, g)| g.align).max().unwrap_or(1) - 1);
                    let lo = i64::from(shift) & !mask;
                    let hi = (i64::from(shift) + mask) & !mask;
                    let f = &mut self.forms[k];
                    f.lower = f.lower.wrapping_sub(hi as u64);
                    f.extent += (hi - lo) as u64;
                }
                let f = &mut self.forms[k];
                f.lower = f
                    .lower
                    .wrapping_add(f.origin(step.source.base))
                    .wrapping_sub(target.base);
            }
            let forms = &self.forms[step.forms.clone()];
            let point = &mut self.points[target.point];
            #[cfg(any(feature = "aarch32", feature = "aarch64"))]
            if let Some(field) = forms.iter().min_by_key(|f| f.alignment)
                && field.alignment != 0
            {
                let span = field.targets(point.span, target.base);
                if span.empty() {
                    return Err(Failure::new(i, Violation::Alignment));
                }
                if point.narrow(span, i) {
                    point.alignment = i;
                }
            }
            if let [field] = forms
                && field.absolute()
            {
                let span = field.clip(point.span);
                if span.empty() {
                    return Err(Failure::new(i, Violation::Displacement));
                }
                point.narrow(span, i);
            }
        }
        Ok(())
    }

    fn propagate(&mut self, trail: &mut Vec<Change>, save: bool) -> Result<(), usize> {
        let n = self.steps.len();
        // Path bounds before a split are unconditional. Inside a split,
        // keep the exact dependency of each change on its input points.
        let mut prefix = if save {
            Vec::new()
        } else {
            vec![[0; 2]; self.points.len()]
        };
        let mut forward = true;
        loop {
            let mut changed = false;
            for j in 0..n {
                let i = if forward { j } else { n - j - 1 };
                let step = &mut self.steps[i];
                // Only an unresolved field can further constrain a fixed step.
                let [s, t, next] = step.inputs();
                if s == next && step.forms.len() == 1 {
                    let f = &self.forms[step.forms.start];
                    if f.absolute() || f.covers(self.points[t].span.minus(self.points[s].span)) {
                        continue;
                    }
                }
                let (spans, widths, viable) =
                    step.project(&self.points, &self.forms, step.between(&prefix, forward));
                if viable.is_empty() {
                    return Err(i);
                }
                for (p, span) in step.inputs().into_iter().zip(spans) {
                    if span.empty() {
                        continue;
                    }
                    let old = self.points[p];
                    if self.points[p].narrow(span, i) {
                        if save {
                            trail.push((p, old, i));
                        }
                        changed = true;
                    }
                }
                if !save {
                    changed |= step.forms != viable;
                    step.forms = viable;
                    if forward && s != next {
                        let [lo, hi] = prefix[s];
                        prefix[next] = [lo + widths.lo, hi + widths.hi];
                    }
                }
            }
            if !changed {
                return Ok(());
            }
            forward = !forward;
        }
    }

    fn trial(&self, site: usize, form: usize, start: i64, state: u8, complete: bool) -> Trial<'_> {
        let step = &self.steps[site];
        Trial {
            layout: self,
            site,
            form,
            state,
            ip: step.source.base.wrapping_add_signed(start),
            start,
            end: step.end(start, self.forms[form].size),
            complete,
        }
    }

    // Within a projection, prefixes reaching the same position and state share a suffix.
    fn place(&mut self, check: &Check<'_>, trace: bool) -> Result<(), Conflict> {
        self.index_entries(false);
        let mut dead = BTreeMap::<_, u64>::new();
        let key = |i: usize, x: i64, state: u8| (i, state, x.div_euclid(i64::from(u64::BITS)));
        let bit = |x: i64| 1u64.wrapping_shl(x as u32);
        let mut causes = BTreeSet::new();
        let mut outside = None;
        let mut i = 0;
        let mut next = 0;
        let mut furthest = 0;
        let mut failure = None;
        let mut x = 0;
        let mut state = 0;
        'step: while i < self.steps.len() {
            let step = &self.steps[i];
            if step.first && next == 0 {
                causes.clear();
                x = 0;
                state = 0;
            }
            if i > furthest {
                furthest = i;
                failure = None;
                outside = None;
            }
            for k in next.max(step.forms.start)..step.forms.end {
                let trial = self.trial(i, k, x, state, false);
                let end = trial.end;
                let after = match trial.check(check) {
                    Ok(state) => state,
                    Err(e) => {
                        let t = self.steps[e.site].target.point;
                        if trace && t != 0 {
                            causes.insert(t);
                        }
                        if trace && e.through != 0 {
                            causes
                                .extend(self.gaps(e.site, e.through).map(|(_, g)| g.source.point));
                        }
                        if i == furthest && failure.is_none_or(|f: Failure| f.site == i) {
                            failure = Some(e);
                        }
                        continue;
                    }
                };
                let p = step.output.point;
                if !self.points[p].span.contains(end) {
                    if trace {
                        causes.insert(p);
                    }
                    if i == furthest {
                        outside = Some(end);
                    }
                    continue;
                }
                if !dead.is_empty()
                    && dead
                        .get(&key(i + 1, end, after))
                        .is_some_and(|set| set & bit(end) != 0)
                {
                    continue;
                }
                let step = &mut self.steps[i];
                step.start = x;
                step.state = state;
                step.selected = k;
                x = end;
                state = after;
                next = 0;
                i += 1;
                continue 'step;
            }
            if step.first {
                // If the instruction fits but its end is excluded, report the
                // field that required a different position for the next byte.
                if let Some(end) = outside {
                    let point = self.points[self.steps[furthest].output.point];
                    failure = Some(self.failure(point.limits[usize::from(end > point.span.hi)]));
                }
                return Err((failure.unwrap_or_else(|| self.failure(furthest)), causes));
            }
            *dead.entry(key(i, x, state)).or_default() |= bit(x);
            i -= 1;
            let prev = &self.steps[i];
            x = prev.start;
            state = prev.state;
            next = prev.selected + 1;
        }
        Ok(())
    }

    fn conflict(&mut self, check: &Check<'_>) -> Option<(usize, i64)> {
        self.index_entries(true);
        let failed = |i: usize| {
            let step = &self.steps[i];
            self.trial(i, step.selected, step.start, step.state, true)
                .check(check)
                .err()
        };
        let mut error = (0..self.steps.len()).find_map(failed)?;
        // A label may itself follow an unresolved reference. Follow that dependency
        // to its origin, or to a member of the cycle if there is no fixed origin.
        for _ in &self.steps {
            let point = self.steps[error.site].target.point;
            let Some(cause) = self.points[point].producer.checked_sub(1).and_then(failed) else {
                break;
            };
            error = cause;
        }
        let reader = &self.steps[error.site];
        let t = reader.target.point;
        let span = self.points[t].span;
        if let Some(p) = self
            .gaps(error.site, error.through)
            .map(|(_, g)| g.source.point)
            .find(|&p| self.known(p, false).is_none())
        {
            return Some((p, self.value(p)));
        }
        let y = self.value(t);
        let form = &self.forms[reader.selected];
        let x = form.origin(reader.start);
        let d = form.clip(span.minus(Span::single(x)));
        let cut = if !d.empty() && !d.contains(y - x) {
            if y - x < d.lo { x + d.lo } else { x + d.hi + 1 }
        } else {
            y
        };
        Some((t, cut))
    }

    pub fn solve(&mut self, check: &Check<'_>) -> Result<(), Failure> {
        self.bind()?;
        let mut trail = Vec::new();
        let mut pending = Vec::<Split>::new();
        loop {
            let trace = !pending.is_empty();
            let result = self
                .propagate(&mut trail, trace)
                .map_err(|i| (self.failure(i), BTreeSet::from(self.steps[i].inputs())))
                .and_then(|()| self.place(check, trace));
            if let Err((error, mut causes)) = result {
                if pending.is_empty() {
                    return Err(error);
                }
                // Trace only the bounds used to establish the contradiction.
                loop {
                    let Some(mut split) = pending.pop() else {
                        return Err(error);
                    };
                    for (p, old, site) in trail.drain(split.mark..).rev() {
                        self.points[p] = old;
                        if causes.contains(&p) {
                            causes.extend(self.steps[site].inputs());
                        }
                    }
                    self.points[split.point].span = split.original;
                    if !causes.contains(&split.point) {
                        continue;
                    }
                    if let Some(other) = split.upper.take() {
                        self.points[split.point].span = other;
                        split.causes = causes;
                        pending.push(split);
                        break;
                    }
                    causes.extend(split.causes);
                }
            } else {
                let Some((point, cut)) = self.conflict(check) else {
                    return Ok(());
                };
                let original = self.points[point].span;
                let mid = cut.clamp(original.lo + 1, original.hi);
                pending.push(Split {
                    point,
                    original,
                    mark: trail.len(),
                    upper: Some(original.clip(mid, original.hi)),
                    causes: BTreeSet::new(),
                });
                self.points[point].span = original.clip(original.lo, mid - 1);
            }
        }
    }
}
