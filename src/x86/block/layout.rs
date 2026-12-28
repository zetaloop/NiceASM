use super::*;
use crate::label::layout::{Failure, Form, Layout, Trial, Violation};
use crate::label::padding;
use crate::x86::decoder::AddressRange;
use core::{borrow::Borrow, mem};
use relative::{BranchStep, Reach};

#[derive(Clone, Copy)]
struct BranchSite {
    item: u32,
    target: Target,
}

impl BranchSite {
    #[inline]
    fn err(self, err: EncodeError) -> BlockError {
        BlockError::new(self.item, Some(self.target), BlockErrorKind::Encode(err))
    }
}

#[derive(Clone, Copy)]
enum FarKind {
    PoolJmp {
        slot: u32,
        bnd: bool,
    },
    PoolCall {
        slot: u32,
        bnd: bool,
    },
    PoolJcc {
        cond: Condition,
        slot: u32,
        bnd: bool,
    },
    AbsJmp,
    AbsJcc {
        cond: Condition,
    },
}

impl FarKind {
    const fn len(self) -> u8 {
        match self {
            Self::PoolJmp { bnd, .. } | Self::PoolCall { bnd, .. } => 6 + bnd as u8,
            Self::PoolJcc { bnd, .. } => 8 + 2 * bnd as u8,
            Self::AbsJmp => 11,
            Self::AbsJcc { .. } => 13,
        }
    }

    fn slot(&mut self) -> Option<&mut u32> {
        match self {
            Self::PoolJmp { slot, .. }
            | Self::PoolCall { slot, .. }
            | Self::PoolJcc { slot, .. } => Some(slot),
            Self::AbsJmp | Self::AbsJcc { .. } => None,
        }
    }

    fn encode(self, dest: u64, disp: i32, bytes: &mut [u8]) -> (usize, Code) {
        let (head, tail) = match self {
            Self::PoolJcc { cond, bnd, .. } => {
                let n = usize::from(bnd);
                if bnd {
                    bytes[0] = 0xf2;
                }
                bytes[n..n + 2].copy_from_slice(&[0x70 | cond.invert().code(), 6 + bnd as u8]);
                (n + 2, &mut bytes[n + 2..])
            }
            Self::AbsJcc { cond } => {
                bytes[..2].copy_from_slice(&[0x70 | cond.invert().code(), 11]);
                (2, &mut bytes[2..])
            }
            _ => (0, bytes),
        };
        let code = match self {
            Self::PoolJmp { bnd, .. } | Self::PoolCall { bnd, .. } | Self::PoolJcc { bnd, .. } => {
                let n = usize::from(bnd);
                if bnd {
                    tail[0] = 0xf2;
                }
                let (mr, code) = if matches!(self, Self::PoolCall { .. }) {
                    (0x15, Code::CALL_NEAR_RM64)
                } else {
                    (0x25, Code::JMP_RM64)
                };
                tail[n..n + 2].copy_from_slice(&[0xff, mr]);
                tail[n + 2..].copy_from_slice(&disp.to_le_bytes());
                code
            }
            Self::AbsJmp | Self::AbsJcc { .. } => {
                tail[..3].copy_from_slice(&[0xd5, 0, 0xa1]);
                tail[3..].copy_from_slice(&dest.to_le_bytes());
                Code::JMPABS_ABSBRU64_APX
            }
        };
        (head, code)
    }

    fn supported(self, block: &Block) -> bool {
        let bytes = &mut [0; 15][..usize::from(self.len())];
        let (head, code) = self.encode(0, 0, bytes);
        block.supports(code, &bytes[head..])
            && (head == 0
                || block.supports(
                    legacy::JCC_SHORT[(bytes[head - 2] & 15) as usize],
                    &bytes[..head],
                ))
    }

    fn write(
        self,
        site: BranchSite,
        cur_ip: u64,
        dest: u64,
        pool_ip: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), BlockError> {
        let len = usize::from(self.len());
        let disp = match self {
            Self::PoolCall { slot, .. }
            | Self::PoolJmp { slot, .. }
            | Self::PoolJcc { slot, .. } => {
                let ptr = pool_ip.wrapping_add(u64::from(slot) * 8);
                let delta = ptr.wrapping_sub(cur_ip.wrapping_add(len as u64)) as i64;
                i32::try_from(delta).map_err(|_| site.err(EncodeError::Displacement))?
            }
            _ => 0,
        };
        let at = out.len();
        out.resize(at + len, 0);
        self.encode(dest, disp, &mut out[at..]);
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum ShortTest {
    Loop(Reach),
    Inverse(Condition),
}

impl ShortTest {
    fn instruction(self, inst: &Instruction) -> Instruction {
        let mut head = *inst;
        if let Self::Inverse(c) = self {
            head.header.code = legacy::JCC_SHORT[c.invert() as usize];
            let hint = match head.segment() {
                Register::CS => Register::DS,
                Register::DS => Register::CS,
                _ => return head,
            };
            head.set_segment(hint).expect("branch hint");
        }
        head
    }

    fn skip_len(self) -> u8 {
        match self {
            Self::Loop(skip) => skip.len(),
            Self::Inverse(_) => 0,
        }
    }

    fn distance(self, tail_len: u8) -> u8 {
        match self {
            Self::Loop(skip) => skip.len(),
            Self::Inverse(_) => tail_len,
        }
    }

    fn jump(self, code: Code, inst: &Instruction) -> Instruction {
        let mut jump = Instruction::branch(code, 0);
        if matches!(self, Self::Inverse(_)) {
            jump.set_repeat_prefix(inst.repeat_prefix());
        }
        jump
    }
}

#[derive(Clone, Copy)]
struct Jump {
    rule: BranchRule,
    reach: Reach,
    bnd: bool,
}

impl Jump {
    fn write(
        self,
        bits: Bitness,
        inst: &Instruction,
        ip: u64,
        dest: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), BlockErrorKind> {
        let mut inst = *inst;
        if self.bnd {
            inst.set_repeat_prefix(2);
        }
        self.rule
            .write(bits, &inst, ip, self.reach.len(), dest, out)
    }
}

#[derive(Clone, Copy)]
struct Far {
    kind: FarKind,
    near: Reach,
    other: Option<Reach>,
}

impl Far {
    fn form(self, size: i8, len: u8, mask: u64) -> Form {
        // A wrapping target in another address space must first be resolved.
        if mask != u64::MAX {
            return Form::fixed(size);
        }
        let shift = self.near.len() as i8 - self.kind.len() as i8;
        self.near
            .form(size, len.wrapping_add_signed(shift), mask)
            .outside(shift)
    }

    fn check(self, ip: u64, trial: &Trial<'_>, mask: u64) -> Result<(), Failure> {
        for r in [Some(self.near), self.other].into_iter().flatten() {
            let shift = i64::from(r.len()) - i64::from(self.kind.len());
            trial.check_shift(shift, |d| r.delta(ip, d & mask).is_none())?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum LongJump {
    Near(Jump),
    Far(Far),
}

impl LongJump {
    fn len(self) -> u8 {
        match self {
            Self::Near(jump) => jump.reach.len(),
            Self::Far(f) => f.kind.len(),
        }
    }
}

#[derive(Clone, Copy)]
enum BranchWork {
    None,
    Memory(u8),
    Direct(Jump),
    Sequence {
        test: ShortTest,
        head: Jump,
        tail: LongJump,
    },
    Far(Far),
}

impl BranchRule {
    fn plan(
        self,
        bits: Bitness,
        inst: &Instruction,
        ip: u64,
        target_at: impl FnMut(u8) -> Option<u64>,
    ) -> Result<relative::Plan, BlockErrorKind> {
        let form = encoder::branch_form(self.code).expect("branch form");
        relative::plan_for(form, bits, self.code, inst, ip, target_at, self.heads)
            .map_err(BlockErrorKind::Encode)?
            .ok_or(BlockErrorKind::Assemble(AssembleError::UnsupportedTarget))
    }

    fn write(
        self,
        bits: Bitness,
        inst: &Instruction,
        ip: u64,
        len: u8,
        target: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), BlockErrorKind> {
        self.plan(bits, inst, ip, |n| (n == len).then_some(target))?
            .write(self.code.opcode().byte, out);
        Ok(())
    }
}

impl Reach {
    fn form(self, size: i8, len: u8, mask: u64) -> Form {
        let extent = 1i64 << (self.width() * 8 - 1);
        let end = i64::from(len);
        let bits = self.ip_bits().min(mask.count_ones() as u8);
        Form::relative(size, end - extent, end + extent - 1, bits)
    }
}

impl BranchWork {
    fn slot(&mut self) -> Option<&mut u32> {
        match self {
            Self::Far(far)
            | Self::Sequence {
                tail: LongJump::Far(far),
                ..
            } => far.kind.slot(),
            _ => None,
        }
    }

    fn len(self) -> u8 {
        match self {
            Self::Direct(jump) => jump.reach.len(),
            Self::Memory(len) => len,
            Self::Sequence { test, head, tail } => head.reach.len() + test.skip_len() + tail.len(),
            Self::Far(far) => far.kind.len(),
            Self::None => 0,
        }
    }

    fn form(self, original: u8, mask: u64) -> Form {
        let len = self.len();
        let size = len as i8 - original as i8;
        match self {
            Self::Direct(jump)
            | Self::Sequence {
                tail: LongJump::Near(jump),
                ..
            } => jump.reach.form(size, len, mask),
            Self::Far(far)
            | Self::Sequence {
                tail: LongJump::Far(far),
                ..
            } => far.form(size, len, mask),
            Self::Memory(_) => Form::fixed(size),
            Self::None => Form::fixed(0),
        }
    }

    fn check(self, trial: &Trial<'_>, mask: u64, target_mask: u64) -> Result<(), Failure> {
        let ip = trial.ip & mask;
        let dest = trial.target().map(|d| d & target_mask);
        let direct = |at, r: Reach| {
            dest.is_none_or(|d| r.delta(at, d).is_some())
                .then_some(())
                .ok_or_else(|| trial.fail(Violation::Displacement))
        };
        match self {
            Self::Direct(jump) => direct(ip, jump.reach),
            Self::Far(far) => far.check(ip, trial, target_mask),
            Self::Sequence { test, head, tail } => {
                let at = ip.wrapping_add(u64::from(head.reach.len())) & mask;
                let taken = at.wrapping_add(u64::from(test.distance(tail.len()))) & mask;
                let jump = at.wrapping_add(u64::from(test.skip_len())) & mask;
                if head.reach.delta(ip, taken).is_none() {
                    return Err(trial.fail(Violation::Displacement));
                }
                if let ShortTest::Loop(skip) = test {
                    let after = jump.wrapping_add(u64::from(tail.len())) & mask;
                    if skip.delta(at, after).is_none() {
                        return Err(trial.fail(Violation::Displacement));
                    }
                }
                match tail {
                    LongJump::Near(j) => direct(jump, j.reach),
                    LongJump::Far(f) => f.check(jump, trial, target_mask),
                }
            }
            _ => Ok(()),
        }
    }
}

struct Placement<'a> {
    block: &'a Block,
    ip: u64,
    mask: u64,
    steps: Vec<Step>,
    pool: Vec<u64>,
}

#[derive(Clone, Copy)]
struct Step {
    growth: i64,
    work: BranchWork,
}

impl BranchPolicy {
    fn preserve_bounds(self, code: Code) -> bool {
        self == Self::Relax && code == Code::JMP_RELBRB
    }
}

impl Block {
    fn keep_bounds(&self) -> bool {
        self.features.read(crate::x86::Feature::MPX) != Some(false)
    }

    fn promote_far(&self, code: Code, inst: &Instruction, preserve: bool) -> Option<FarKind> {
        if self.bitness() != Bitness::Bits64
            || self.far_branch == FarBranch::None
            || inst.address_size() == Some(Bitness::Bits32)
        {
            return None;
        }
        let bnd = inst.repeat_prefix() == 2;
        let flow = code.flow();
        match (flow.kind, flow.conditional, self.far_branch) {
            (FlowKind::DirectJump, false, FarBranch::Pool) => Some(FarKind::PoolJmp {
                slot: 0,
                bnd: bnd || preserve && self.keep_bounds(),
            }),
            (FlowKind::DirectJump, false, FarBranch::JmpAbs) if !bnd => Some(FarKind::AbsJmp),
            (FlowKind::DirectJump, true, FarBranch::Pool) => Some(FarKind::PoolJcc {
                cond: Condition::ALL[usize::from(code.opcode().byte & 15)],
                slot: 0,
                bnd,
            }),
            (FlowKind::DirectJump, true, FarBranch::JmpAbs) if !bnd => Some(FarKind::AbsJcc {
                cond: Condition::ALL[usize::from(code.opcode().byte & 15)],
            }),
            (FlowKind::DirectCall, false, FarBranch::Pool | FarBranch::JmpAbs) => {
                Some(FarKind::PoolCall { slot: 0, bnd })
            }
            _ => None,
        }
    }

    fn spellings(
        &self,
        rule: BranchRule,
        inst: &Instruction,
        bnd: bool,
        mut add: impl FnMut(Jump),
    ) -> Result<(), EncodeError> {
        if rule.heads == 0 {
            return Ok(());
        }
        if self.bitness() == Bitness::Bits64 {
            add(Jump {
                rule,
                reach: rule.first,
                bnd,
            });
            return Ok(());
        }
        relative::reaches(
            encoder::branch_form(rule.code).unwrap(),
            self.bitness(),
            rule.code,
            inst,
            rule.heads,
            |reach| add(Jump { rule, reach, bnd }),
        )
    }

    fn jumps(
        &self,
        mut rule: BranchRule,
        inst: &Instruction,
        preserve: bool,
        mut add: impl FnMut(LongJump),
    ) -> Result<(), EncodeError> {
        loop {
            // EB and the loop tests preserve BND registers even without F2.
            // A plain assembly request has no such source instruction.
            let mut near = rule.first;
            let mut other = None;
            if !preserve || !self.keep_bounds() {
                self.spellings(rule, inst, false, |jump| add(LongJump::Near(jump)))?;
            }
            if preserve {
                let mut prefixed = *inst;
                prefixed.set_repeat_prefix(2);
                let extra = self.branch_rule(rule.code, &prefixed)?;
                self.spellings(extra, &prefixed, true, |jump| add(LongJump::Near(jump)))?;
                if !self.keep_bounds() {
                    other = Some(near);
                }
                near = extra.first;
            }
            if let BranchStep::Widen(wider) = legacy::branch_step(rule.code, self.bitness()) {
                rule = self.branch_rule(wider, inst)?;
                continue;
            }
            if let Some(kind) = self.promote_far(rule.code, inst, preserve) {
                add(LongJump::Far(Far { kind, near, other }));
            }
            return Ok(());
        }
    }

    fn branches(
        &self,
        rule: BranchRule,
        inst: &Instruction,
        policy: BranchPolicy,
        forms: &mut Vec<BranchWork>,
    ) -> Result<(), EncodeError> {
        self.spellings(rule, inst, false, |j| forms.push(BranchWork::Direct(j)))?;
        if policy == BranchPolicy::Exact {
            return Ok(());
        }
        let bits = self.bitness();
        let mut heads = Vec::new();
        let condition = match legacy::branch_step(rule.code, bits) {
            BranchStep::ShortLoop(alt) => {
                self.spellings(rule, inst, false, |j| heads.push(j))?;
                if let Some(other) = alt {
                    let alt = self.branch_rule(other, inst)?;
                    self.spellings(alt, inst, false, |j| {
                        if j.reach.len() > rule.first.len() {
                            forms.push(BranchWork::Direct(j));
                        }
                        heads.push(j);
                    })?;
                }
                None
            }
            step => {
                let next = match step {
                    BranchStep::Widen(code) => self.branch_rule(code, inst)?,
                    _ => rule,
                };
                if next.heads == 0
                    && next.code.opcode().map != 0
                    && let Some(c) = inst.condition()
                {
                    let head = ShortTest::Inverse(c).instruction(inst);
                    self.spellings(self.branch_rule(head.code(), &head)?, &head, false, |j| {
                        heads.push(j)
                    })?;
                    Some(c)
                } else {
                    let preserve = policy.preserve_bounds(rule.code);
                    self.jumps(next, inst, preserve, |tail| match tail {
                        LongJump::Near(j) if j.rule.code != rule.code => {
                            forms.push(BranchWork::Direct(j))
                        }
                        LongJump::Near(_) => {}
                        LongJump::Far(far) => forms.push(BranchWork::Far(far)),
                    })?;
                    return Ok(());
                }
            }
        };
        let mut tests = Vec::new();
        if let Some(cond) = condition {
            tests.push(ShortTest::Inverse(cond));
        } else {
            let skip = self.branch_rule(Code::JMP_RELBRB, &Instruction::EMPTY)?;
            self.spellings(skip, &Instruction::EMPTY, false, |j| {
                tests.push(ShortTest::Loop(j.reach))
            })?;
        }
        let code = legacy::JMP_NEAR[bits as usize];
        for test in tests {
            let jump = test.jump(code, inst);
            let near = self.branch_rule(code, &jump)?;
            self.jumps(near, &jump, condition.is_none(), |tail| {
                for &head in &heads {
                    forms.push(BranchWork::Sequence { test, head, tail });
                }
            })?;
        }
        Ok(())
    }

    pub fn encode(&self, ip: u64) -> Result<(Vec<u8>, BlockLayout), BlockError> {
        let mut out = Vec::new();
        let layout = self.encode_into(ip, &mut out)?;
        Ok((out, layout))
    }

    fn initial(
        &self,
        index: usize,
        blocks: &[(impl Borrow<Block>, u64)],
        bytes: &mut [u8],
    ) -> Option<BlockLayout> {
        let mask = self.mode.ip_mask();
        let ip = blocks[index].1 & mask;
        for f in &self.fixups {
            let at = f.start as usize;
            let current = ip.wrapping_add(at as u64) & mask;
            if let Patch::Align(align) = f.kind
                && padding(current, align) == 0
            {
                continue;
            }
            let target = f.target?.resolve(index, Some, |owner, l, delta| {
                let (b, ip) = blocks.get(owner)?;
                let b = b.borrow();
                let (_, offset) = (*b.labels.get(l.0 as usize)?)?;
                Some(
                    ip.wrapping_add(u64::from(offset))
                        .wrapping_add_signed(delta)
                        & b.mode.ip_mask(),
                )
            })?;
            match f.kind {
                Patch::Address { len, field, .. } => field
                    .write(&mut bytes[at..at + len as usize], current, target)
                    .ok()?,
                Patch::Branch { rule, .. } if rule.heads != 0 => rule
                    .first
                    .apply(
                        &mut bytes[at..at + rule.first.len() as usize],
                        current,
                        target,
                    )
                    .ok()?,
                _ => return None,
            }
        }
        Some(BlockLayout {
            base_ip: ip,
            ip_mask: mask,
            code_len: bytes.len(),
            total_len: bytes.len(),
            labels: self
                .labels
                .iter()
                .map(|slot| slot.map(|(_, offset)| offset as usize))
                .collect(),
        })
    }

    /// On error, `output` retains its original contents.
    pub fn encode_into(&self, ip: u64, output: &mut Vec<u8>) -> Result<BlockLayout, BlockError> {
        let start = output.len();
        output.extend_from_slice(&self.bytes);
        if let Some(layout) = self.initial(0, &[(self, ip)], &mut output[start..]) {
            return Ok(layout);
        }
        output.truncate(start);
        self.relaxed(ip, output)
    }

    pub(super) fn into_encoded(mut self, ip: u64) -> Result<(Vec<u8>, BlockLayout), BlockError> {
        let mut bytes = mem::take(&mut self.bytes);
        if let Some(layout) = self.initial(0, &[(&self, ip)], &mut bytes) {
            return Ok((bytes, layout));
        }
        self.bytes = bytes;
        let mut out = Vec::new();
        let layout = self.relaxed(ip, &mut out)?;
        Ok((out, layout))
    }

    fn relaxed(&self, ip: u64, output: &mut Vec<u8>) -> Result<BlockLayout, BlockError> {
        let blocks = [(self, ip)];
        let linear = Placement::linear(0, &blocks).map(|plan| [plan]);
        place(&blocks, linear, |placed, entries| {
            placed[0]
                .write(0, placed, entries, output)
                .map_err(|error| self.locate(error))
        })
    }

    fn locate(&self, mut error: BlockError) -> BlockError {
        error.location = self.sources.get(error.item);
        error
    }
}

impl<'a> Placement<'a> {
    // A local forward reference spans at least its original bytes. Earlier
    // labels and numeric targets already have their exact addresses here.
    fn linear(index: usize, blocks: &[(&'a Block, u64)]) -> Option<Self> {
        let (block, ip) = blocks[index];
        if block.bitness() != Bitness::Bits64 || block.features.active() {
            return None;
        }
        let mut steps = Vec::<Step>::with_capacity(block.fixups.len() + 1);
        let mut growth = 0;
        for (i, f) in block.fixups.iter().enumerate() {
            let cur = ip.wrapping_add_signed(i64::from(f.start) + growth);
            let start = growth;
            let work = match f.kind {
                Patch::Error(_) => return None,
                Patch::Align(align) => {
                    growth += padding(cur, align) as i64;
                    BranchWork::None
                }
                Patch::Address {
                    form: AddressForm::Moffs { .. },
                    ..
                } => return None,
                Patch::Address { .. } => {
                    if let Some(target) = f.target {
                        target.resolve(
                            index,
                            |_| Some(()),
                            |owner, l, _| {
                                blocks.get(owner)?.0.labels.get(l.0 as usize)?.map(|_| ())
                            },
                        )?;
                    }
                    BranchWork::None
                }
                Patch::Branch {
                    rule,
                    flags,
                    policy,
                } => {
                    let target = f.target?;
                    let (dest, known) = target.resolve(
                        index,
                        |d| Some((d, true)),
                        |owner, l, delta| {
                            let (other, base) = *blocks.get(owner)?;
                            let (j, offset) = (*other.labels.get(l.0 as usize)?)?;
                            let j = j as usize;
                            let (extra, known) = if owner != index {
                                (0, j == 0)
                            } else if j < i {
                                (steps[j].growth, true)
                            } else {
                                (growth, j == i)
                            };
                            Some((
                                base.wrapping_add_signed(i64::from(offset) + extra)
                                    .wrapping_add_signed(delta)
                                    & other.mode.ip_mask(),
                                known,
                            ))
                        },
                    )?;
                    let direct = |rule: BranchRule| {
                        BranchWork::Direct(Jump {
                            rule,
                            reach: rule.first,
                            bnd: false,
                        })
                    };
                    if rule.first.delta(cur, dest).is_some() {
                        direct(rule)
                    } else if policy == BranchPolicy::Exact
                        || flags != 0
                        || policy.preserve_bounds(rule.code)
                        || !known && (dest.wrapping_sub(cur) as i64) < 0
                    {
                        return None;
                    } else {
                        let near = match legacy::branch_step(rule.code, Bitness::Bits64) {
                            BranchStep::Widen(code) => {
                                let first = relative::Template::get(code, Bitness::Bits64)?.reach;
                                BranchRule {
                                    code,
                                    first,
                                    heads: HeadMask::MAX,
                                }
                            }
                            BranchStep::Terminal => rule,
                            BranchStep::ShortLoop(_) => return None,
                        };
                        let work = if near.first.delta(cur, dest).is_some() {
                            direct(near)
                        } else if known {
                            BranchWork::Far(Far {
                                kind: block.promote_far(near.code, &Instruction::EMPTY, false)?,
                                near: near.first,
                                other: None,
                            })
                        } else {
                            return None;
                        };
                        growth += i64::from(work.len()) - i64::from(rule.first.len());
                        work
                    }
                }
            };
            steps.push(Step {
                growth: start,
                work,
            });
        }
        steps.push(Step {
            growth,
            work: BranchWork::None,
        });
        Some(Self {
            block,
            ip,
            mask: u64::MAX,
            steps,
            pool: Vec::new(),
        })
    }

    fn resolve(blocks: &[Self], index: usize, target: Target) -> u64 {
        target.resolve(index, core::convert::identity, |owner, l, n| {
            let p = &blocks[owner];
            let (i, offset) = p.block.labels[l.0 as usize].unwrap();
            p.ip.wrapping_add_signed(i64::from(offset) + p.steps[i as usize].growth)
                .wrapping_add_signed(n)
                & p.mask
        })
    }

    fn pools(blocks: &mut [Self]) -> Vec<u64> {
        let mut entries = Vec::new();
        for b in 0..blocks.len() {
            let mut additional = alloc::collections::BTreeMap::new();
            for (i, f) in blocks[b].block.fixups.iter().enumerate() {
                if !matches!(
                    f.kind,
                    Patch::Branch { .. }
                        | Patch::Address {
                            form: AddressForm::Branch,
                            ..
                        }
                ) {
                    continue;
                }
                let addr = Self::resolve(blocks, b, f.target.unwrap());
                let p = &mut blocks[b];
                let Some(slot) = p.steps[i].work.slot() else {
                    entries.push(addr);
                    continue;
                };
                // The first destination is slot zero. Only distinct destinations need an index.
                if p.pool.is_empty() {
                    p.pool.push(addr);
                } else if addr != p.pool[0] {
                    *slot = *additional.entry(addr).or_insert_with(|| {
                        let index = p.pool.len() as u32;
                        p.pool.push(addr);
                        index
                    });
                }
            }
        }
        // Other blocks can reach the tail through their own pools.
        if blocks.len() > 1 {
            entries.extend(blocks.iter().flat_map(|p| &p.pool));
        }
        entries.sort_unstable();
        entries
    }

    fn falls_through(&self, entries: &[u64]) -> bool {
        let Some(node) = self.block.terminator else {
            return true;
        };
        let growth = self.steps[node as usize].growth;
        let end = self.block.bytes.len() as i64 + growth;
        if self
            .block
            .labels
            .iter()
            .flatten()
            .any(|&(i, off)| self.steps[i as usize].growth + i64::from(off) >= end)
        {
            return true;
        }
        // Include both ends of the padding, even across IP zero.
        let first = self.ip.wrapping_add_signed(end);
        let padding = (self.steps.last().unwrap().growth - growth) as u64;
        let i = entries.partition_point(|&addr| addr < first);
        let enters = |addr: &u64| addr.wrapping_sub(first) <= padding;
        entries.get(i).or(entries.first()).is_some_and(enters) || self.pool.iter().any(enters)
    }

    fn write(
        &self,
        index: usize,
        blocks: &[Self],
        entries: &[u64],
        output: &mut Vec<u8>,
    ) -> Result<BlockLayout, BlockError> {
        let (ip, mask) = (self.ip, self.mask);
        let block = self.block;
        let steps = &self.steps;
        let pool = &self.pool;
        let body_len = (block.bytes.len() as i64 + steps[block.fixups.len()].growth) as usize;
        let pool_bytes = pool.len() * 8;
        let bnd = pool_bytes > 127 && block.keep_bounds();
        let skip_len = if pool.is_empty() || !self.falls_through(entries) {
            0
        } else if pool_bytes <= 127 {
            2
        } else {
            5 + usize::from(bnd)
        };

        let code_len = body_len + skip_len;
        let total_len = code_len + pool_bytes;
        let pool_ip = ip.wrapping_add(code_len as u64) & mask;
        let saved_len = output.len();
        output.reserve(total_len);

        let resolve = |target| Self::resolve(blocks, index, target);

        let emit_res: Result<(), BlockError> = (|| {
            let mut cursor = 0;
            for (i, f) in block.fixups.iter().enumerate() {
                let start = f.start as usize;
                output.extend_from_slice(&block.bytes[cursor..start]);
                cursor = start;
                let Step { growth, work } = steps[i];
                let cur_ip = ip.wrapping_add_signed(start as i64 + growth) & mask;
                match f.kind {
                    Patch::Align(_) => {
                        let pad = (steps[i + 1].growth - growth) as usize;
                        write_nops(block, f.item, pad, output)?;
                    }
                    Patch::Address { len, field, form } => {
                        cursor += len as usize;
                        let address = resolve(f.target.unwrap());
                        let base = output.len();
                        if let (BranchWork::Memory(n), AddressForm::Moffs { head, .. }) =
                            (work, form)
                        {
                            output.extend_from_slice(&head[..usize::from(n - 8)]);
                            output.extend_from_slice(&address.to_le_bytes());
                        } else {
                            output.extend_from_slice(&block.bytes[start..cursor]);
                            field
                                .write(&mut output[base..], cur_ip, address)
                                .map_err(|e| {
                                    BlockError::new(f.item, f.target, BlockErrorKind::Encode(e))
                                })?;
                        }
                    }
                    Patch::Branch { rule, flags, .. } => {
                        cursor += usize::from(rule.first.len());
                        let item = f.item;
                        let inst = &Instruction::branch(rule.code, flags);
                        let target = f.target.unwrap();
                        let site = BranchSite { item, target };
                        let dest = resolve(target);
                        let error = |kind| BlockError::new(item, Some(target), kind);
                        match work {
                            BranchWork::Direct(jump) => {
                                let rule = jump.rule;
                                if flags == 0
                                    && !jump.bnd
                                    && rule.heads == HeadMask::MAX
                                    && jump.reach == rule.first
                                    && let Some(template) =
                                        relative::Template::get(rule.code, block.bitness())
                                {
                                    let at = output.len();
                                    template.write(rule.code, output);
                                    template
                                        .reach
                                        .apply(&mut output[at..], cur_ip, dest)
                                        .map_err(|e| site.err(e))?;
                                    continue;
                                }
                                jump.write(block.bitness(), inst, cur_ip, dest, output)
                                    .map_err(error)?;
                            }
                            BranchWork::Sequence {
                                test,
                                head: head_rule,
                                tail,
                            } => {
                                let short_len = head_rule.reach.len();
                                let head = test.instruction(inst);
                                let near_ip = cur_ip
                                    .wrapping_add(u64::from(short_len + test.skip_len()))
                                    & mask;
                                let dst = cur_ip
                                    .wrapping_add(u64::from(short_len + test.distance(tail.len())))
                                    & mask;
                                head_rule
                                    .write(block.bitness(), &head, cur_ip, dst, output)
                                    .map_err(error)?;
                                if let ShortTest::Loop(reach) = test {
                                    let skip = block
                                        .branch_rule(Code::JMP_RELBRB, &Instruction::EMPTY)
                                        .map_err(|e| site.err(e))?;
                                    let at = cur_ip.wrapping_add(u64::from(short_len)) & mask;
                                    let after = near_ip.wrapping_add(u64::from(tail.len())) & mask;
                                    skip.write(
                                        block.bitness(),
                                        &Instruction::EMPTY,
                                        at,
                                        reach.len(),
                                        after,
                                        output,
                                    )
                                    .map_err(error)?;
                                }
                                match tail {
                                    LongJump::Near(j) => {
                                        let jump = test.jump(j.rule.code, inst);
                                        j.write(block.bitness(), &jump, near_ip, dest, output)
                                            .map_err(error)?;
                                    }
                                    LongJump::Far(far) => {
                                        far.kind.write(site, near_ip, dest, pool_ip, output)?
                                    }
                                }
                            }
                            BranchWork::Far(far) => {
                                far.kind.write(site, cur_ip, dest, pool_ip, output)?;
                            }
                            BranchWork::Memory(..) | BranchWork::None => unreachable!(),
                        }
                    }
                    Patch::Error(_) => unreachable!(),
                }
            }

            output.extend_from_slice(&block.bytes[cursor..]);
            let skip_at = output.len();
            if skip_len == 2 {
                output.extend_from_slice(&[0xeb, pool_bytes as u8]);
            } else if skip_len != 0 {
                if bnd {
                    output.push(0xf2);
                }
                let disp = i32::try_from(pool_bytes).map_err(|_| {
                    BlockError::new(
                        block.items,
                        None,
                        BlockErrorKind::Encode(EncodeError::Displacement),
                    )
                })?;
                output.push(0xe9);
                output.extend_from_slice(&disp.to_le_bytes());
            }
            if skip_len != 0 {
                let code = if skip_len == 2 {
                    Code::JMP_RELBRB
                } else {
                    legacy::JMP_NEAR[block.bitness() as usize]
                };
                if !block.supports(code, &output[skip_at..]) {
                    return Err(unsupported(block.items, None));
                }
            }

            for target in pool {
                output.extend_from_slice(&target.to_le_bytes());
            }
            Ok(())
        })();

        if let Err(err) = emit_res {
            output.truncate(saved_len);
            return Err(err);
        }

        let resolved_labels = block
            .labels
            .iter()
            .map(|slot| {
                slot.map(|(node, inner)| (steps[node as usize].growth + i64::from(inner)) as usize)
            })
            .collect();

        Ok(BlockLayout {
            base_ip: ip,
            ip_mask: mask,
            code_len,
            total_len,
            labels: resolved_labels,
        })
    }
}

fn place<'a, T>(
    blocks: &[(&'a Block, u64)],
    linear: Option<impl AsMut<[Placement<'a>]>>,
    mut emit: impl FnMut(&[Placement<'_>], &[u64]) -> Result<T, BlockError>,
) -> Result<T, BlockError> {
    let mut write = |plans: &mut [Placement<'_>]| {
        if plans.iter_mut().any(|p| {
            p.block.far_branch != FarBranch::None
                && p.steps.iter_mut().any(|s| s.work.slot().is_some())
        }) {
            let entries = Placement::pools(plans);
            emit(plans, &entries)
        } else {
            emit(plans, &[])
        }
    };
    if let Some(mut plans) = linear
        && let Ok(result) = write(plans.as_mut())
    {
        return Ok(result);
    }
    write(&mut settle(blocks)?)
}

fn settle<'a>(blocks: &[(&'a Block, u64)]) -> Result<Vec<Placement<'a>>, BlockError> {
    let mut layout = Layout::new(blocks.iter().map(|(b, _)| b.fixups.len()));
    let mut forms = Vec::new();
    let mut operands = Vec::new();
    let mut rejected_forms = Vec::new();
    for (b, &(block, base)) in blocks.iter().enumerate() {
        let mask = block.mode.ip_mask();
        for f in &block.fixups {
            let err = |kind| block.locate(BlockError::new(f.item, f.target, kind).in_block(b));
            let ip = (base & mask).wrapping_add(u64::from(f.start));
            let mut target_mask = u64::MAX;
            let dest = f.target.unwrap_or(Target::Address(0)).resolve(
                b,
                |ip| Ok(ip.into()),
                |owner, label, delta| {
                    let bad = || err(BlockErrorKind::UnboundLabel(label));
                    let &(other, start) = blocks.get(owner).ok_or_else(bad)?;
                    let (node, offset) = other
                        .labels
                        .get(label.0 as usize)
                        .copied()
                        .flatten()
                        .ok_or_else(bad)?;
                    target_mask = other.mode.ip_mask();
                    Ok(layout
                        .address(owner, node as usize, start.wrapping_add(u64::from(offset)))
                        .offset(delta))
                },
            )?;
            layout.step(
                b,
                ip,
                dest,
                if let Patch::Align(n) = f.kind { n } else { 1 },
                mask,
            );
            let first = forms.len();
            let mut rejected = false;
            let original = match f.kind {
                Patch::Error(kind) => return Err(err(kind)),
                Patch::Align(_) => {
                    forms.push(BranchWork::None);
                    0
                }
                Patch::Address { len, form, .. } => {
                    forms.push(BranchWork::None);
                    if let AddressForm::Moffs { len, supported, .. } = form {
                        if supported {
                            forms.push(BranchWork::Memory(len));
                        } else {
                            rejected = true;
                        }
                    }
                    len
                }
                Patch::Branch {
                    rule,
                    flags,
                    policy,
                } => {
                    block
                        .branches(
                            rule,
                            &Instruction::branch(rule.code, flags),
                            policy,
                            &mut forms,
                        )
                        .map_err(|e| err(BlockErrorKind::Encode(e)))?;
                    if block.features.active() {
                        let dropped = forms
                            .extract_if(first.., |work| match work {
                                BranchWork::Far(far)
                                | BranchWork::Sequence {
                                    tail: LongJump::Far(far),
                                    ..
                                } => !far.kind.supported(block),
                                _ => false,
                            })
                            .count();
                        rejected = dropped != 0;
                    }
                    forms[first..].sort_by_key(|w| w.len());
                    if first == forms.len() {
                        return Err(err(BlockErrorKind::Assemble(
                            AssembleError::UnsupportedTarget,
                        )));
                    }
                    rejected |= rule.heads == 0;
                    rule.first.len()
                }
            };
            for &work in &forms[first..] {
                let (form, address) = match (work, f.kind) {
                    (BranchWork::None, Patch::Address { len, field, .. }) => match field
                        .range(len, target_mask)
                    {
                        AddressRange::Relative(r) => (r.form(0, len, mask & target_mask), Some(r)),
                        AddressRange::Absolute(min, max) => {
                            (Form::target(0, min, max, target_mask), None)
                        }
                    },
                    _ => (work.form(original, mask & target_mask), None),
                };
                layout.add(form);
                operands.push((mask, target_mask, address));
            }
            rejected_forms.push(rejected);
        }
    }
    layout
        .solve(&|trial| {
            let k = trial.form;
            let (mask, target_mask, address) = operands[k];
            let ip = trial.ip & mask;
            let dest = trial.target().map(|d| d & target_mask);
            let work = forms[k];
            if let (Some(field), Some(d)) = (address, dest)
                && field.delta(ip, d).is_none()
            {
                return Err(trial.fail(Violation::Displacement));
            }
            work.check(trial, mask, target_mask)?;
            Ok(trial.state)
        })
        .map_err(|e| {
            let (b, i, _) = layout.location(e);
            let block = blocks[b].0;
            let f = block.fixups[i];
            let kind = if rejected_forms[e.site] {
                BlockErrorKind::Assemble(AssembleError::UnsupportedTarget)
            } else {
                BlockErrorKind::Encode(EncodeError::Displacement)
            };
            block.locate(BlockError::new(f.item, f.target, kind).in_block(b))
        })?;
    Ok(blocks
        .iter()
        .enumerate()
        .map(|(b, &(block, base))| {
            let mask = block.mode.ip_mask();
            let mut steps = Vec::with_capacity(block.fixups.len() + 1);
            for i in 0..block.fixups.len() {
                steps.push(Step {
                    growth: layout.growth(b, i),
                    work: forms[layout.selected(b, i)],
                });
            }
            steps.push(Step {
                growth: layout.growth(b, block.fixups.len()),
                work: BranchWork::None,
            });
            Placement {
                block,
                ip: base & mask,
                mask,
                steps,
                pool: Vec::new(),
            }
        })
        .collect())
}

/// Encodes separately placed blocks together. Qualified label targets use input indices.
/// Each output buffer and layout belongs to the block at the same index.
pub fn encode_blocks(blocks: &[(&Block, u64)]) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let initial: Option<Vec<_>> = blocks
        .iter()
        .enumerate()
        .map(|(i, (b, _))| {
            let mut out = b.bytes.clone();
            let layout = b.initial(i, blocks, &mut out)?;
            Some((out, layout))
        })
        .collect();
    match initial {
        Some(placed) => Ok(placed),
        None => relaxed_blocks(blocks),
    }
}

pub(super) fn relocated(
    mut blocks: Vec<(Block, u64)>,
) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let mut placed: Vec<(Vec<u8>, BlockLayout)> = Vec::with_capacity(blocks.len());
    for i in 0..blocks.len() {
        let mut bytes = mem::take(&mut blocks[i].0.bytes);
        let Some(layout) = blocks[i].0.initial(i, &blocks, &mut bytes) else {
            // Relaxation rewrites every patched field at its final position.
            blocks[i].0.bytes = bytes;
            for ((block, _), (bytes, _)) in blocks.iter_mut().zip(placed) {
                block.bytes = bytes;
            }
            let refs: Vec<_> = blocks.iter().map(|(b, ip)| (b, *ip)).collect();
            return relaxed_blocks(&refs);
        };
        placed.push((bytes, layout));
    }
    Ok(placed)
}

fn relaxed_blocks(blocks: &[(&Block, u64)]) -> Result<Vec<(Vec<u8>, BlockLayout)>, BlockError> {
    let linear = (0..blocks.len())
        .map(|b| Placement::linear(b, blocks))
        .collect::<Option<Vec<_>>>();
    place(blocks, linear, |positions, entries| {
        positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut output = Vec::new();
                let layout = p
                    .write(i, positions, entries, &mut output)
                    .map_err(|e| p.block.locate(e.in_block(i)))?;
                Ok((output, layout))
            })
            .collect()
    })
}
