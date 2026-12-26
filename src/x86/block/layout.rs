use super::*;
use crate::label::padding;
use alloc::vec;
use core::{borrow::Borrow, mem};
use relative::BranchStep;

#[derive(Clone, Copy)]
struct BranchSite<'a> {
    item: u32,
    inst: &'a Instruction,
    target: Target,
}

impl BranchSite<'_> {
    #[inline]
    fn err(self, err: EncodeError) -> BlockError {
        BlockError::new(self.item, Some(self.target), BlockErrorKind::Encode(err))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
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
            Self::PoolJcc { bnd, .. } => 8 + bnd as u8,
            Self::AbsJmp => 11,
            Self::AbsJcc { .. } => 13,
        }
    }

    fn write(
        self,
        site: BranchSite<'_>,
        block: &Block,
        cur_ip: u64,
        dest: u64,
        pool_ip: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), BlockError> {
        let at = out.len();
        let write_pool = |opcode_modrm: u8,
                          slot: u32,
                          bnd: bool,
                          at_ip: u64,
                          buf: &mut Vec<u8>|
         -> Result<(), BlockError> {
            let inst_len = 6 + u64::from(bnd);
            let slot_va = pool_ip.wrapping_add(u64::from(slot) * 8);
            let delta = slot_va.wrapping_sub(at_ip.wrapping_add(inst_len)) as i64;
            let disp = i32::try_from(delta).map_err(|_| {
                BlockError::new(
                    site.item,
                    Some(site.target),
                    BlockErrorKind::Encode(EncodeError::Displacement),
                )
            })?;
            if bnd {
                buf.push(0xf2);
            }
            buf.extend_from_slice(&[0xff, opcode_modrm]);
            buf.extend_from_slice(&disp.to_le_bytes());
            Ok(())
        };

        out.reserve(usize::from(self.len()));
        match self {
            Self::PoolJmp { slot, bnd } => write_pool(0x25, slot, bnd, cur_ip, out),
            Self::PoolCall { slot, bnd } => write_pool(0x15, slot, bnd, cur_ip, out),
            Self::PoolJcc { cond, slot, bnd } => {
                let inner_len = 6 + bnd as u8;
                out.extend_from_slice(&[0x70 | cond.invert().code(), inner_len]);
                write_pool(0x25, slot, bnd, cur_ip.wrapping_add(2), out)
            }
            Self::AbsJmp => {
                out.extend_from_slice(&[0xd5, 0x00, 0xa1]);
                out.extend_from_slice(&dest.to_le_bytes());
                Ok(())
            }
            Self::AbsJcc { cond } => {
                out.extend_from_slice(&[0x70 | cond.invert().code(), 11, 0xd5, 0x00, 0xa1]);
                out.extend_from_slice(&dest.to_le_bytes());
                Ok(())
            }
        }?;
        let bytes = &out[at..];
        let (head, code) = match self {
            Self::PoolJmp { .. } => (0, Code::JMP_RM64),
            Self::PoolCall { .. } => (0, Code::CALL_NEAR_RM64),
            Self::PoolJcc { .. } => (2, Code::JMP_RM64),
            Self::AbsJmp => (0, Code::JMPABS_ABSBRU64_APX),
            Self::AbsJcc { .. } => (2, Code::JMPABS_ABSBRU64_APX),
        };
        if !block.supports(code, &bytes[head..])
            || head != 0
                && !block.supports(legacy::JCC_SHORT[(bytes[0] & 15) as usize], &bytes[..head])
        {
            return Err(unsupported(site.item, Some(site.target)));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShortTest {
    Loop,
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
            Self::Loop => 2,
            Self::Inverse(_) => 0,
        }
    }

    fn distance(self, tail_len: u8) -> u8 {
        match self {
            Self::Loop => 2,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum LongJump {
    Near(BranchRule, u8),
    Far(FarKind),
}

impl LongJump {
    fn len(self) -> u8 {
        match self {
            Self::Near(_, len) => len,
            Self::Far(f) => f.len(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BranchWork {
    None,
    Memory(u8),
    Align {
        align: u32,
        next: u32,
        larger: u32,
    },
    Direct {
        rule: BranchRule,
        len: u8,
    },
    Sequence {
        test: ShortTest,
        head: BranchRule,
        short_len: u8,
        tail: LongJump,
    },
    Far(FarKind),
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
}

impl BranchWork {
    fn len(self) -> u64 {
        match self {
            Self::Direct { len, .. } | Self::Memory(len) => len.into(),
            Self::Sequence {
                test,
                short_len,
                tail,
                ..
            } => u64::from(short_len + test.skip_len() + tail.len()),
            Self::Far(far) => far.len().into(),
            Self::None | Self::Align { .. } => unreachable!(),
        }
    }
}

struct Placement<'a> {
    block: &'a Block,
    ip: u64,
    mask: u64,
    // Other blocks see the positions at the start of the pass.
    shared: Vec<u64>,
    first_align: u32,
}

impl Placement<'_> {
    fn label_ip(&self, label: Label, addend: i64, growth: impl FnOnce(usize) -> u64) -> u64 {
        let (node, inner) = self.block.labels[label.0 as usize].expect("checked label");
        self.ip
            .wrapping_add(growth(node as usize))
            .wrapping_add(u64::from(inner))
            .wrapping_add_signed(addend)
            & self.mask
    }
}

#[derive(Clone, Copy)]
struct Step {
    growth: u64,
    work: BranchWork,
}

struct Pass {
    steps: Vec<Step>,
    pool: Vec<Target>,
    spellings: Vec<(usize, Code, u8)>,
}

struct Widths<'a> {
    node: usize,
    original: Code,
    previous: BranchWork,
    spellings: &'a mut Vec<(usize, Code, u8)>,
    shorter: &'a mut dyn FnMut() -> bool,
}

impl Widths<'_> {
    fn fixed(&self, code: Code) -> Option<u8> {
        self.spellings
            .iter()
            .find(|&&(i, c, _)| (i, c) == (self.node, code))
            .map(|&(_, _, n)| n)
    }

    fn plan(
        &mut self,
        bits: Bitness,
        rule: BranchRule,
        inst: &Instruction,
        ip: u64,
        target: impl Fn(u8) -> u64,
    ) -> Result<u8, BlockErrorKind> {
        let code = rule.code;
        // Long mode has one IP width, so a prefix cannot change this form's reach.
        if bits == Bitness::Bits64 {
            let n = rule.first.len();
            if rule.first.delta(ip, target(n)).is_none() {
                return Err(BlockErrorKind::Encode(EncodeError::Displacement));
            }
            return if rule.heads == 0 {
                Err(BlockErrorKind::Assemble(AssembleError::UnsupportedTarget))
            } else {
                Ok(n)
            };
        }
        let fixed = self.fixed(code);
        let target_at = |n| fixed.is_none_or(|f| f == n).then(|| target(n));
        let len = rule.plan(bits, inst, ip, target_at)?.len();
        let previous = match self.previous {
            BranchWork::Direct { rule: r, len, .. } if r.code == code => len,
            BranchWork::Sequence {
                tail: LongJump::Near(near, near_len),
                ..
            } if near.code == code => near_len,
            BranchWork::Sequence {
                short_len, test, ..
            } if code
                == match test {
                    ShortTest::Loop => self.original,
                    ShortTest::Inverse(c) => legacy::JCC_SHORT[c.invert() as usize],
                } =>
            {
                short_len
            }
            _ => return Ok(len),
        };
        // A 66 prefix can change IP wrapping. Two branches may each determine the other's length.
        if fixed.is_none() && len < previous {
            let selected = if (self.shorter)() { len } else { previous };
            self.spellings.push((self.node, code, selected));
            return Ok(selected);
        }
        Ok(len)
    }
}

impl Block {
    fn check_label(
        &self,
        item: u32,
        target: Target,
        blocks: &[(&Block, u64)],
    ) -> Result<(), BlockError> {
        let (block, label) = match target {
            Target::Address(_) => return Ok(()),
            Target::Label(label, _) => (Some(self), label),
            Target::Block(index, label, _) => (blocks.get(index).map(|&(b, _)| b), label),
        };
        if block
            .and_then(|b| b.labels.get(label.0 as usize))
            .copied()
            .flatten()
            .is_some()
        {
            Ok(())
        } else {
            Err(BlockError::new(
                item,
                Some(target),
                BlockErrorKind::UnboundLabel(label),
            ))
        }
    }

    fn targets(&self) -> impl Iterator<Item = Target> + '_ {
        self.fixups.iter().filter_map(|f| f.target)
    }
}

impl Placement<'_> {
    fn estimate_target(
        &self,
        index: usize,
        cursor: (usize, i64, u32),
        steps: &[Step],
        target: Target,
        blocks: &[Self],
    ) -> u64 {
        let (i, after_i, mut alignment) = cursor;
        let (ip, mask) = (self.ip, self.mask);
        target.resolve(index, core::convert::identity, |owner, lbl, addend| {
            if owner != index {
                let other = &blocks[owner];
                return other.label_ip(lbl, addend, |n| other.shared[n]);
            }
            let (t_node, t_inner) = self.block.labels[lbl.0 as usize].expect("checked label");
            let t_idx = t_node as usize;
            let mut base = steps[t_idx].growth;
            // Earlier steps already have their new positions. Later steps still have the old ones.
            if t_idx > i {
                let mut shift = after_i - steps[i + 1].growth as i64;
                while shift != 0 && alignment < t_node {
                    let k = alignment as usize;
                    let BranchWork::Align { align, larger, .. } = steps[k].work else {
                        unreachable!()
                    };
                    let new_s = steps[k].growth as i64 + shift;
                    let start = u64::from(self.block.fixups[k].start);
                    let pad = padding(
                        ip.wrapping_add(start).wrapping_add_signed(new_s) & mask,
                        align,
                    ) as i64;
                    shift = new_s + pad - steps[k + 1].growth as i64;
                    // Both IPs now agree modulo this alignment and every smaller power of two.
                    alignment = larger;
                }
                base = base.wrapping_add_signed(shift);
            }
            ip.wrapping_add(base)
                .wrapping_add(u64::from(t_inner))
                .wrapping_add_signed(addend)
                & mask
        })
    }
}

impl Block {
    fn promote_far(
        &self,
        code: Code,
        site: BranchSite<'_>,
        pool: &mut Vec<Target>,
    ) -> Option<FarKind> {
        if self.bitness() != Bitness::Bits64
            || self.far_branch == FarBranch::None
            || site.inst.address_size() == Some(Bitness::Bits32)
        {
            return None;
        }
        let bnd = site.inst.repeat_prefix() == 2;
        let mut alloc_slot = || {
            if let Some(pos) = pool.iter().position(|&t| t == site.target) {
                pos as u32
            } else {
                let s = pool.len() as u32;
                pool.push(site.target);
                s
            }
        };
        let flow = code.flow();
        match (flow.kind, flow.conditional, self.far_branch) {
            (FlowKind::DirectJump, false, FarBranch::Pool) => Some(FarKind::PoolJmp {
                slot: alloc_slot(),
                bnd,
            }),
            (FlowKind::DirectJump, false, FarBranch::JmpAbs) if !bnd => Some(FarKind::AbsJmp),
            (FlowKind::DirectJump, true, FarBranch::Pool) => Some(FarKind::PoolJcc {
                cond: Condition::ALL[usize::from(code.opcode().byte & 15)],
                slot: alloc_slot(),
                bnd,
            }),
            (FlowKind::DirectJump, true, FarBranch::JmpAbs) if !bnd => Some(FarKind::AbsJcc {
                cond: Condition::ALL[usize::from(code.opcode().byte & 15)],
            }),
            (FlowKind::DirectCall, false, FarBranch::Pool | FarBranch::JmpAbs) => {
                Some(FarKind::PoolCall {
                    slot: alloc_slot(),
                    bnd,
                })
            }
            _ => None,
        }
    }

    fn plan_sequence(
        &self,
        site: BranchSite<'_>,
        place: (u64, u64),
        target_at: impl Fn(u64) -> u64,
        test: ShortTest,
        pool: &mut Vec<Target>,
        widths: &mut Widths<'_>,
    ) -> Result<BranchWork, BlockError> {
        let (cur_ip, mask) = place;
        let error = |kind| BlockError::new(site.item, Some(site.target), kind);
        let near_rule = |code| {
            self.branch_rule(code, &test.jump(code, site.inst))
                .map_err(|e| site.err(e))
        };
        let head_inst = test.instruction(site.inst);
        let (head, tail) = match widths.previous {
            BranchWork::Sequence { head, tail, .. } => (head, tail),
            _ => {
                let near = near_rule(legacy::JMP_NEAR[self.bitness() as usize])?;
                (
                    self.branch_rule(head_inst.code(), &head_inst)
                        .map_err(|e| site.err(e))?,
                    LongJump::Near(near, near.first.len()),
                )
            }
        };
        let short_len = widths
            .plan(self.bitness(), head, &head_inst, cur_ip, |n| {
                cur_ip.wrapping_add(u64::from(n + test.distance(tail.len()))) & mask
            })
            .map_err(error)?;
        let seq = |tail| BranchWork::Sequence {
            test,
            head,
            short_len,
            tail,
        };
        let LongJump::Near(mut rule, _) = tail else {
            return Ok(seq(tail));
        };
        let prefix = u64::from(short_len + test.skip_len());
        let near_ip = cur_ip.wrapping_add(prefix) & mask;
        loop {
            let code = rule.code;
            let jump = test.jump(code, site.inst);
            match widths.plan(self.bitness(), rule, &jump, near_ip, |n| {
                target_at(prefix + u64::from(n))
            }) {
                Ok(len) => return Ok(seq(LongJump::Near(rule, len))),
                Err(
                    kind @ (BlockErrorKind::Encode(EncodeError::Displacement)
                    | BlockErrorKind::Assemble(AssembleError::UnsupportedTarget)),
                ) => {
                    if let BranchStep::Widen(wider) = legacy::branch_step(code, self.bitness()) {
                        rule = near_rule(wider)?;
                        continue;
                    }
                    if let Some(far) = self.promote_far(
                        code,
                        BranchSite {
                            inst: &jump,
                            ..site
                        },
                        pool,
                    ) {
                        return Ok(seq(LongJump::Far(far)));
                    }
                    if !matches!(kind, BlockErrorKind::Encode(EncodeError::Displacement)) {
                        return Err(error(kind));
                    }
                    return Ok(seq(LongJump::Near(
                        rule,
                        widths.fixed(code).unwrap_or(rule.first.len()),
                    )));
                }
                Err(kind) => return Err(error(kind)),
            }
        }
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
        with_spellings(&blocks, |shorter| {
            let (position, work) = self.prepare(ip, &blocks)?;
            let mut positions = [position];
            let mut passes = [work];
            settle(&mut positions, &mut passes, shorter)?;
            positions[0].write(0, &positions, &passes, output)
        })
    }

    fn prepare(
        &self,
        ip: u64,
        blocks: &[(&Block, u64)],
    ) -> Result<(Placement<'_>, Pass), BlockError> {
        let mask = self.mode.ip_mask();
        let ip = ip & mask;
        let n = self.fixups.len();
        let mut last_align = n as u32;
        let mut steps = vec![
            Step {
                growth: 0,
                work: BranchWork::None
            };
            n + 1
        ];
        let mut cur = 0u64;
        let mut record_error = None;
        for (i, f) in self.fixups.iter().enumerate() {
            match f.kind {
                Patch::Error(kind) => return Err(BlockError::new(f.item, f.target, kind)),
                Patch::Align(align) => {
                    steps[i].work = BranchWork::Align {
                        align,
                        next: last_align,
                        larger: n as u32,
                    };
                    last_align = i as u32;
                    cur += padding(ip.wrapping_add(u64::from(f.start) + cur) & mask, align) as u64;
                }
                Patch::Address { form, .. } => {
                    let result = self.check_label(f.item, f.target.unwrap(), blocks);
                    if matches!(form, AddressForm::Original) {
                        record_error = record_error.or(result.err());
                    } else {
                        result?;
                    }
                }
                Patch::Branch { rule, .. } => {
                    self.check_label(f.item, f.target.unwrap(), blocks)?;
                    steps[i].work = BranchWork::Direct {
                        rule,
                        len: rule.first.len(),
                    };
                }
            }
            steps[i + 1].growth = cur;
        }
        if let Some(error) = record_error {
            return Err(error);
        }

        // Reverse the alignment list, using the larger links as a monotone stack.
        let mut first_align = n as u32;
        while let BranchWork::Align { align, next, .. } = steps[last_align as usize].work {
            let mut larger = first_align;
            while let BranchWork::Align {
                align: size,
                larger: link,
                ..
            } = steps[larger as usize].work
                && size <= align
            {
                larger = link;
            }
            steps[last_align as usize].work = BranchWork::Align {
                align,
                next: first_align,
                larger,
            };
            first_align = last_align;
            last_align = next;
        }
        Ok((
            Placement {
                block: self,
                ip,
                mask,
                shared: Vec::new(),
                first_align,
            },
            Pass {
                steps,
                pool: Vec::new(),
                spellings: Vec::new(),
            },
        ))
    }
}

impl Placement<'_> {
    fn advance(
        &self,
        index: usize,
        blocks: &[Self],
        pass: &mut Pass,
        shorter: &mut dyn FnMut() -> bool,
    ) -> Result<bool, BlockError> {
        let (ip, mask) = (self.ip, self.mask);
        let block = self.block;
        let Pass {
            steps,
            pool,
            spellings,
        } = pass;
        let mut changed = false;
        let mut cur = 0u64;
        let mut alignment = self.first_align;
        for (i, f) in block.fixups.iter().enumerate() {
            steps[i].growth = cur;
            let cur_ip = ip.wrapping_add(u64::from(f.start) + cur) & mask;
            match f.kind {
                Patch::Align(align) => {
                    let BranchWork::Align { next, .. } = steps[i].work else {
                        unreachable!()
                    };
                    alignment = next;
                    cur += padding(cur_ip, align) as u64;
                }
                Patch::Address {
                    len,
                    form:
                        AddressForm::Moffs {
                            len: width,
                            supported,
                            ..
                        },
                    ..
                } => {
                    if steps[i].work == BranchWork::None {
                        let target = f.target.unwrap();
                        let dest = self.estimate_target(
                            index,
                            (i, cur as i64, alignment),
                            steps,
                            target,
                            blocks,
                        );
                        if !AddressKind::SignExtended.fits(dest, 4) {
                            if !supported {
                                return Err(unsupported(f.item, f.target));
                            }
                            steps[i].work = BranchWork::Memory(width);
                            changed = true;
                        }
                    }
                    if let BranchWork::Memory(width) = steps[i].work {
                        cur += u64::from(width - len);
                    }
                }
                Patch::Address { .. } => {}
                Patch::Branch { rule, flags, exact } => {
                    let item = f.item;
                    let target = f.target.unwrap();
                    let inst = &Instruction::branch(rule.code, flags);
                    let site = BranchSite { item, inst, target };
                    let initial = u64::from(rule.first.len());
                    let target_at = |len| {
                        self.estimate_target(
                            index,
                            (i, (cur + len) as i64 - initial as i64, alignment),
                            steps,
                            target,
                            blocks,
                        )
                    };
                    let prev = steps[i].work;
                    let mut widths = Widths {
                        node: i,
                        original: inst.code(),
                        previous: prev,
                        spellings,
                        shorter,
                    };
                    let next = match prev {
                        BranchWork::Direct { len, rule }
                            if rule.heads != 0
                                && len == rule.first.len()
                                && rule
                                    .first
                                    .delta(cur_ip, target_at(u64::from(len)))
                                    .is_some() =>
                        {
                            cur += u64::from(len) - initial;
                            continue;
                        }
                        BranchWork::Direct { mut rule, .. } => loop {
                            let code = rule.code;
                            match widths.plan(block.bitness(), rule, inst, cur_ip, |len| {
                                target_at(u64::from(len))
                            }) {
                                Ok(len) => break BranchWork::Direct { rule, len },
                                Err(
                                    BlockErrorKind::Encode(EncodeError::Displacement)
                                    | BlockErrorKind::Assemble(AssembleError::UnsupportedTarget),
                                ) if exact => {
                                    break prev;
                                }
                                Err(BlockErrorKind::Assemble(AssembleError::UnsupportedTarget))
                                    if !exact
                                        && code.opcode().map != 0
                                        && let Some(cond) = inst.condition() =>
                                {
                                    break block.plan_sequence(
                                        site,
                                        (cur_ip, mask),
                                        target_at,
                                        ShortTest::Inverse(cond),
                                        pool,
                                        &mut widths,
                                    )?;
                                }
                                Err(
                                    kind @ (BlockErrorKind::Encode(EncodeError::Displacement)
                                    | BlockErrorKind::Assemble(
                                        AssembleError::UnsupportedTarget,
                                    )),
                                ) if !exact => match legacy::branch_step(code, block.bitness()) {
                                    BranchStep::Widen(wider) => {
                                        rule = block
                                            .branch_rule(wider, inst)
                                            .map_err(|e| site.err(e))?;
                                    }
                                    BranchStep::ShortLoop => {
                                        break block.plan_sequence(
                                            site,
                                            (cur_ip, mask),
                                            target_at,
                                            ShortTest::Loop,
                                            pool,
                                            &mut widths,
                                        )?;
                                    }
                                    BranchStep::Terminal => {
                                        if let Some(far) = block.promote_far(code, site, pool) {
                                            break BranchWork::Far(far);
                                        }
                                        if matches!(kind, BlockErrorKind::Assemble(_)) {
                                            return Err(BlockError::new(item, Some(target), kind));
                                        }
                                        break BranchWork::Direct {
                                            rule,
                                            len: widths.fixed(code).unwrap_or(rule.first.len()),
                                        };
                                    }
                                },
                                Err(kind) => {
                                    return Err(BlockError::new(item, Some(target), kind));
                                }
                            }
                        },
                        BranchWork::Sequence { test, .. } => block.plan_sequence(
                            site,
                            (cur_ip, mask),
                            target_at,
                            test,
                            pool,
                            &mut widths,
                        )?,
                        BranchWork::Far(_) => prev,
                        BranchWork::Memory(..) | BranchWork::None | BranchWork::Align { .. } => {
                            unreachable!()
                        }
                    };
                    if next != prev {
                        steps[i].work = next;
                        changed = true;
                    }
                    cur += next.len() - initial;
                }
                Patch::Error(_) => unreachable!(),
            }
        }
        steps[block.fixups.len()].growth = cur;
        Ok(changed)
    }

    fn write(
        &self,
        index: usize,
        blocks: &[Self],
        passes: &[Pass],
        output: &mut Vec<u8>,
    ) -> Result<BlockLayout, BlockError> {
        let (ip, mask) = (self.ip, self.mask);
        let block = self.block;
        let Pass { steps, pool, .. } = &passes[index];
        let skip_pool = !pool.is_empty()
            && block
                .last_terminator_end
                .is_none_or(|end| block.labels.iter().flatten().any(|&pos| pos >= end));
        let pool_bytes = pool.len() * 8;
        let skip_len = if !skip_pool {
            0
        } else if pool_bytes <= 127 {
            2
        } else {
            5
        };

        let body_len = block.bytes.len() + steps[block.fixups.len()].growth as usize;
        let code_len = body_len + skip_len;
        let total_len = code_len + pool_bytes;
        let pool_ip = ip.wrapping_add(code_len as u64) & mask;
        let saved_len = output.len();
        output.reserve(total_len);

        let resolve = |target: Target| {
            target.resolve(index, core::convert::identity, |owner, l, n| {
                blocks[owner].label_ip(l, n, |k| passes[owner].steps[k].growth)
            })
        };

        let emit_res: Result<(), BlockError> = (|| {
            let mut cursor = 0;
            for (i, f) in block.fixups.iter().enumerate() {
                let start = f.start as usize;
                output.extend_from_slice(&block.bytes[cursor..start]);
                cursor = start;
                let Step { growth, work } = steps[i];
                let cur_ip = ip.wrapping_add(start as u64 + growth) & mask;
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
                        let site = BranchSite { item, inst, target };
                        let dest = resolve(target);
                        match work {
                            BranchWork::Direct { rule, len, .. } => {
                                if flags == 0
                                    && rule.heads == HeadMask::MAX
                                    && len == rule.first.len()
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
                                let p = rule
                                    .plan(block.bitness(), inst, cur_ip, |n| {
                                        (n == len).then_some(dest)
                                    })
                                    .map_err(|kind| BlockError::new(item, Some(target), kind))?;
                                debug_assert_eq!(p.len(), len);
                                p.write(rule.code.opcode().byte, output);
                            }
                            BranchWork::Sequence {
                                test,
                                head: head_rule,
                                short_len,
                                tail,
                            } => {
                                let head = test.instruction(inst);
                                let near_ip = cur_ip
                                    .wrapping_add(u64::from(short_len + test.skip_len()))
                                    & mask;
                                let dst = cur_ip
                                    .wrapping_add(u64::from(short_len + test.distance(tail.len())))
                                    & mask;
                                head_rule
                                    .plan(block.bitness(), &head, cur_ip, |n| {
                                        (n == short_len).then_some(dst)
                                    })
                                    .map_err(|kind| BlockError::new(item, Some(target), kind))?
                                    .write(head.code().opcode().byte, output);
                                if matches!(test, ShortTest::Loop) {
                                    let skip = [0xeb, tail.len()];
                                    if !block.supports(Code::JMP_RELBRB, &skip) {
                                        return Err(unsupported(item, Some(target)));
                                    }
                                    output.extend_from_slice(&skip);
                                }
                                match tail {
                                    LongJump::Near(rule, len) => {
                                        let jump = test.jump(rule.code, inst);
                                        rule.plan(block.bitness(), &jump, near_ip, |n| {
                                            (n == len).then_some(dest)
                                        })
                                        .map_err(|kind| BlockError::new(item, Some(target), kind))?
                                        .write(rule.code.opcode().byte, output);
                                    }
                                    LongJump::Far(far) => {
                                        far.write(site, block, near_ip, dest, pool_ip, output)?
                                    }
                                }
                            }
                            BranchWork::Far(far) => {
                                far.write(site, block, cur_ip, dest, pool_ip, output)?;
                            }
                            BranchWork::Memory(..)
                            | BranchWork::None
                            | BranchWork::Align { .. } => unreachable!(),
                        }
                    }
                    Patch::Error(_) => unreachable!(),
                }
            }

            output.extend_from_slice(&block.bytes[cursor..]);
            let skip_at = output.len();
            if skip_len == 2 {
                output.extend_from_slice(&[0xeb, pool_bytes as u8]);
            } else if skip_len == 5 {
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

            for &target in pool {
                output.extend_from_slice(&resolve(target).to_le_bytes());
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
                slot.map(|(node, inner)| steps[node as usize].growth as usize + inner as usize)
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

fn with_spellings<T>(
    blocks: &[(&Block, u64)],
    mut run: impl FnMut(&mut dyn FnMut(usize) -> bool) -> Result<T, BlockError>,
) -> Result<T, BlockError> {
    let mut path = Vec::new();
    loop {
        let mut used = 0;
        let result = run(&mut |owner| {
            if used == path.len() {
                path.push((owner, false));
            }
            used += 1;
            path[used - 1].1
        })
        .map_err(|mut error| {
            error.location = blocks[error.block].0.sources.get(error.item);
            error
        });
        let Err(e) = &result else { return result };
        if used == 0
            || !matches!(
                e.kind,
                BlockErrorKind::Encode(EncodeError::Displacement)
                    | BlockErrorKind::Assemble(AssembleError::UnsupportedTarget)
            )
        {
            return result;
        }
        // Only a block supplying a label to the failed layout can change its displacement.
        let mut related = vec![false; blocks.len()];
        let mut pending = vec![e.block];
        related[e.block] = true;
        while let Some(owner) = pending.pop() {
            let block = blocks[owner].0;
            for target in block.targets() {
                if let Target::Block(other, ..) = target
                    && !related[other]
                {
                    related[other] = true;
                    pending.push(other);
                }
            }
        }
        let Some(i) = path[..used]
            .iter()
            .rposition(|&(owner, shorter)| related[owner] && !shorter)
        else {
            return result;
        };
        path.truncate(i + 1);
        path[i].1 = true;
    }
}

fn settle(
    blocks: &mut [Placement<'_>],
    passes: &mut [Pass],
    shorter: &mut dyn FnMut(usize) -> bool,
) -> Result<(), BlockError> {
    loop {
        let mut changed = false;
        if blocks.len() > 1 {
            for (p, pass) in blocks.iter_mut().zip(&*passes) {
                p.shared.clear();
                p.shared.extend(pass.steps.iter().map(|s| s.growth));
            }
        }
        for (i, (p, pass)) in blocks.iter().zip(&mut *passes).enumerate() {
            changed |= p
                .advance(i, blocks, pass, &mut || shorter(i))
                .map_err(|e| e.in_block(i))?;
        }
        if !changed {
            return Ok(());
        }
    }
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
    with_spellings(blocks, |shorter| {
        let mut positions = Vec::with_capacity(blocks.len());
        let mut passes = Vec::with_capacity(blocks.len());
        for (i, &(block, ip)) in blocks.iter().enumerate() {
            let (p, pass) = block.prepare(ip, blocks).map_err(|e| e.in_block(i))?;
            positions.push(p);
            passes.push(pass);
        }
        settle(&mut positions, &mut passes, shorter)?;
        positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut output = Vec::new();
                let layout = p
                    .write(i, &positions, &passes, &mut output)
                    .map_err(|e| e.in_block(i))?;
                Ok((output, layout))
            })
            .collect()
    })
}
