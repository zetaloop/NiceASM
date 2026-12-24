use super::{Code, Encoding, Error, Instruction, Isa, ItSlot, ItState, generated};

/// One instruction in instruction-fetch byte order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Encoded {
    bytes: [u8; 4],
    len: u8,
}

impl Encoded {
    fn new(code: Code, word: u32) -> Self {
        Self::raw(code.form().encoding, word)
    }
    pub(super) fn raw(encoding: Encoding, word: u32) -> Self {
        let bits = if encoding == Encoding::Wide {
            word.rotate_left(16)
        } else {
            word
        };
        Self {
            bytes: bits.to_le_bytes(),
            len: encoding.byte_len() as u8,
        }
    }

    pub const fn byte_len(&self) -> usize {
        self.len as usize
    }

    pub const fn bytes(&self) -> &[u8] {
        self.bytes.split_at(self.byte_len()).0
    }

    fn word(&self, code: Code) -> u32 {
        let word = u32::from_le_bytes(self.bytes);
        if code.form().encoding == Encoding::Wide {
            word.rotate_left(16)
        } else {
            word
        }
    }
}

impl AsRef<[u8]> for Encoded {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

/// Emits just this instruction, including a single slot of a Thumb IT block.
pub fn encode(instruction: &Instruction, ip: u32) -> Result<Encoded, Error> {
    encode_word(instruction, ip, instruction.fields)
}

fn encode_word(inst: &Instruction, ip: u32, mut fields: u32) -> Result<Encoded, Error> {
    if let Some(rule) = inst.code.relative() {
        fields |= rule.encode(inst.code.isa().pc(ip), inst.target)?;
    }
    Ok(Encoded::new(inst.code, fields))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Record {
    inst: Instruction,
    ip: u32,
    state: ItState,
    raw: Encoded,
}

impl Record {
    /// Includes constrained fields that differ from the canonical encoding.
    pub fn effects(&self) -> super::Effects<'_> {
        use super::effects::Original;
        let mut effects = self.inst.effects();
        let code = self.inst.code;
        let word = self.raw.word(code);
        let rn = word >> 16 & 15;
        if code.copied_source() && rn != word & 15 {
            effects.original = Original::Source(super::Register::ALL[rn as usize]);
        } else if code.reserved() >> 28 == 15 && word >> 28 != 14 {
            effects.original = Original::Condition(super::Condition::ALL[(word >> 28) as usize]);
        } else if matches!(code, Code::STM_T2 | Code::STMDB_T1) && word & 0x8000 != 0 {
            effects.original = Original::ListPc;
        }
        effects
    }

    pub const fn instruction(&self) -> &Instruction {
        &self.inst
    }

    pub const fn ip(&self) -> u32 {
        self.ip
    }

    /// Includes PC as the register source of BX at this placement.
    pub fn branch_target(&self) -> Option<u32> {
        self.inst.branch_at(self.ip)
    }

    pub const fn it_state(&self) -> ItState {
        self.state
    }

    pub fn bytes(&self) -> &[u8] {
        self.raw.bytes()
    }

    pub fn unpredictable(&self) -> bool {
        let code = self.inst.code;
        let word = self.raw.word(code);
        !self.state.valid()
            || self.inst.unpredictable()
            || code.canonical(word) != word
            || self.inst.bx_pc() && self.branch_target().is_none()
    }

    pub fn encode(&self, ip: u32) -> Result<Encoded, Error> {
        if ip != self.ip && self.inst.bx_pc() {
            let target = self.inst.branch_at(ip).ok_or(Error::Alignment)?;
            if self.branch_target() != Some(target) {
                return Err(Error::Displacement);
            }
        }
        if ip == self.ip || self.inst.code.relative().is_none() {
            return Ok(self.raw);
        }
        self.rebuild(&self.inst, ip)
    }

    pub(super) fn rebuild(&self, updated: &Instruction, ip: u32) -> Result<Encoded, Error> {
        let code = updated.code;
        let mut keep = code.reserved()
            & self.inst.code.reserved()
            & !(code.form().value ^ self.inst.code.form().value);
        let raw = self.raw.word(self.inst.code);
        if code == self.inst.code {
            keep |= code.zero_sign(raw) & code.zero_sign(updated.fields);
        }
        if code.copied_source()
            && self.inst.code.copied_source()
            && (updated.fields ^ raw) & 15 == 0
        {
            keep |= 0xf0000;
        }
        if code == self.inst.code
            && let Some(rule) = code.relative()
            && updated.target.wrapping_sub(rule.base(code.isa().pc(ip)))
                == self
                    .inst
                    .target
                    .wrapping_sub(rule.base(code.isa().pc(self.ip)))
        {
            return Ok(Encoded::new(code, raw ^ self.inst.fields ^ updated.fields));
        }
        if let Some(expansion) = code.expansion()
            && self.inst.code.expansion() == Some(expansion)
        {
            keep |= expansion.inherit(updated, raw);
        }
        let fields = updated.fields & !keep | raw & keep;
        encode_word(updated, ip, fields)
    }

    pub fn edit(
        &mut self,
        edit: impl FnOnce(&mut Instruction) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut updated = self.inst;
        edit(&mut updated)?;
        let code = updated.code;
        if code.form().encoding != self.inst.code.form().encoding || updated.slot != self.inst.slot
        {
            return Err(Error::Layout);
        }
        self.raw = self.rebuild(&updated, self.ip)?;
        self.inst = updated;
        Ok(())
    }
}

#[derive(Clone)]
pub struct Decoder<'a> {
    isa: Isa,
    data: &'a [u8],
    start: u32,
    position: usize,
    state: ItState,
}

impl<'a> Decoder<'a> {
    pub const fn new(isa: Isa, data: &'a [u8], ip: u32) -> Self {
        Self {
            isa,
            data,
            start: ip,
            position: 0,
            state: ItState(0),
        }
    }

    pub const fn thumb(data: &'a [u8], ip: u32, state: ItState) -> Self {
        Self {
            state,
            ..Self::new(Isa::T32, data, ip)
        }
    }

    pub const fn isa(&self) -> Isa {
        self.isa
    }

    pub const fn position(&self) -> usize {
        self.position
    }

    pub const fn ip(&self) -> u32 {
        self.start.wrapping_add(self.position as u32)
    }

    pub const fn it_state(&self) -> ItState {
        self.state
    }

    #[inline]
    fn half(&mut self) -> Result<u32, Error> {
        let Some(b) = self.data[self.position..].first_chunk() else {
            self.position = self.data.len();
            return Err(Error::NoMoreBytes);
        };
        self.position += 2;
        Ok(u16::from_le_bytes(*b) as u32)
    }

    #[inline(always)]
    fn read(&mut self) -> Result<(Instruction, u32), Error> {
        let pc = self.isa.pc(self.ip());
        let (word, slot, code) = match self.isa {
            Isa::A32 => {
                let Some(bytes) = self.data[self.position..].first_chunk() else {
                    self.position = self.data.len();
                    return Err(Error::NoMoreBytes);
                };
                self.position += 4;
                let word = u32::from_le_bytes(*bytes);
                (
                    word,
                    ItSlot::Outside,
                    generated::identify(Encoding::Arm, word),
                )
            }
            Isa::T32 => {
                let first = self.half()?;
                let (encoding, word) = if Encoding::thumb(first) == Encoding::Wide {
                    (Encoding::Wide, first << 16 | self.half()?)
                } else {
                    (Encoding::Narrow, first)
                };
                let slot = self.state.slot();
                let code = generated::identify(encoding, word);
                self.state = self.state.after(code, word);
                (word, slot, code)
            }
        };
        let code = code.ok_or(Error::UnknownInstruction)?;
        let mut inst = Instruction {
            code,
            fields: word,
            target: 0,
            slot,
        };
        let transform = code.form().transform;
        if transform != 0 {
            generated::transform(&mut inst, pc, transform);
        }
        Ok((inst, word))
    }

    #[inline]
    pub fn decode(&mut self) -> Result<Instruction, Error> {
        self.read().map(|(i, _)| i)
    }

    pub fn decode_record(&mut self) -> Result<Record, Error> {
        let ip = self.ip();
        let state = self.state;
        let (inst, word) = self.read()?;
        Ok(Record {
            inst,
            ip,
            state,
            raw: Encoded::new(inst.code, word),
        })
    }
}

impl Decoder<'_> {
    /// Iterates over the remaining instructions with their original addresses and encodings.
    pub fn records(mut self) -> impl core::iter::FusedIterator<Item = Result<Record, Error>> {
        core::iter::from_fn(move || (self.position < self.data.len()).then(|| self.decode_record()))
            .fuse()
    }
}

impl Iterator for Decoder<'_> {
    type Item = Result<Instruction, Error>;
    fn next(&mut self) -> Option<Self::Item> {
        (self.position < self.data.len()).then(|| self.decode())
    }
}

impl core::iter::FusedIterator for Decoder<'_> {}
