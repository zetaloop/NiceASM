use super::{Decoder, Error, Instruction, decode, encode_word, generated};

/// An instruction as it was encoded at its original address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Decoded {
    instruction: Instruction,
    ip: u64,
    word: u32,
}

pub fn decode_record(word: u32, ip: u64) -> Result<Decoded, Error> {
    Ok(Decoded {
        instruction: decode(word, ip)?,
        ip,
        word,
    })
}

impl Decoded {
    pub const fn instruction(&self) -> &Instruction {
        &self.instruction
    }

    pub const fn ip(&self) -> u64 {
        self.ip
    }

    pub const fn word(&self) -> u32 {
        self.word
    }

    /// Encodes the original word at `ip`, updating its PC-relative field.
    pub fn encode(&self, ip: u64) -> Result<u32, Error> {
        encode_word(&self.instruction, self.word, ip)
    }

    /// Includes execution constraints caused by the original word's should-be bits.
    pub fn unpredictable(&self) -> bool {
        self.instruction.unpredictable() || generated::deviates(self.instruction.code(), self.word)
    }
}

impl Decoder<'_> {
    pub fn decode_record(&mut self) -> Result<Decoded, Error> {
        let ip = self.ip();
        decode_record(self.word()?, ip)
    }
}
