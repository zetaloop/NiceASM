use super::{DecodeError, Decoder, Instruction};

pub(crate) trait Decode<I = ()> {
    type Params: Sync;

    fn read(
        params: &Self::Params,
        decoder: &mut Decoder<'_>,
        input: I,
        instruction: &mut Instruction,
    ) -> Result<(), DecodeError>;
}

pub(crate) type Read<I, P> =
    fn(&P, &mut Decoder<'_>, I, &mut Instruction) -> Result<(), DecodeError>;
