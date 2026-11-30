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

#[derive(Clone, Copy)]
struct Static(*const ());

// bind only stores shared static references to Sync parameters.
unsafe impl Sync for Static {}

#[derive(Clone, Copy)]
pub(crate) struct Handler<I> {
    read: fn(Static, &mut Decoder<'_>, I, &mut Instruction) -> Result<(), DecodeError>,
    params: Static,
}

impl<I> Handler<I> {
    pub(crate) const fn bind<D: Decode<I>>(params: &'static D::Params) -> Self {
        Self {
            read: Self::invoke::<D>,
            params: Static(std::ptr::from_ref(params).cast()),
        }
    }

    fn invoke<D: Decode<I>>(
        params: Static,
        decoder: &mut Decoder<'_>,
        input: I,
        instruction: &mut Instruction,
    ) -> Result<(), DecodeError> {
        // bind::<D> pairs this function with an &'static D::Params.
        D::read(
            unsafe { &*params.0.cast::<D::Params>() },
            decoder,
            input,
            instruction,
        )
    }

    #[inline(always)]
    pub(crate) fn run(
        &self,
        decoder: &mut Decoder<'_>,
        input: I,
        instruction: &mut Instruction,
    ) -> Result<(), DecodeError> {
        (self.read)(self.params, decoder, input, instruction)
    }
}
