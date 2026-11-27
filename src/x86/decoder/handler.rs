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
pub(crate) struct Static(*const ());

// bind only stores shared static references to Sync parameters.
unsafe impl Sync for Static {}

#[derive(Clone, Copy)]
pub(crate) struct Handler<I, P = Static> {
    read: fn(P, &mut Decoder<'_>, I, &mut Instruction) -> Result<(), DecodeError>,
    params: P,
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
}

impl<I, P: Copy + Sync> Handler<I, P> {
    pub(crate) const fn with<D: Decode<I, Params = P>>(params: P) -> Self {
        Self {
            read: |p, d, input, inst| D::read(&p, d, input, inst),
            params,
        }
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
