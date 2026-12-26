#[cfg(any(feature = "aarch64", feature = "x86"))]
macro_rules! pass {
    ($e:expr) => {
        match $e {
            Ok(v) => v,
            Err(e) => return Err(e),
        }
    };
}

macro_rules! immediates {
    ($($kind:ty),*) => {
        $(impl From<$kind> for Operand {
            fn from(value: $kind) -> Self {
                Self::Immediate((value as u64).into())
            }
        })*
    };
}
pub(crate) use immediates;

macro_rules! assembly_target {
    ($(#[$attr:meta])* $trait:ident, $key:ty, $get:ident) => {
        $(#[$attr])*
        pub trait $trait {
            type Cpu: cpu::Target + ?Sized;
            fn $get(&self) -> $key;
            fn cpu(&self) -> Option<&Self::Cpu>;
        }

        impl $trait for $key {
            type Cpu = cpu::Profile;
            fn $get(&self) -> $key { *self }
            fn cpu(&self) -> Option<&Self::Cpu> { None }
        }

        impl<C: cpu::Target + ?Sized> $trait for ($key, &C) {
            type Cpu = C;
            fn $get(&self) -> $key { self.0 }
            fn cpu(&self) -> Option<&C> { Some(self.1) }
        }
    };
}
pub(crate) use assembly_target;

#[cfg(feature = "alloc")]
macro_rules! block_inputs {
    ($ip:ty) => {
        /// An instruction supplied to a block, optionally in a fixed original encoding.
        pub trait BlockInput {
            /// The semantic instruction used to identify direct targets.
            fn instruction(&self) -> &Instruction;

            /// The original encoding of that instruction when its physical layout is fixed.
            fn record(&self) -> Option<&Record> {
                None
            }
        }

        impl BlockInput for Instruction {
            fn instruction(&self) -> &Instruction {
                self
            }
        }

        impl BlockInput for Record {
            fn instruction(&self) -> &Instruction {
                self.instruction()
            }

            fn record(&self) -> Option<&Record> {
                Some(self)
            }
        }

        impl<T: BlockInput + ?Sized> BlockInput for &T {
            fn instruction(&self) -> &Instruction {
                (*self).instruction()
            }

            fn record(&self) -> Option<&Record> {
                (*self).record()
            }
        }

        /// A block input at its original instruction address.
        pub trait BlockEntry {
            type Input: BlockInput;

            /// Returns the original instruction pointer and the input to place there.
            fn entry(&self) -> ($ip, &Self::Input);
        }

        impl BlockEntry for ($ip, Instruction) {
            type Input = Instruction;

            fn entry(&self) -> ($ip, &Instruction) {
                (self.0, &self.1)
            }
        }

        impl BlockEntry for Record {
            type Input = Self;

            fn entry(&self) -> ($ip, &Self) {
                (self.ip(), self)
            }
        }

        impl<T: BlockEntry + ?Sized> BlockEntry for &T {
            type Input = T::Input;

            fn entry(&self) -> ($ip, &Self::Input) {
                (*self).entry()
            }
        }
    };
}
#[cfg(feature = "alloc")]
pub(crate) use block_inputs;

#[cfg(feature = "alloc")]
pub mod assembly {
    use core::borrow::BorrowMut;

    pub trait Receiver<B>: BorrowMut<B> {
        #[inline]
        fn __niceasm_block(&mut self) -> &mut B {
            self.borrow_mut()
        }
    }

    impl<B, T: BorrowMut<B> + ?Sized> Receiver<B> for T {}

    pub const fn label(names: &[&str], key: &str, duplicate: &str) -> Option<usize> {
        let key = key.as_bytes();
        let mut found = None;
        let mut i = 0;
        while i < names.len() {
            let s = names[i].as_bytes();
            if s.len() == key.len() {
                let mut j = 0;
                while j < s.len() && s[j] == key[j] {
                    j += 1;
                }
                if j == s.len() {
                    assert!(found.is_none(), "{}", duplicate);
                    found = Some(i);
                }
            }
            i += 1;
        }
        found
    }

    pub const fn integer(n: i128) -> Option<u64> {
        if n >= i64::MIN as i128 && n <= u64::MAX as i128 {
            Some(n as u64)
        } else {
            None
        }
    }

    pub fn immediate<T: From<u64>, V>(value: V) -> Option<T>
    where
        i128: TryFrom<V>,
    {
        integer(i128::try_from(value).ok()?).map(T::from)
    }
}

// Collect the local names before emitting any instructions so forward references and
// trailing labels work without one recursive macro expansion per instruction.
#[doc(hidden)]
#[cfg(feature = "alloc")]
#[macro_export]
macro_rules! __niceasm {
    (@lines $arch:ident $block:expr; $names:tt $(
        $(@($label:tt))* $([$op:ident $($args:tt)*])?;
    )*) => {{
        let __niceasm_block: &mut $crate::$arch::Block = {
            use $crate::__niceasm::Receiver as _;
            ($block).__niceasm_block()
        };
        $crate::$arch!(@reserve __niceasm_block __niceasm_plans; $($(@ $label)* $([$op $($args)*])?;)*);
        let __niceasm_labels = $names.map(|_: &::core::primitive::str| __niceasm_block.label());
        $(
            $(__niceasm_block.place($crate::__niceasm!(@get ($names __niceasm_labels) $label));)*
            $($crate::__niceasm!(@row $arch __niceasm_block ($names __niceasm_labels __niceasm_plans) $op $($args)*);)?
        )*
    }};
    (@count $($item:tt)*) => {
        <[&::core::primitive::str]>::len(&[$(::core::stringify!($item)),*])
    };
    // End temporary borrows at each interpolated value, before evaluating the next one.
    (@operands [$($done:ident)*] [$value:expr $(, $rest:expr)*] $ops:ident $emit:block else $error:expr) => {
        match { $value } {
            ::core::option::Option::Some(__niceasm_value) =>
                $crate::__niceasm!(@operands [$($done)* __niceasm_value] [$($rest),*] $ops $emit else $error),
            ::core::option::Option::None => $error,
        }
    };
    (@operands [$($done:ident)*] [] $ops:ident $emit:block else $error:expr) => {{
        let mut $ops = [$($done),*];
        $emit
    }};
    (@get $labels:tt {$value:expr}) => { $value };
    (@get ($names:tt $labels:ident $($plans:ident)?) $name:ident) => {
        $labels[const {
            $crate::__niceasm::label(&$names, ::core::stringify!($name),
                ::core::concat!("duplicate label @", ::core::stringify!($name)))
                .expect(::core::concat!("undefined label @", ::core::stringify!($name)))
        }]
    };
    (@target $arch:ident $labels:tt $name:tt $($offset:tt)*) => {
        <$crate::$arch::Target as ::core::convert::From<_>>::from($crate::__niceasm!(@get $labels $name)) $($offset)*
    };
    (@row x86 $b:ident $labels:tt align ($n:tt)) => {
        $b.align($n)
    };
    (@row $arch:ident $b:ident $labels:tt balign ($n:tt)) => {
        $b.align($n)
    };
    (@row $arch:ident $b:ident $labels:tt align ($n:tt)) => {
        $crate::__niceasm!(@row $arch $b $labels p2align ($n))
    };
    (@row $arch:ident $b:ident $labels:tt p2align ($n:tt)) => {
        $b.align(1u32.checked_shl($n).unwrap_or(0))
    };
    (@row $arch:ident $b:ident $labels:tt byte $(($v:tt))+) => {
        $b.bytes(&[$($v),+])
    };
    (@row $arch:ident $b:ident $labels:tt $($row:tt)*) => {
        $crate::$arch!(@row $b $labels $($row)*)
    };
    (@reg $arch:ident {$reg:expr}) => {{ $reg }};
    (@reg $arch:ident $reg:ident) => {
        const { $crate::$arch::Register::from_name(::core::stringify!($reg))
            .expect(::core::concat!("unknown register ", ::core::stringify!($reg))) }
    };
    (@integer $v:literal) => {
        const { $crate::__niceasm::integer($v).expect("integer out of range") }
    };
}
