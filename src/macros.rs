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

// Collect the local names before emitting any instructions so forward references and
// trailing labels work without one recursive macro expansion per instruction.
#[doc(hidden)]
#[macro_export]
macro_rules! __niceasm {
    ($arch:ident $emit:ident $block:expr; $(
        $(@ $($local:ident)? $({$external:expr})? :)*
        $(
            $(.)? $op:ident $(.$suffix:tt)*
            $(
                $(
                    $(:$rel:ident:)? $($name:ident $(.$arr:tt)? $(/ $pred:ident)? $($shift:ident)?)?
                    $(# $explicit:tt)? $($value:literal)? $($({$($input:tt)*})?)^+ $([$($addr:tt)*])?
                    $(@$target:tt $(+ $add:literal)? $(- $sub:literal)?)?
                )!+
            ),+
            $(=> $config:expr)?
        )? ;
    )*) => {
        $crate::__niceasm!(@lines $arch $emit $block; [$($($(stringify!($local),)?)*)*]
        $(
            $(@($($local)? $({$external})?))*
            $([$op $(.$suffix)*
                $(( $(
                    $(:$rel:)? $($name $(.$arr)? $(/ $pred)? $($shift)?)? $(# $explicit)? $($value)? $($({$($input)*})?)^+ $([$($addr)*])?
                    $(@$target $(+ $add)? $(- $sub)?)?
                )!+ ))+
                $(=> $config)?
            ])?;
        )*)
    };
    (@lines $arch:ident $emit:ident $block:expr; $names:tt $(
        $(@($label:tt))* $([$($row:tt)+])?;
    )*) => {{
        let block: &mut $crate::$arch::Block = {
            use ::core::borrow::BorrowMut as _;
            ($block).borrow_mut()
        };
        let labels = $names.map(|_: &str| block.label());
        let _ = &labels;
        $(
            $(block.place($crate::__niceasm!(@get ($names labels) $label));)*
            $($crate::__niceasm!(@row $arch $emit block ($names labels) $($row)+);)?
        )*
    }};
    (@get $labels:tt {$value:expr}) => { $value };
    (@get ($names:tt $labels:ident) $name:ident) => {
        $labels[const {
            let names: &[&str] = &$names;
            let key = stringify!($name).as_bytes();
            let mut found = None;
            let mut i = 0;
            while i < names.len() {
                let s = names[i].as_bytes();
                let mut j = 0;
                while j < s.len() && j < key.len() && s[j] == key[j] { j += 1; }
                if j == s.len() && j == key.len() {
                    assert!(found.is_none(), concat!("duplicate label @", stringify!($name)));
                    found = Some(i);
                }
                i += 1;
            }
            found.expect(concat!("undefined label @", stringify!($name)))
        }]
    };
    (@target $arch:ident $labels:tt $name:tt $($offset:tt)*) => {
        $crate::$arch::Target::from($crate::__niceasm!(@get $labels $name)) $($offset)*
    };
    (@row x86 $emit:ident $b:ident $labels:tt align ($n:tt)) => {
        $b.align($n)
    };
    (@row $arch:ident $emit:ident $b:ident $labels:tt balign ($n:tt)) => {
        $b.align($n)
    };
    (@row $arch:ident $emit:ident $b:ident $labels:tt align ($n:tt)) => {
        $crate::__niceasm!(@row $arch $emit $b $labels p2align ($n))
    };
    (@row $arch:ident $emit:ident $b:ident $labels:tt p2align ($n:tt)) => {
        $b.align(1u32.checked_shl($n).unwrap_or(0))
    };
    (@row $arch:ident $emit:ident $b:ident $labels:tt byte $(($v:tt))+) => {
        $b.bytes(&[$($v),+])
    };
    (@row $arch:ident $emit:ident $b:ident $labels:tt $($row:tt)*) => {
        $crate::$emit!(@row $b $labels $($row)*)
    };
    (@reg $arch:ident {$reg:expr}) => { $reg };
    (@reg $arch:ident $reg:ident) => {
        const { $crate::$arch::Register::from_name(stringify!($reg))
            .expect(concat!("unknown register ", stringify!($reg))) }
    };
    (@integer $v:literal) => {
        const {
            let n: i128 = $v;
            assert!(n >= i64::MIN as i128 && n <= u64::MAX as i128);
            n as u64
        }
    };
}
