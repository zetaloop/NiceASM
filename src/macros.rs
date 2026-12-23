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

// Collect the local names before emitting any instructions so forward references and
// trailing labels work without one recursive macro expansion per instruction.
#[doc(hidden)]
#[macro_export]
macro_rules! __niceasm {
    ($arch:ident $block:expr; $(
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
        $crate::__niceasm!(@lines $arch $block; [$($($(stringify!($local),)?)*)*]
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
    (@lines $arch:ident $block:expr; $names:tt $(
        $(@($label:tt))* $([$op:ident $($args:tt)*])?;
    )*) => {{
        let block: &mut $crate::$arch::Block = {
            use ::core::borrow::BorrowMut as _;
            ($block).borrow_mut()
        };
        $crate::__niceasm!(@reserve $arch block; $($(@ $label)* $([$op $($args)*])?;)*);
        let labels = $names.map(|_: &str| block.label());
        let _ = &labels;
        $(
            $(block.place($crate::__niceasm!(@get ($names labels) $label));)*
            $($crate::__niceasm!(@row $arch block ($names labels) $op $($args)*);)?
        )*
    }};
    (@reserve aarch64 $b:ident; $($(@ $label:tt)* $([$op:ident $($args:tt)*])?;)*) => {
        $crate::__niceasm!(@runs $b; $(
            $({ let _ = stringify!($label); false },)*
            $($crate::aarch64!(@row [] () $op $($args)*),)?
        )*)
    };
    (@reserve x86 $b:ident; $($(@ $label:tt)* $([$op:ident $($args:tt)*])?;)*) => {
        $crate::__niceasm!(@runs $b; $($($crate::x86!(@fixed $op $($args)*),)?)*)
    };
    (@reserve $arch:ident $b:ident; $($rows:tt)*) => {};
    (@runs $b:ident; $($row:expr,)*) => {{
        // Adjacent position-independent instructions share a layout node.
        let (nodes, units) = const {
            let mut rows: &[bool] = &[$($row),*];
            let (mut nodes, mut units, mut fixed) = (0, 0, false);
            while let Some((&next, rest)) = rows.split_first() {
                nodes += (!next || !fixed) as usize;
                units += next as usize;
                fixed = next;
                rows = rest;
            }
            (nodes, units)
        };
        $b.reserve_assembly(nodes, units);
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
