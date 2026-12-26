use super::{Block, Condition, Imm, Memory, Offset, Operand, RegOperand, Register, Writeback};

impl Block<'_> {
    #[doc(hidden)]
    pub const fn capacity(mut rows: &[(bool, usize)]) -> (usize, usize) {
        let (mut fixups, mut bytes) = (0, 0);
        while let Some((&(patch, len), rest)) = rows.split_first() {
            fixups += patch as usize;
            bytes += len;
            rows = rest;
        }
        (fixups, bytes)
    }
}

impl Offset {
    #[doc(hidden)]
    pub const fn immediate(n: i64) -> Self {
        Self::Immediate(Imm::new(n as u64))
    }
}

impl Operand {
    #[doc(hidden)]
    pub const fn named(name: &str) -> Option<Self> {
        if let Some(r) = Register::from_name(name) {
            Some(Self::reg(r))
        } else if let Some(c) = Condition::from_name(name) {
            Some(Self::Condition(c))
        } else {
            None
        }
    }

    #[doc(hidden)]
    pub const fn address(
        base: RegOperand,
        offset: Option<Offset>,
        writeback: Writeback,
    ) -> Option<Self> {
        let Some(offset) = offset else { return None };
        Some(Self::Memory(Memory {
            base,
            offset,
            writeback,
        }))
    }
}

/// Appends A64 instructions to a block. `@name` refers to a local label,
/// `@{expr}` supplies a target, and `{expr}` inserts a Rust operand.
///
/// ```
/// use niceasm::aarch64::Block;
/// let mut b = Block::new();
/// let message = b.label();
/// niceasm::aarch64!(b;
///     adrp x0, @{message};
///     add x0, x0, :lo12:@{message};
///     ret;
///     .balign 16;
///     @{message}: .byte 72, 105, 0;
/// );
/// let (bytes, layout) = b.encode(0x1ff8).unwrap();
/// assert_eq!(&bytes[layout.label_offset(message).unwrap()..], b"Hi\0");
/// ```
#[macro_export]
macro_rules! aarch64 {
    (@reserve $b:ident $plans:ident; $($(@ $label:tt)* $([$op:ident $($args:tt)*])?;)*) => {
        let __niceasm_capacity = const {
            $crate::aarch64::Block::capacity(&[$(
                $({ let _ = ::core::stringify!($label); (true, 0) },)*
                $($crate::aarch64!(@row [] () $op $($args)*),)?
            )*])
        };
        $b.reserve_assembly(__niceasm_capacity.0, __niceasm_capacity.1);
    };
    (@row [] () byte $(($v:tt))+) => { (false, $crate::__niceasm!(@count $($v)+)) };
    (@row [] () align $($args:tt)*) => { (true, 0) };
    (@row [] () balign $($args:tt)*) => { (true, 0) };
    (@row [] () p2align $($args:tt)*) => { (true, 0) };
    (@row $b:tt $labels:tt $op:ident ()) => {
        $crate::aarch64!(@emit ($b $labels $op) [] [])
    };
    (@row $b:tt $labels:tt $op:ident $(.$cond:ident)? $(($($arg:tt)+))+) => {
        $crate::aarch64!(@args ($b $labels $op) [] $((.$cond))? $(($($arg)+))+)
    };
    // The target value is independent of the operand used for selection.
    (@args $ctx:tt [$($done:tt)*] (@ $($target:tt)+)) => {
        $crate::aarch64!(@emit $ctx [$($done)* ([] ::core::option::Option::Some($crate::aarch64::Operand::Address(0)))] [false $($target)+])
    };
    (@args $ctx:tt [$($done:tt)*] (:lo12:@ $($target:tt)+)) => {
        $crate::aarch64!(@emit $ctx [$($done)* ([] ::core::option::Option::Some($crate::aarch64::Operand::Immediate(0)))] [true $($target)+])
    };
    (@args $ctx:tt $done:tt ([$base:tt, :lo12:@ $($target:tt)+])) => {
        $crate::aarch64!(@args $ctx $done ([$base]) [true $($target)+])
    };
    // A post-index or a shift follows its operand after a comma.
    (@args $ctx:tt $done:tt ([$base:tt]) ($($offset:tt)+)) => {
        $crate::aarch64!(@memory ($ctx $done [] Post $base) $($offset)+)
    };
    (@args $ctx:tt $done:tt ([$base:tt, $($offset:tt)+] !) $($tail:tt)*) => {
        $crate::aarch64!(@memory ($ctx $done [$($tail)*] Pre $base) $($offset)+)
    };
    (@args $ctx:tt $done:tt ([$base:tt $(, $($offset:tt)+)?]) $($tail:tt)*) => {
        $crate::aarch64!(@memory ($ctx $done [$($tail)*] None $base) $($($offset)+)?)
    };
    (@args $ctx:tt $done:tt ($($source:tt)+) ($kind:ident $(#)? $amount:literal)) => {
        $crate::aarch64!(@input ($ctx $done [] ($kind $amount)) $($source)+)
    };
    (@args $ctx:tt $done:tt ($($source:tt)+) ($kind:ident $(#)? {$amount:expr})) => {
        $crate::aarch64!(@input ($ctx $done [] ($kind $amount, @)) $($source)+)
    };
    (@args $ctx:tt $done:tt ($($arg:tt)+) $($tail:tt)*) => {
        $crate::aarch64!(@input ($ctx $done [$($tail)*]) $($arg)+)
    };
    (@args $ctx:tt $done:tt $([$($binding:tt)*])?) => {
        $crate::aarch64!(@emit $ctx $done [$($($binding)*)?])
    };
    // The final address operand and page bindings identify words that need a fixup.
    (@input (([] () $($op:tt)*) $done:tt [$($tail:tt)*] $($shift:tt)*) $($value:tt)*) => {
        $crate::aarch64!(@args ([] () $($op)*) $done $($tail)*)
    };
    // An identifier in the dependency list is a static register. `@` and braces require Rust values.
    (@input $next:tt # {$value:expr}) => {
        $crate::aarch64!(@take $next [@] $crate::__niceasm::immediate::<$crate::aarch64::Operand, _>($value))
    };
    (@input $next:tt {$value:expr}) => {
        $crate::aarch64!(@take $next [@] ::core::option::Option::Some(<$crate::aarch64::Operand as ::core::convert::From<_>>::from($value)))
    };
    (@input $next:tt $reg:ident . $arr:tt [$lane:literal]) => {
        $crate::aarch64!(@take $next [] ::core::option::Option::Some($crate::aarch64!(@operand $reg.$arr[$lane])))
    };
    (@input $next:tt $reg:ident . $arr:tt [$lane:expr]) => {
        $crate::aarch64!(@take $next [@] ::core::option::Option::Some($crate::aarch64!(@operand $reg.$arr[$lane])))
    };
    (@input $next:tt $(#)? $value:literal) => {
        $crate::aarch64!(@take $next [] ::core::option::Option::Some($crate::aarch64::Operand::Immediate($crate::__niceasm!(@integer $value))))
    };
    (@input $next:tt $($value:tt)+) => {
        $crate::aarch64!(@take $next [] ::core::option::Option::Some($crate::aarch64!(@operand $($value)+)))
    };
    (@take ($ctx:tt [$($done:tt)*] [$($tail:tt)*]) $deps:tt $v:expr) => {
        $crate::aarch64!(@args $ctx [$($done)* ($deps $v)] $($tail)*)
    };
    (@take ($ctx:tt $done:tt [] ($kind:ident $amount:expr $(, $live:tt)?)) [$($deps:tt)*] $v:expr) => {
        $crate::aarch64!(@take ($ctx $done []) [$($deps)* $($live)?] {
            const {
                ::core::assert!(::core::option::Option::is_some(&$crate::aarch64::ModifierKind::from_name(::core::stringify!($kind)))
                    || ::core::stringify!($kind).eq_ignore_ascii_case("msl"), "unknown modifier");
            };
            match ({ $v }, $amount) {
                (::core::option::Option::Some(__niceasm_op), __niceasm_amount) => __niceasm_op.modified(::core::stringify!($kind), __niceasm_amount),
                _ => ::core::option::Option::None,
            }
        })
    };
    (@memory (([] () $($op:tt)*) $done:tt [] $wb:ident $base:tt) $($offset:tt)*) => { (false, 4) };
    (@memory $next:tt) => { $crate::aarch64!(@memory $next 0) };
    (@memory $next:tt # {$v:expr}) => {
        $crate::aarch64!(@address $next [@] ::core::convert::TryFrom::try_from($v).ok().map($crate::aarch64::Offset::immediate))
    };
    (@memory $next:tt $(#)? $v:literal) => {
        $crate::aarch64!(@address $next [] ::core::option::Option::Some($crate::aarch64::Offset::immediate($v)))
    };
    (@memory $next:tt {$v:expr}) => {
        $crate::aarch64!(@address $next [@] ::core::convert::TryFrom::try_from($v).ok())
    };
    (@memory $next:tt $r:ident) => {
        $crate::aarch64!(@address $next [] ::core::option::Option::Some($crate::aarch64::Offset::Register($crate::aarch64!(@base $r))))
    };
    (@memory $next:tt $reg:tt, $kind:ident # $n:tt) => {
        $crate::aarch64!(@memory $next $reg, $kind $n)
    };
    (@memory $next:tt $reg:tt, $kind:ident {$n:expr}) => {
        $crate::aarch64!(@index $next [$reg @] $reg $kind $n)
    };
    (@memory $next:tt $reg:tt, $kind:ident $($n:literal)?) => {
        $crate::aarch64!(@index $next [$reg] $reg $kind $crate::aarch64!(@amount $($n)?))
    };
    (@amount) => { 0 };
    (@amount $n:literal) => { $n };
    (@index $next:tt $deps:tt $reg:tt $kind:ident $n:expr) => {
        $crate::aarch64!(@address $next $deps ::core::option::Option::Some($crate::aarch64::Offset::Register(
            $crate::aarch64::RegOperand::modified($crate::__niceasm!(@reg aarch64 $reg),
                const { $crate::aarch64::ModifierKind::from_name(::core::stringify!($kind)).expect("unknown register modifier") }, $n))))
    };
    (@base $r:ident) => { $crate::aarch64::RegOperand::vector($crate::__niceasm!(@reg aarch64 $r), ::core::option::Option::None, ::core::option::Option::None) };
    (@base {$r:expr}) => {{ ::core::convert::From::from($r) }};
    (@address ($ctx:tt $done:tt $tail:tt $wb:ident $base:tt) [$($deps:tt)*] $offset:expr) => {
        $crate::aarch64!(@take ($ctx $done $tail) [$base $($deps)*] $crate::aarch64::Operand::address(
            $crate::aarch64!(@base $base), $offset, $crate::aarch64::Writeback::$wb))
    };
    (@emit ([] () $op:ident) $ops:tt [$low:tt $($target:tt)+]) => { (true, 0) };
    (@emit ([] () $op:ident) $ops:tt []) => {
        if $crate::aarch64!(@name $op).takes_target() { (true, 0) } else { (false, 4) }
    };
    (@emit ($b:ident $labels:tt $op:ident) [$( ([$($id:ident)*] $arg:expr) )*] $binding:tt) => {{
        let __niceasm_input = &const {
            $crate::__niceasm!(@operands [] [$($arg),*] __niceasm_ops {
                let __niceasm_inst = $crate::aarch64::Instruction::template($crate::aarch64!(@name $op), &mut __niceasm_ops);
                ::core::option::Option::Some((__niceasm_ops, $crate::aarch64::Block::template(__niceasm_inst, $crate::aarch64!(@binding $binding))))
            } else ::core::option::Option::None)
        };
        let __niceasm_target: ::core::option::Option<($crate::aarch64::Target, ::core::primitive::bool)> =
            $crate::aarch64!(@target $labels $binding);
        let __niceasm_inst = match __niceasm_input {
            ::core::option::Option::Some((__niceasm_ops, __niceasm_word)) => $crate::aarch64::Block::select(
                $b, $crate::aarch64!(@name $op), __niceasm_ops, $crate::aarch64!(@binding $binding), *__niceasm_word),
            ::core::option::Option::None => ::core::result::Result::Err($crate::aarch64::Error::Operand),
        };
        $b.append_word(__niceasm_inst, __niceasm_target.map(|(__niceasm_address, _)| __niceasm_address))
    }};
    (@emit ($b:ident $labels:tt $op:ident) [$( ($deps:tt $arg:expr) )*] $binding:tt) => {
        $crate::__niceasm!(@operands [] [$($arg),*] __niceasm_ops {
            let __niceasm_target = $crate::aarch64!(@target $labels $binding);
            let __niceasm_name = $crate::aarch64!(@name $op);
            __niceasm_name.resolve_address(&mut __niceasm_ops);
            $b.prepared($crate::aarch64::Block::assemble($b, __niceasm_name, &__niceasm_ops), __niceasm_target)
        } else $b.prepared(::core::result::Result::Err($crate::aarch64::Error::Operand), ::core::option::Option::None))
    };
    (@name $op:ident) => {
        const { $crate::aarch64::Mnemonic::from_name(::core::stringify!($op))
            .expect(::core::concat!("unknown A64 mnemonic ", ::core::stringify!($op))) }
    };
    (@binding []) => { ::core::option::Option::None };
    (@binding [$low:tt $($dest:tt)+]) => { ::core::option::Option::Some($low) };
    (@target $labels:tt []) => { ::core::option::Option::None };
    (@target $labels:tt [$low:tt $($dest:tt)+]) => {
        ::core::option::Option::Some(($crate::__niceasm!(@target aarch64 $labels $($dest)+), $low))
    };
    (@operand .$cond:ident) => {
        $crate::aarch64::Operand::Condition(const {
            $crate::aarch64::Condition::from_name(::core::stringify!($cond))
                .expect(::core::concat!("unknown condition ", ::core::stringify!($cond)))
        })
    };
    (@operand $reg:ident . $arr:tt $([$lane:expr])?) => {
        $crate::aarch64::Operand::Register($crate::aarch64::RegOperand::vector(
            $crate::__niceasm!(@reg aarch64 $reg),
            ::core::option::Option::Some(const { $crate::aarch64::Arrangement::from_name(::core::stringify!($arr)).expect("unknown vector arrangement") }),
            $crate::aarch64!(@lane $($lane)?)))
    };
    (@lane) => { ::core::option::Option::None };
    (@lane $lane:expr) => { ::core::option::Option::Some($lane) };
    (@operand $reg:ident / $pred:ident) => {
        $crate::aarch64::Operand::Register($crate::aarch64::RegOperand::predicate(
            $crate::__niceasm!(@reg aarch64 $reg), const {
                if ::core::stringify!($pred).eq_ignore_ascii_case("m") {
                    $crate::aarch64::Predication::Merge
                } else {
                    ::core::assert!(::core::stringify!($pred).eq_ignore_ascii_case("z"));
                    $crate::aarch64::Predication::Zero
                }
            }))
    };
    (@operand $name:ident) => {
        const { $crate::aarch64::Operand::named(::core::stringify!($name))
            .expect(::core::concat!("unknown register or condition ", ::core::stringify!($name))) }
    };
    (@parse $block:expr; $(
        $(@ $($local:ident)? $({$external:expr})? :)*
        $(
            $(.)? $op:ident $(.$cond:ident)?
            $(
                $(
                    $(:$rel:ident:)? $($name:ident $(.$arr:tt)? $(/ $pred:ident)?)?
                    $(# $explicit:tt)? $($value:literal)? $({$($input:tt)*})? $([$($addr:tt)*])?
                    $(@$target:tt $(+ $add:literal)? $(- $sub:literal)?)?
                )!+
            ),+
        )? ;
    )*) => {
        $crate::__niceasm!(@lines aarch64 $block; [$($($(::core::stringify!($local),)?)*)*]
        $(
            $(@($($local)? $({$external})?))*
            $([$op $(.$cond)?
                $(( $(
                    $(:$rel:)? $($name $(.$arr)? $(/ $pred)?)? $(# $explicit)? $($value)? $({$($input)*})? $([$($addr)*])?
                    $(@$target $(+ $add)? $(- $sub)?)?
                )!+ ))+
            ])?;
        )*)
    };
    ($block:expr; $($source:tt)*) => { $crate::aarch64!(@parse $block; $($source)* ;) };
}
