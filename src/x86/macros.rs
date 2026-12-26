use super::{Memory, Register};

impl Memory {
    #[doc(hidden)]
    pub const fn address(
        base: Register,
        index: Register,
        scale: u8,
        displacement: Option<i64>,
    ) -> Option<Self> {
        let Some(d) = displacement else { return None };
        Some(Self::indexed(base, index, scale, d))
    }

    #[doc(hidden)]
    pub const fn offset(n: i128) -> Option<i64> {
        if n as i64 as i128 == n {
            Some(n as i64)
        } else {
            None
        }
    }
}

/// Appends Intel instructions to an x86 block. `@name` denotes a local label,
/// `@{expr}` a caller-supplied target, and `{expr}` a Rust operand.
/// In `[rip + 8]`, `8` is a displacement from the end of the instruction.
/// `[rip + @data]` addresses a label. Width suffixes such as `pushw` select
/// the stack operand size. A trailing `=> expr` supplies [`Modifiers`](crate::x86::Modifiers).
///
/// ```
/// use niceasm::x86::{Block, Bitness::Bits64};
/// let mut b = Block::new(Bits64);
/// let offset = 8;
/// niceasm::x86!(b;
///     mov rax, [rcx + {offset}];
///     test rax, rax;
///     jz @done;
///     add rax, 1;
///     @done: ret;
/// );
/// assert_eq!(b.encode(0x1000).unwrap().0.last(), Some(&0xc3));
/// ```
#[macro_export]
macro_rules! x86 {
    (@reserve $b:ident $plans:ident; $($(@ $label:tt)* $([$op:ident $($args:tt)*])?;)*) => {
        let __niceasm = const {
            let __niceasm = &const {
                $crate::x86::Block::templates([$($($crate::x86!(@size $op $($args)*),)?)*])
            };
            // Index a separate constant at runtime so the statement table can be eliminated.
            (__niceasm.0, &{ __niceasm.1 }, &__niceasm.2)
        };
        $b.reserve_assembly(__niceasm.0, __niceasm.1[$crate::x86::Block::bitness($b) as ::core::primitive::usize]);
        let mut $plans = ::core::iter::IntoIterator::into_iter(__niceasm.2);
    };
    (@size align $($args:tt)*) => { (::core::option::Option::None, true, 0) };
    (@size balign $($args:tt)*) => { (::core::option::Option::None, true, 0) };
    (@size p2align $($args:tt)*) => { (::core::option::Option::None, true, 0) };
    (@size byte $(($v:tt))+) => { (::core::option::Option::None, false, $crate::__niceasm!(@count $($v)+)) };
    (@size $op:ident $($args:tt)*) => {
        $crate::x86!(@row [] () $op $($args)*)
    };
    (@bound @ $($target:tt)+) => { true };
    (@bound $($size:ident)? [$base:tt + @ $($target:tt)+]) => { true };
    (@bound $($size:ident)? [@$($target:tt)+]) => { true };
    (@bound $($size:ident)? [$idx:tt * $scale:tt + @$($target:tt)+]) => { true };
    (@bound $($arg:tt)*) => { false };
    (@row $b:tt $labels:tt $op:ident () $(=> $mods:expr)?) => {
        $crate::x86!(@emit $b $labels $op [] $(=> $mods)?)
    };
    (@row $b:tt $labels:tt $op:ident $(($($arg:tt)+))+ $(=> $mods:expr)?) => {
        $crate::x86!(@emit $b $labels $op [$(($($arg)+))+] $(=> $mods)?)
    };
    (@emit $b:tt $labels:tt $op:ident $args:tt => $mods:expr) => {
        $crate::x86!(@live $b $labels $op $args => $mods)
    };
    (@emit $b:tt $labels:tt $op:ident [$($args:tt)*]) => {
        $crate::x86!(@stage ($b $labels $op [$($args)*]) [] $($args)*)
    };
    // A target is evaluated at insertion, independently of the encoding fields.
    (@stage $ctx:tt [] (@ $($dest:tt)+) $($rest:tt)*) => {
        $crate::x86!(@stage $ctx [$($dest)+] $($rest)*)
    };
    (@stage $ctx:tt [] ($($size:ident)? [@ $($dest:tt)+]) $($rest:tt)*) => {
        $crate::x86!(@stage $ctx [$($dest)+] $($rest)*)
    };
    (@stage $ctx:tt [] ($($size:ident)? [$idx:ident * $scale:literal + @ $($dest:tt)+]) $($rest:tt)*) => {
        $crate::x86!(@stage $ctx [$($dest)+] $($rest)*)
    };
    (@stage $ctx:tt [] ($($size:ident)? [$base:ident + @ $($dest:tt)+]) $($rest:tt)*) => {
        $crate::x86!(@stage $ctx [$($dest)+] $($rest)*)
    };
    (@stage $ctx:tt $target:tt ($($args:tt)*) $($rest:tt)*) => {
        $crate::x86!(@stage $ctx $target $($args)* $($rest)*)
    };
    (@stage $ctx:tt $target:tt [$($args:tt)*] $($rest:tt)*) => {
        $crate::x86!(@stage $ctx $target $($args)* $($rest)*)
    };
    (@stage ($($ctx:tt)*) $target:tt @ $($rest:tt)*) => { $crate::x86!(@live $($ctx)*) };
    (@stage ($($ctx:tt)*) $target:tt {$($expr:tt)*} $($rest:tt)*) => { $crate::x86!(@live $($ctx)*) };
    (@stage $ctx:tt $target:tt $skip:tt $($rest:tt)*) => {
        $crate::x86!(@stage $ctx $target $($rest)*)
    };
    (@stage ([] () $op:ident [$(($($arg:tt)+))*]) $target:tt) => {{
        let (__niceasm_binding, __niceasm_data) = &const {
            let __niceasm_op = $crate::x86!(@name $op);
            let mut __niceasm_target = $crate::x86::Binding::Operand;
            let __niceasm_data = $crate::__niceasm!(@operands [] [$(
                $crate::x86!(@operand __niceasm_target () $($arg)+)),*] __niceasm_ops {
                __niceasm_op.resolve_address(&mut __niceasm_ops);
                ::core::option::Option::Some((__niceasm_ops, __niceasm_op.template(&__niceasm_ops)))
            } else ::core::option::Option::None);
            (__niceasm_target, __niceasm_data)
        };
        (::core::option::Option::Some((__niceasm_binding, match __niceasm_data {
            ::core::option::Option::Some((__niceasm_args, __niceasm_template)) => ::core::option::Option::Some((__niceasm_args.as_slice(), __niceasm_template)),
            ::core::option::Option::None => ::core::option::Option::None,
        })), false, 0)
    }};
    (@stage ($b:ident ($names:tt $labels:ident $plans:ident) $op:ident $args:tt) [$($($dest:tt)+)?]) => {{
        let (&__niceasm_binding, __niceasm_data) = *::core::iter::Iterator::next(&mut $plans).unwrap();
        $(let __niceasm_binding = if ::core::matches!(__niceasm_binding, $crate::x86::Binding::Target(_)) {
            $crate::x86::Binding::Target($crate::__niceasm!(@target x86 ($names $labels) $($dest)+))
        } else { __niceasm_binding };)?
        match __niceasm_data {
            ::core::option::Option::Some((__niceasm_args, __niceasm_template)) => $b.prepared(&const { $crate::x86!(@name $op) },
                __niceasm_args, __niceasm_binding, __niceasm_template),
            ::core::option::Option::None => $b.displacement_error(),
        }
    }};
    (@name $op:ident) => {
        $crate::x86::Assembly::from_name(::core::stringify!($op))
            .expect(::core::concat!("unknown x86 mnemonic ", ::core::stringify!($op)))
    };
    (@live [] () $op:ident [$(($($arg:tt)+))*] $(=> $mods:expr)?) => {
        (::core::option::Option::None, false $(|| $crate::x86!(@bound $($arg)*))*, 15)
    };
    (@live $b:ident $labels:tt $op:ident [$(($($arg:tt)+))*] $(=> $mods:expr)?) => {{
        let mut __niceasm_target = $crate::x86::Binding::Operand;
        $crate::__niceasm!(@operands [] [$(
            $crate::x86!(@operand __niceasm_target $labels $($arg)+)),*] __niceasm_ops {
            $b.bind_operands(const { $crate::x86!(@name $op) } $(.with_modifiers($mods))?,
                &mut __niceasm_ops, __niceasm_target,
                &const { $crate::x86!(@request $op [$(($($arg)+))*] $(=> $mods)?) })
        } else $b.displacement_error())
    }};
    (@request $name:ident $args:tt => $mods:expr) => { ::core::option::Option::None };
    (@request $name:ident [$(($($arg:tt)+))*]) => {
        $crate::x86!(@name $name).memory_request(&[$($crate::x86!(@shape $($arg)+)),*])
    };
    (@shape $($size:ident)? [$($addr:tt)+]) => {
        ::core::option::Option::Some($crate::x86::Operand::Memory($crate::x86::Memory::absolute(0) $(.with_size($crate::x86!(@bytes $size)))?))
    };
    (@shape $reg:ident) => { $crate::x86!(@operand target () $reg) };
    (@shape $value:literal) => { $crate::x86!(@operand target () $value) };
    (@shape $($rest:tt)*) => { ::core::option::Option::None };
    (@symbol () $($dest:tt)+) => { $crate::x86::Target::Address(0) };
    (@symbol $labels:tt $($dest:tt)+) => { $crate::__niceasm!(@target x86 $labels $($dest)+) };
    (@operand $dst:ident $labels:tt @$name:tt $($offset:tt)*) => {{
        $dst = $crate::x86::Binding::Target($crate::x86!(@symbol $labels $name $($offset)*));
        ::core::option::Option::Some($crate::x86::Operand::Branch(0))
    }};
    (@operand $dst:ident $labels:tt $($size:ident)? [$($addr:tt)+]) => {{
        match $crate::x86!(@memory $dst $labels $($addr)+) {
            ::core::option::Option::Some(__niceasm_memory) => ::core::option::Option::Some(
                $crate::x86::Binding::memory(&mut $dst, __niceasm_memory $(.with_size($crate::x86!(@bytes $size)))?)),
            ::core::option::Option::None => ::core::option::Option::None,
        }
    }};
    (@operand $dst:ident $labels:tt $reg:ident) => {
        ::core::option::Option::Some($crate::x86::Operand::Register($crate::__niceasm!(@reg x86 $reg)))
    };
    (@operand $dst:ident $labels:tt {$value:expr}) => { ::core::option::Option::Some(<$crate::x86::Operand as ::core::convert::From<_>>::from($value)) };
    (@operand $dst:ident $labels:tt $value:literal) => {
        ::core::option::Option::Some($crate::x86::Operand::Immediate($crate::__niceasm!(@integer $value)))
    };
    (@bytes byte) => { 1 };
    (@bytes word) => { 2 };
    (@bytes dword) => { 4 };
    (@bytes fword) => { 6 };
    (@bytes qword) => { 8 };
    (@bytes tbyte) => { 10 };
    (@bytes xmmword) => { 16 };
    (@bytes ymmword) => { 32 };
    (@bytes zmmword) => { 64 };
    (@memory $dst:ident $labels:tt @$name:tt $($offset:tt)*) => {{
        $dst = $crate::x86::Binding::Target($crate::x86!(@symbol $labels $name $($offset)*));
        ::core::option::Option::Some($crate::x86::Memory::absolute(0))
    }};
    (@memory $dst:ident $labels:tt $idx:tt * $scale:tt + @$name:tt $($offset:tt)*) => {{
        let __niceasm_memory = $crate::x86!(@indexed $crate::x86::Register::INVALID, $idx, $scale,);
        $dst = $crate::x86::Binding::Target($crate::x86!(@symbol $labels $name $($offset)*));
        __niceasm_memory
    }};
    (@memory $dst:ident $labels:tt $base:tt + @$name:tt $($offset:tt)*) => {{
        let __niceasm_base = $crate::__niceasm!(@reg x86 $base);
        $dst = $crate::x86::Binding::Target($crate::x86!(@symbol $labels $name $($offset)*));
        ::core::option::Option::Some($crate::x86::Memory::new(__niceasm_base, 0))
    }};
    (@memory $dst:ident $labels:tt $base:tt + $idx:tt * $scale:tt $($disp:tt)*) => {
        $crate::x86!(@indexed $crate::__niceasm!(@reg x86 $base), $idx, $scale, $($disp)*)
    };
    (@memory $dst:ident $labels:tt $idx:tt * $scale:tt $($disp:tt)*) => {
        $crate::x86!(@indexed $crate::x86::Register::INVALID, $idx, $scale, $($disp)*)
    };
    (@memory $dst:ident $labels:tt $base:tt + {$term:expr}) => {{
        let __niceasm_base = $crate::__niceasm!(@reg x86 $base);
        <$crate::x86::AddressTerm as ::core::convert::From<_>>::from($term).memory(__niceasm_base)
    }};
    (@memory $dst:ident $labels:tt $base:tt + {$idx:expr} $($disp:tt)+) => {
        $crate::x86!(@indexed $crate::__niceasm!(@reg x86 $base), {$idx}, 1, $($disp)+)
    };
    (@memory $dst:ident $labels:tt $base:tt + $idx:ident $($disp:tt)*) => {
        $crate::x86!(@indexed $crate::__niceasm!(@reg x86 $base), $idx, 1, $($disp)*)
    };
    (@memory $dst:ident $labels:tt $address:literal) => {
        ::core::option::Option::Some($crate::x86::Memory::absolute($crate::__niceasm!(@integer $address)))
    };
    (@memory $dst:ident $labels:tt {$term:expr}) => {
        <$crate::x86::AddressTerm as ::core::convert::From<_>>::from($term).memory($crate::x86::Register::INVALID)
    };
    (@memory $dst:ident $labels:tt $base:tt $($disp:tt)*) => {
        $crate::x86::Memory::address($crate::__niceasm!(@reg x86 $base), $crate::x86::Register::INVALID, 1,
            $crate::x86!(@disp $($disp)*))
    };
    (@indexed $base:expr, $idx:tt, $scale:tt, $($disp:tt)*) => {
        $crate::x86::Memory::address($base, $crate::__niceasm!(@reg x86 $idx),
            $crate::x86!(@scale $scale), $crate::x86!(@disp $($disp)*))
    };
    (@scale {$v:expr}) => {{ $v }};
    (@scale $v:literal) => { $v };
    (@disp) => { ::core::option::Option::Some(0i64) };
    (@disp + $v:literal) => { $crate::x86::Memory::offset($v) };
    (@disp - $v:literal) => { $crate::x86::Memory::offset(-$v) };
    (@disp + {$v:expr}) => { ::core::convert::TryFrom::try_from($v).ok() };
    (@disp - {$v:expr}) => {
        ::core::convert::TryFrom::try_from($v).ok()
            .and_then(::core::primitive::i128::checked_neg).and_then($crate::x86::Memory::offset)
    };
    (@parse $block:expr; $(
        $(@ $($local:ident)? $({$external:expr})? :)*
        $(
            $(.)? $op:ident
            $(
                $($name:ident)? $($value:literal)? $({$($input:tt)*})? $([$($addr:tt)*])?
                $(@$target:tt $(+ $add:literal)? $(- $sub:literal)?)?
            ),+
            $(=> $config:expr)?
        )? ;
    )*) => {
        $crate::__niceasm!(@lines x86 $block; [$($($(::core::stringify!($local),)?)*)*]
        $(
            $(@($($local)? $({$external})?))*
            $([$op
                $(( $($name)? $($value)? $({$($input)*})? $([$($addr)*])?
                    $(@$target $(+ $add)? $(- $sub)?)? ))+
                $(=> $config)?
            ])?;
        )*)
    };
    ($block:expr; $($source:tt)*) => { $crate::x86!(@parse $block; $($source)* ;) };
}
