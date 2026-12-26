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
        let (fixups, bytes, templates) = const {
            let (fixups, bytes, templates) = &const {
                $crate::x86::Block::templates([$($($crate::x86!(@size $op $($args)*),)?)*])
            };
            (*fixups, *bytes, templates)
        };
        $b.reserve_assembly(fixups, bytes[$b.bitness() as usize]);
        let mut $plans = templates.iter();
        let _ = &mut $plans;
    };
    (@size align $($args:tt)*) => { (None, true, 0) };
    (@size balign $($args:tt)*) => { (None, true, 0) };
    (@size p2align $($args:tt)*) => { (None, true, 0) };
    (@size byte $(($v:tt))+) => { (None, false, [$(stringify!($v)),+].len()) };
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
        let (binding, data) = &const { 'plan: {
            let op = $crate::x86!(@name $op);
            let mut target = $crate::x86::Binding::Operand;
            let mut operands: [$crate::x86::Operand; _] = [$(match $crate::x86!(@operand target () $($arg)+) {
                Some(op) => op,
                None => break 'plan (target, None),
            }),*];
            op.resolve_address(&mut operands);
            (target, Some((operands, op.template(&operands))))
        }};
        (Some((binding, match data {
            Some((args, template)) => Some((args.as_slice(), template)),
            None => None,
        })), false, 0)
    }};
    (@stage ($b:ident ($names:tt $labels:ident $plans:ident) $op:ident $args:tt) [$($($dest:tt)+)?]) => {{
        let (&binding, data) = *$plans.next().unwrap();
        $(let binding = if matches!(binding, $crate::x86::Binding::Target(_)) {
            $crate::x86::Binding::Target($crate::__niceasm!(@target x86 ($names $labels) $($dest)+))
        } else { binding };)?
        match data {
            Some((args, template)) => $b.prepared(&const { $crate::x86!(@name $op) }, args, binding, template),
            None => $b.displacement_error(),
        }
    }};
    (@name $op:ident) => {
        $crate::x86::Assembly::from_name(stringify!($op))
            .expect(concat!("unknown x86 mnemonic ", stringify!($op)))
    };
    (@live [] () $op:ident [$(($($arg:tt)+))*] $(=> $mods:expr)?) => {
        (None, false $(|| $crate::x86!(@bound $($arg)*))*, 15)
    };
    (@live $b:ident $labels:tt $op:ident [$(($($arg:tt)+))*] $(=> $mods:expr)?) => {'instruction: {
        let op = const { $crate::x86!(@name $op) };
        let mut target = $crate::x86::Binding::Operand;
        let mut operands: [$crate::x86::Operand; _] = [$(match $crate::x86!(@operand target $labels $($arg)+) {
            Some(op) => op,
            None => break 'instruction $b.displacement_error(),
        }),*];
        op.resolve_address(&mut operands);
        break 'instruction $crate::x86!(@dispatch $b op operands target $op [$(($($arg)+))*] $(=> $mods)?)
    }};
    (@dispatch $b:ident $op:ident $ops:ident $target:ident $name:ident $args:tt => $mods:expr) => {
        $b.add_assembled($op.with_modifiers($mods), &$ops, $target)
    };
    (@dispatch $b:ident $op:ident $ops:ident $target:ident $name:ident [$(($($arg:tt)+))*]) => {{
        let request = &const { $crate::x86!(@name $name).memory_request(&[$($crate::x86!(@shape $($arg)+)),*]) };
        if let Some((i, plan)) = request {
            let $crate::x86::Operand::Memory(memory) = $ops[*i] else { unreachable!() };
            $b.bind_memory(plan, memory, $target)
        } else {
            $b.add_assembled($op, &$ops, $target)
        }
    }};
    (@shape $($size:ident)? [$($addr:tt)+]) => {
        Some($crate::x86::Operand::Memory($crate::x86::Memory::absolute(0) $(.with_size($crate::x86!(@bytes $size)))?))
    };
    (@shape $reg:ident) => { $crate::x86!(@operand target () $reg) };
    (@shape $value:literal) => { $crate::x86!(@operand target () $value) };
    (@shape $($rest:tt)*) => { None };
    (@symbol () $($dest:tt)+) => { $crate::x86::Target::Address(0) };
    (@symbol $labels:tt $($dest:tt)+) => { $crate::__niceasm!(@target x86 $labels $($dest)+) };
    (@operand $dst:ident $labels:tt @$name:tt $($offset:tt)*) => {{
        $dst = $crate::x86::Binding::Target($crate::x86!(@symbol $labels $name $($offset)*));
        Some($crate::x86::Operand::Branch(0))
    }};
    (@operand $dst:ident $labels:tt $($size:ident)? [$($addr:tt)+]) => {{
        match $crate::x86!(@memory $dst $labels $($addr)+) {
            Some(memory) => Some($dst.memory(memory $(.with_size($crate::x86!(@bytes $size)))?)),
            None => None,
        }
    }};
    (@operand $dst:ident $labels:tt $reg:ident) => {
        Some($crate::x86::Operand::Register($crate::__niceasm!(@reg x86 $reg)))
    };
    (@operand $dst:ident $labels:tt {$value:expr}) => { Some($crate::x86::Operand::from($value)) };
    (@operand $dst:ident $labels:tt $value:literal) => {
        Some($crate::x86::Operand::Immediate($crate::__niceasm!(@integer $value)))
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
        Some($crate::x86::Memory::absolute(0))
    }};
    (@memory $dst:ident $labels:tt $idx:tt * $scale:tt + @$name:tt $($offset:tt)*) => {{
        let memory = $crate::x86!(@indexed $crate::x86::Register::INVALID, $idx, $scale,);
        $dst = $crate::x86::Binding::Target($crate::x86!(@symbol $labels $name $($offset)*));
        memory
    }};
    (@memory $dst:ident $labels:tt $base:tt + @$name:tt $($offset:tt)*) => {{
        let base = $crate::__niceasm!(@reg x86 $base);
        $dst = $crate::x86::Binding::Target($crate::x86!(@symbol $labels $name $($offset)*));
        Some($crate::x86::Memory::new(base, 0))
    }};
    (@memory $dst:ident $labels:tt $base:tt + $idx:tt * $scale:tt $($disp:tt)*) => {
        $crate::x86!(@indexed $crate::__niceasm!(@reg x86 $base), $idx, $scale, $($disp)*)
    };
    (@memory $dst:ident $labels:tt $idx:tt * $scale:tt $($disp:tt)*) => {
        $crate::x86!(@indexed $crate::x86::Register::INVALID, $idx, $scale, $($disp)*)
    };
    (@memory $dst:ident $labels:tt $base:tt + {$term:expr}) => {{
        let base = $crate::__niceasm!(@reg x86 $base);
        $crate::x86::AddressTerm::from($term).memory(base)
    }};
    (@memory $dst:ident $labels:tt $base:tt + {$idx:expr} $($disp:tt)+) => {
        $crate::x86!(@indexed $crate::__niceasm!(@reg x86 $base), {$idx}, 1, $($disp)+)
    };
    (@memory $dst:ident $labels:tt $base:tt + $idx:ident $($disp:tt)*) => {
        $crate::x86!(@indexed $crate::__niceasm!(@reg x86 $base), $idx, 1, $($disp)*)
    };
    (@memory $dst:ident $labels:tt $address:literal) => {
        Some($crate::x86::Memory::absolute($crate::__niceasm!(@integer $address)))
    };
    (@memory $dst:ident $labels:tt {$term:expr}) => {
        $crate::x86::AddressTerm::from($term).memory($crate::x86::Register::INVALID)
    };
    (@memory $dst:ident $labels:tt $base:tt $($disp:tt)*) => {{
        let base = $crate::__niceasm!(@reg x86 $base);
        match $crate::x86!(@disp $($disp)*) {
            Some(d) => Some($crate::x86::Memory::new(base, d)),
            None => None,
        }
    }};
    (@indexed $base:expr, $idx:tt, $scale:tt, $($disp:tt)*) => {{
        let base = $base;
        let index = $crate::__niceasm!(@reg x86 $idx);
        let scale = $crate::x86!(@scale $scale);
        match $crate::x86!(@disp $($disp)*) {
            Some(d) => Some($crate::x86::Memory::indexed(base, index, scale, d)),
            None => None,
        }
    }};
    (@scale {$v:expr}) => { $v };
    (@scale $v:literal) => { $v };
    (@disp) => { Some(0i64) };
    (@disp + $v:literal) => { $crate::x86!(@offset $v) };
    (@disp - $v:literal) => { $crate::x86!(@offset -$v) };
    (@offset $v:expr) => {{
        let n: i128 = $v;
        if n as i64 as i128 == n { Some(n as i64) } else { None }
    }};
    (@disp + {$v:expr}) => { i64::try_from($v).ok() };
    (@disp - {$v:expr}) => { i128::try_from($v).ok().and_then(i128::checked_neg).and_then(|n| i64::try_from(n).ok()) };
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
        $crate::__niceasm!(@lines x86 $block; [$($($(stringify!($local),)?)*)*]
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
