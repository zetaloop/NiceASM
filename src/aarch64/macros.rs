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
        let (fixups, bytes) = const {
            let mut rows: &[(bool, usize)] = &[$(
                $({ let _ = stringify!($label); (true, 0) },)*
                $($crate::aarch64!(@row [] () $op $($args)*),)?
            )*];
            let (mut fixups, mut bytes) = (0, 0);
            while let Some((&(patch, len), rest)) = rows.split_first() {
                fixups += patch as usize;
                bytes += len;
                rows = rest;
            }
            (fixups, bytes)
        };
        $b.reserve_assembly(fixups, bytes);
    };
    (@row [] () byte $(($v:tt))+) => { (false, [$(stringify!($v)),+].len()) };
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
        $crate::aarch64!(@emit $ctx [$($done)* ([] Some($crate::aarch64::Operand::Address(0)))] [false $($target)+])
    };
    (@args $ctx:tt [$($done:tt)*] (:lo12:@ $($target:tt)+)) => {
        $crate::aarch64!(@emit $ctx [$($done)* ([] Some($crate::aarch64::Operand::Immediate(0)))] [true $($target)+])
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
        $crate::aarch64!(@take $next [@] i128::try_from($value).ok()
            .filter(|&n| (i64::MIN as i128..=u64::MAX as i128).contains(&n))
            .map(|n| $crate::aarch64::Operand::Immediate(n as u64)))
    };
    (@input $next:tt {$value:expr}) => {
        $crate::aarch64!(@take $next [@] Some($crate::aarch64::Operand::from($value)))
    };
    (@input $next:tt $reg:ident . $arr:tt [$lane:literal]) => {
        $crate::aarch64!(@take $next [] Some($crate::aarch64!(@operand $reg.$arr[$lane])))
    };
    (@input $next:tt $reg:ident . $arr:tt [$lane:expr]) => {
        $crate::aarch64!(@take $next [@] Some($crate::aarch64!(@operand $reg.$arr[$lane])))
    };
    (@input $next:tt $(#)? $value:literal) => {
        $crate::aarch64!(@take $next [] Some($crate::aarch64::Operand::Immediate($crate::__niceasm!(@integer $value))))
    };
    (@input $next:tt $($value:tt)+) => {
        $crate::aarch64!(@take $next [] Some($crate::aarch64!(@operand $($value)+)))
    };
    (@take ($ctx:tt [$($done:tt)*] [$($tail:tt)*]) $deps:tt $v:expr) => {
        $crate::aarch64!(@args $ctx [$($done)* ($deps $v)] $($tail)*)
    };
    (@take ($ctx:tt $done:tt [] ($kind:ident $amount:expr $(, $live:tt)?)) [$($deps:tt)*] $v:expr) => {
        $crate::aarch64!(@take ($ctx $done []) [$($deps)* $($live)?] {
            let source = $v;
            let amount = $amount;
            let name = const {
                let name = stringify!($kind);
                assert!($crate::aarch64::ModifierKind::from_name(name).is_some()
                    || name.eq_ignore_ascii_case("msl"), "unknown modifier");
                name
            };
            match source { Some(op) => op.modified(name, amount), None => None }
        })
    };
    (@memory (([] () $($op:tt)*) $done:tt [] $wb:ident $base:tt) $($offset:tt)*) => { (false, 4) };
    (@memory $next:tt) => { $crate::aarch64!(@memory $next 0) };
    (@memory $next:tt # {$v:expr}) => {
        $crate::aarch64!(@address $next [@] i64::try_from($v).ok().map($crate::aarch64::Offset::from))
    };
    (@memory $next:tt $(#)? $v:literal) => {
        $crate::aarch64!(@address $next [] Some({
            let n: i64 = $v;
            $crate::aarch64::Offset::Immediate($crate::aarch64::Imm::new(n as u64))
        }))
    };
    (@memory $next:tt {$v:expr}) => {
        $crate::aarch64!(@address $next [@] $crate::aarch64::Offset::try_from($v).ok())
    };
    (@memory $next:tt $r:ident) => {
        $crate::aarch64!(@address $next [] Some($crate::aarch64::Offset::Register($crate::aarch64!(@base $r))))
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
        $crate::aarch64!(@address $next $deps Some($crate::aarch64::Offset::Register(
            $crate::aarch64::RegOperand::modified($crate::__niceasm!(@reg aarch64 $reg),
                const { $crate::aarch64::ModifierKind::from_name(stringify!($kind)).expect("unknown register modifier") }, $n))))
    };
    (@base $r:ident) => { $crate::aarch64::RegOperand::vector($crate::__niceasm!(@reg aarch64 $r), None, None) };
    (@base {$r:expr}) => { $crate::aarch64::RegOperand::from($r) };
    (@address ($ctx:tt $done:tt $tail:tt $wb:ident $base:tt) [$($deps:tt)*] $offset:expr) => {
        $crate::aarch64!(@take ($ctx $done $tail) [$base $($deps)*] {
            let base = $crate::aarch64!(@base $base);
            match $offset {
                Some(offset) => Some($crate::aarch64::Operand::Memory($crate::aarch64::Memory {
                    base, offset, writeback: $crate::aarch64::Writeback::$wb,
                })),
                None => None,
            }
        })
    };
    (@emit ([] () $op:ident) $ops:tt [$low:tt $($target:tt)+]) => { (true, 0) };
    (@emit ([] () $op:ident) $ops:tt []) => {
        if $crate::aarch64!(@name $op).takes_target() { (true, 0) } else { (false, 4) }
    };
    (@emit ($b:ident $labels:tt $op:ident) [$( ([$($id:ident)*] $arg:expr) )*] $binding:tt) => {{
        let name = $crate::aarch64!(@name $op);
        let input = &const { 'request: {
            let name = $crate::aarch64!(@name $op);
            let mut operands = [$(match $arg {
                Some(op) => op,
                None => break 'request None,
            }),*];
            let inst = $crate::aarch64::Instruction::template(name, &mut operands);
            Some((operands, $crate::aarch64::Block::template(inst, $crate::aarch64!(@binding $binding))))
        }};
        let inst = match input {
            Some((ops, word)) => $b.select(name, ops, $crate::aarch64!(@binding $binding), *word),
            None => Err($crate::aarch64::Error::Operand),
        };
        let target: Option<($crate::aarch64::Target, bool)> = $crate::aarch64!(@target $labels $binding);
        $b.append_word(inst, target.map(|(t, _)| t))
    }};
    (@emit ($b:ident $labels:tt $op:ident) [$( ($deps:tt $arg:expr) )*] $binding:tt) => {'instruction: {
        let mut operands: [$crate::aarch64::Operand; _] = [$(match $arg {
            Some(op) => op,
            None => break 'instruction $b.prepared(Err($crate::aarch64::Error::Operand), None),
        }),*];
        let target = $crate::aarch64!(@target $labels $binding);
        let name = $crate::aarch64!(@name $op);
        name.resolve_address(&mut operands);
        $b.prepared($b.assemble(name, &operands), target)
    }};
    (@name $op:ident) => {
        const { $crate::aarch64::Mnemonic::from_name(stringify!($op))
            .expect(concat!("unknown A64 mnemonic ", stringify!($op))) }
    };
    (@binding []) => { None };
    (@binding [$low:tt $($dest:tt)+]) => { Some($low) };
    (@target $labels:tt []) => { None };
    (@target $labels:tt [$low:tt $($dest:tt)+]) => {
        Some(($crate::__niceasm!(@target aarch64 $labels $($dest)+), $low))
    };
    (@operand .$cond:ident) => {
        $crate::aarch64::Operand::Condition(const {
            $crate::aarch64::Condition::from_name(stringify!($cond))
                .expect(concat!("unknown condition ", stringify!($cond)))
        })
    };
    (@operand $reg:ident . $arr:tt $([$lane:expr])?) => {
        $crate::aarch64::Operand::Register($crate::aarch64::RegOperand::vector(
            $crate::__niceasm!(@reg aarch64 $reg),
            Some(const { $crate::aarch64::Arrangement::from_name(stringify!($arr)).expect("unknown vector arrangement") }),
            $crate::aarch64!(@lane $($lane)?)))
    };
    (@lane) => { None };
    (@lane $lane:expr) => { Some($lane) };
    (@operand $reg:ident / $pred:ident) => {
        $crate::aarch64::Operand::Register($crate::aarch64::RegOperand::predicate(
            $crate::__niceasm!(@reg aarch64 $reg), const {
                if stringify!($pred).eq_ignore_ascii_case("m") {
                    $crate::aarch64::Predication::Merge
                } else {
                    assert!(stringify!($pred).eq_ignore_ascii_case("z"));
                    $crate::aarch64::Predication::Zero
                }
            }))
    };
    (@operand $name:ident) => {
        const {
            if let Some(r) = $crate::aarch64::Register::from_name(stringify!($name)) {
                $crate::aarch64::Operand::Register($crate::aarch64::RegOperand::vector(r, None, None))
            } else {
                $crate::aarch64::Operand::Condition($crate::aarch64::Condition::from_name(stringify!($name))
                    .expect(concat!("unknown register or condition ", stringify!($name))))
            }
        }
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
        $crate::__niceasm!(@lines aarch64 $block; [$($($(stringify!($local),)?)*)*]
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
