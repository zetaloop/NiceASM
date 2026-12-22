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
    (@reserve $b:ident; $($(@ $label:tt)* $($op:ident)?;)*) => {{
        // Consecutive position-independent words share one layout node.
        let (nodes, words) = const {
            let mut rows: &[bool] = &[$(
                $({ let _ = stringify!($label); false },)*
                $(matches!($crate::aarch64::Mnemonic::from_name(stringify!($op)),
                    Some(op) if !op.takes_target()),)?
            )*];
            let (mut nodes, mut words, mut fixed) = (0, 0, false);
            while let Some((&word, rest)) = rows.split_first() {
                nodes += (!word || !fixed) as usize;
                words += word as usize;
                fixed = word;
                rows = rest;
            }
            (nodes, words)
        };
        $b.reserve_assembly(nodes, words);
    }};
    (@row $b:ident $labels:tt $op:ident () $(=> $cpu:expr)?) => {
        $crate::aarch64!(@emit $b $labels $op [] $(=> $cpu)?)
    };
    (@row $b:ident $labels:tt $op:ident $(.$cond:ident)? $(($($arg:tt)+))+ $(=> $cpu:expr)?) => {
        $crate::aarch64!(@args $b $labels $op [$((.$cond))?] $(($($arg)+))+ $(=> $cpu)?)
    };
    // A post-index or a shift follows its operand after a comma.
    (@args $b:ident $labels:tt $op:ident [$($done:tt)*] ([$base:tt]) ($($offset:tt)+) $(=> $cpu:expr)?) => {
        $crate::aarch64!(@emit $b $labels $op [$($done)* ([$base] , $($offset)+)] $(=> $cpu)?)
    };
    (@args $b:ident $labels:tt $op:ident [$($done:tt)*] ($($source:tt)+) ($kind:ident $(#)? $amount:literal) $(=> $cpu:expr)?) => {
        $crate::aarch64!(@emit $b $labels $op [$($done)* (shift ($($source)+) $kind $amount)] $(=> $cpu)?)
    };
    (@args $b:ident $labels:tt $op:ident [$($done:tt)*] ($($source:tt)+) ($kind:ident $(#)? {$amount:expr}) $(=> $cpu:expr)?) => {
        $crate::aarch64!(@emit $b $labels $op [$($done)* (shift ($($source)+) $kind {$amount})] $(=> $cpu)?)
    };
    (@args $b:ident $labels:tt $op:ident [$($done:tt)*] ($($arg:tt)+) $($rest:tt)*) => {
        $crate::aarch64!(@args $b $labels $op [$($done)* ($($arg)+)] $($rest)*)
    };
    (@args $b:ident $labels:tt $op:ident $args:tt $(=> $cpu:expr)?) => {
        $crate::aarch64!(@emit $b $labels $op $args $(=> $cpu)?)
    };
    (@emit $b:ident $labels:tt $op:ident [$(($($arg:tt)+))*] $(=> $cpu:expr)?) => {'instruction: {
        let op = const { $crate::aarch64::Mnemonic::from_name(stringify!($op))
            .expect(concat!("unknown A64 mnemonic ", stringify!($op))) };
        let mut target: Option<($crate::aarch64::Target, bool)> = None;
        let mut operands: [$crate::aarch64::Operand; _] =
            [$(match $crate::aarch64!(@input target $labels $($arg)+) {
                Some(op) => op,
                None => break 'instruction $b.operand_error(),
            }),*];
        op.resolve_address(&mut operands);
        let mnemonic = (op $(,$cpu)?);
        break 'instruction match target {
            Some((dest, true)) => $b.emit_lo12(mnemonic, &operands, dest),
            Some((dest, false)) => $b.emit_target(mnemonic, &operands, dest),
            None => $b.emit(mnemonic, &operands),
        }
    }};
    (@operand $dst:ident $labels:tt .$cond:ident) => {
        $crate::aarch64::Operand::Condition(const {
            $crate::aarch64::Condition::from_name(stringify!($cond))
                .expect(concat!("unknown condition ", stringify!($cond)))
        })
    };
    (@operand $dst:ident $labels:tt @$name:tt $($offset:tt)*) => {{
        $dst = Some(($crate::__niceasm!(@target aarch64 $labels $name $($offset)*), false));
        $crate::aarch64::Operand::Address(0)
    }};
    (@operand $dst:ident $labels:tt :lo12:@$name:tt $($offset:tt)*) => {{
        $dst = Some(($crate::__niceasm!(@target aarch64 $labels $name $($offset)*), true));
        $crate::aarch64::Operand::Immediate(0)
    }};
    (@input $dst:ident $labels:tt [$base:tt, :lo12:@$name:tt $($offset:tt)*]) => {{
        let base = $crate::__niceasm!(@reg aarch64 $base);
        $dst = Some(($crate::__niceasm!(@target aarch64 $labels $name $($offset)*), true));
        Some($crate::aarch64::Operand::Memory($crate::aarch64::Memory::new(base, 0)))
    }};
    (@input $dst:ident $labels:tt [$base:tt, $($offset:tt)+] !) => {
        $crate::aarch64!(@memory pre $base $($offset)+)
    };
    (@input $dst:ident $labels:tt [$base:tt] , $($offset:tt)+) => {
        $crate::aarch64!(@memory post $base $($offset)+)
    };
    (@input $dst:ident $labels:tt [$base:tt $(, $($offset:tt)+)?]) => {
        $crate::aarch64!(@memory new $base $($($offset)+)?)
    };
    (@memory $method:ident $base:tt $($offset:tt)*) => {{
        let base = $crate::__niceasm!(@reg aarch64 $base);
        $crate::aarch64!(@offset $($offset)*).map(|offset|
            $crate::aarch64::Operand::Memory($crate::aarch64::Memory::$method(base, offset)))
    }};
    (@offset) => { Some(0i64) };
    (@offset # {$v:expr}) => { i64::try_from($v).ok() };
    (@offset $(#)? $v:literal) => { Some({let n: i64 = $v; n}) };
    (@offset $reg:tt, $kind:ident # $n:tt) => {
        Some($crate::aarch64!(@modified $reg $kind $n))
    };
    (@offset $reg:tt, $kind:ident $($n:tt)?) => {
        Some($crate::aarch64!(@modified $reg $kind $($n)?))
    };
    (@offset $reg:ident) => { Some($crate::__niceasm!(@reg aarch64 $reg)) };
    (@offset {$v:expr}) => { $crate::aarch64::Offset::try_from($v).ok() };
    (@modified $reg:tt $kind:ident $($n:tt)?) => {
        $crate::aarch64::RegOperand::modified($crate::__niceasm!(@reg aarch64 $reg),
            const { $crate::aarch64::ModifierKind::from_name(stringify!($kind)).expect("unknown register modifier") },
            $crate::aarch64!(@amount $($n)?))
    };
    (@amount) => { 0 };
    (@amount {$v:expr}) => { $v };
    (@amount $v:literal) => { $v };
    (@input $dst:ident $labels:tt # {$value:expr}) => {
        i128::try_from($value).ok()
            .filter(|&n| (i64::MIN as i128..=u64::MAX as i128).contains(&n))
            .map(|n| $crate::aarch64::Operand::Immediate(n as u64))
    };
    (@input $dst:ident $labels:tt # $v:literal) => {
        Some($crate::aarch64::Operand::Immediate($crate::__niceasm!(@integer $v)))
    };
    (@input $dst:ident $labels:tt shift ($($source:tt)+) $kind:ident $amount:tt) => {{
        let source = $crate::aarch64!(@input $dst $labels $($source)+);
        let amount = $crate::aarch64!(@amount $amount);
        let name = const {
            let name = stringify!($kind);
            assert!($crate::aarch64::ModifierKind::from_name(name).is_some()
                || name.eq_ignore_ascii_case("msl"), "unknown modifier");
            name
        };
        source.and_then(|op| op.modified(name, amount))
    }};
    (@input $dst:ident $labels:tt $($value:tt)+) => {
        Some($crate::aarch64!(@operand $dst $labels $($value)+))
    };
    (@operand $dst:ident $labels:tt $reg:ident . $arr:tt $([$lane:expr])?) => {
        $crate::aarch64::Operand::Register($crate::aarch64::RegOperand::vector(
            $crate::__niceasm!(@reg aarch64 $reg),
            Some(const { $crate::aarch64::Arrangement::from_name(stringify!($arr)).expect("unknown vector arrangement") }),
            $crate::aarch64!(@index $($lane)?)))
    };
    (@index) => { None };
    (@index $lane:expr) => { Some($lane) };
    (@operand $dst:ident $labels:tt $reg:ident / $pred:ident) => {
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
    (@operand $dst:ident $labels:tt $name:ident) => {
        const {
            if let Some(r) = $crate::aarch64::Register::from_name(stringify!($name)) {
                $crate::aarch64::Operand::Register($crate::aarch64::RegOperand::vector(r, None, None))
            } else {
                $crate::aarch64::Operand::Condition($crate::aarch64::Condition::from_name(stringify!($name))
                    .expect(concat!("unknown register or condition ", stringify!($name))))
            }
        }
    };
    (@operand $dst:ident $labels:tt {$value:expr}) => { $crate::aarch64::Operand::from($value) };
    (@operand $dst:ident $labels:tt $value:literal) => {
        $crate::aarch64::Operand::Immediate($crate::__niceasm!(@integer $value))
    };
    ($block:expr; $($source:tt)*) => { $crate::__niceasm!(aarch64 $block; $($source)* ;) };
}
