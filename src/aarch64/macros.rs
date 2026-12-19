/// Appends A64 instructions to a block. `@name` refers to a local label,
/// `@{expr}` supplies a target, and `{expr}` inserts a Rust operand.
///
/// ```
/// use niceasm::aarch64::Block;
/// let mut b = Block::new();
/// let message = b.label();
/// niceasm::a64!(b;
///     adrp x0, @{message};
///     add x0, x0, :lo12:@{message};
///     ret;
///     .align 16;
///     @{message}: .byte 72, 105, 0;
/// );
/// let (bytes, layout) = b.encode(0x1ff8).unwrap();
/// assert_eq!(&bytes[layout.label_offset(message).unwrap()..], b"Hi\0");
/// ```
#[macro_export]
macro_rules! a64 {
    (@row $b:ident $labels:tt $op:ident () $(=> $cpu:expr)?) => {
        $crate::a64!(@emit $b $labels $op [] $(=> $cpu)?)
    };
    (@row $b:ident $labels:tt $op:ident $(.$cond:ident)? $(($($arg:tt)+))+ $(=> $cpu:expr)?) => {
        $crate::a64!(@args $b $labels $op [$((.$cond))?] $(($($arg)+))+ $(=> $cpu)?)
    };
    // A post-index or a shift follows its operand after a comma.
    (@args $b:ident $labels:tt $op:ident [$($done:tt)*] ([$base:tt]) ($offset:tt) $(=> $cpu:expr)?) => {
        $crate::a64!(@emit $b $labels $op [$($done)* ([$base] , $offset)] $(=> $cpu)?)
    };
    (@args $b:ident $labels:tt $op:ident [$($done:tt)*] ($source:tt) ($kind:ident $amount:tt) $(=> $cpu:expr)?) => {
        $crate::a64!(@emit $b $labels $op [$($done)* ($source , $kind $amount)] $(=> $cpu)?)
    };
    (@args $b:ident $labels:tt $op:ident [$($done:tt)*] ($($arg:tt)+) $($rest:tt)*) => {
        $crate::a64!(@args $b $labels $op [$($done)* ($($arg)+)] $($rest)*)
    };
    (@args $b:ident $labels:tt $op:ident $args:tt $(=> $cpu:expr)?) => {
        $crate::a64!(@emit $b $labels $op $args $(=> $cpu)?)
    };
    (@emit $b:ident $labels:tt $op:ident [$(($($arg:tt)+))*] $(=> $cpu:expr)?) => {{
        let op = const { $crate::aarch64::Mnemonic::from_name(stringify!($op))
            .expect(concat!("unknown A64 mnemonic ", stringify!($op))) };
        let mut target: Option<($crate::aarch64::Target, bool)> = None;
        let mut operands: [$crate::aarch64::Operand; _] =
            [$($crate::a64!(@operand target $labels $($arg)+)),*];
        if op.takes_target() && let Some(last) = operands.last_mut()
            && let $crate::aarch64::Operand::Immediate(address) = *last
        {
            *last = $crate::aarch64::Operand::Address(address);
        }
        let mnemonic = (op $(,$cpu)?);
        match target {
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
    (@operand $dst:ident $labels:tt [$base:tt, :lo12:@$name:tt $($offset:tt)*]) => {{
        let base = $crate::__niceasm!(@reg aarch64 $base);
        $dst = Some(($crate::__niceasm!(@target aarch64 $labels $name $($offset)*), true));
        $crate::aarch64::Operand::Memory($crate::aarch64::Memory::new(base, 0))
    }};
    (@operand $dst:ident $labels:tt [$base:tt, $($offset:tt)+] !) => {
        $crate::aarch64::Operand::Memory($crate::aarch64::Memory::pre(
            $crate::__niceasm!(@reg aarch64 $base), $crate::a64!(@offset $($offset)+)))
    };
    (@operand $dst:ident $labels:tt [$base:tt] , $offset:tt) => {
        $crate::aarch64::Operand::Memory($crate::aarch64::Memory::post(
            $crate::__niceasm!(@reg aarch64 $base), $crate::a64!(@offset $offset)))
    };
    (@operand $dst:ident $labels:tt [$base:tt $(, $($offset:tt)+)?]) => {
        $crate::aarch64::Operand::Memory($crate::aarch64::Memory::new(
            $crate::__niceasm!(@reg aarch64 $base), $crate::a64!(@offset $($($offset)+)?)))
    };
    (@offset) => { 0 };
    (@offset # $($v:tt)+) => { $crate::a64!(@offset $($v)+) };
    (@offset $reg:tt, $kind:ident # $n:tt) => {
        $crate::a64!(@modified $reg $kind $n)
    };
    (@offset $reg:tt, $kind:ident $($n:tt)?) => {
        $crate::a64!(@modified $reg $kind $($n)?)
    };
    (@offset $reg:ident) => { $crate::__niceasm!(@reg aarch64 $reg) };
    (@offset {$v:expr}) => { $v };
    (@offset $v:literal) => { $v };
    (@modified $reg:tt $kind:ident $($n:tt)?) => {
        $crate::aarch64::RegOperand::modified($crate::__niceasm!(@reg aarch64 $reg),
            const { $crate::aarch64::ModifierKind::from_name(stringify!($kind)).expect("unknown register modifier") },
            $crate::a64!(@amount $($n)?))
    };
    (@amount) => { 0 };
    (@amount {$v:expr}) => { $v };
    (@amount $v:literal) => { $v };
    (@operand $dst:ident $labels:tt $n:literal , $kind:ident $amount:tt) => {
        const {
            let kind = if stringify!($kind).eq_ignore_ascii_case("lsl") {
                $crate::aarch64::ImmShift::Lsl
            } else {
                assert!(stringify!($kind).eq_ignore_ascii_case("msl"));
                $crate::aarch64::ImmShift::Msl
            };
            kind
        }.operand($crate::__niceasm!(@integer $n), $crate::a64!(@amount $amount))
    };
    (@operand $dst:ident $labels:tt {$value:expr} , $kind:ident $amount:tt) => {{
        let operand = $crate::aarch64::Operand::from($value);
        match operand {
            $crate::aarch64::Operand::Immediate(value) => {
                $crate::aarch64::Operand::shifted(value, $crate::a64!(@amount $amount))
            }
            $crate::aarch64::Operand::Register(register) => {
                $crate::aarch64::Operand::Register($crate::aarch64::RegOperand::modified(
                    register.register,
                    const { $crate::aarch64::ModifierKind::from_name(stringify!($kind))
                        .expect("unknown register modifier") },
                    $crate::a64!(@amount $amount),
                ))
            }
            _ => panic!("invalid shifted operand"),
        }
    }};
    (@operand $dst:ident $labels:tt $reg:tt , $kind:ident $amount:tt) => {
        $crate::aarch64::Operand::Register($crate::a64!(@modified $reg $kind $amount))
    };
    (@operand $dst:ident $labels:tt $reg:ident . $arr:tt $([$lane:expr])?) => {
        $crate::aarch64::Operand::Register($crate::aarch64::RegOperand::vector(
            $crate::__niceasm!(@reg aarch64 $reg),
            Some(const { $crate::aarch64::Arrangement::from_name(stringify!($arr)).expect("unknown vector arrangement") }),
            $crate::a64!(@index $($lane)?)))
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
    ($block:expr; $($source:tt)*) => { $crate::__niceasm!(aarch64 a64 $block; $($source)* ;) };
}
