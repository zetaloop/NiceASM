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
        $crate::a64!(@emit $b $labels $op [$((.$cond))? $(($($arg)+))+] $(=> $cpu)?)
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
    (@operand $dst:ident $labels:tt [$base:tt $(, $($offset:tt)+)?]) => {
        $crate::aarch64::Operand::Memory($crate::aarch64::Memory::new(
            $crate::__niceasm!(@reg aarch64 $base), $crate::a64!(@offset $($($offset)+)?)))
    };
    (@offset) => { 0 };
    (@offset # $($v:tt)+) => { $crate::a64!(@offset $($v)+) };
    (@offset $reg:ident) => { $crate::__niceasm!(@reg aarch64 $reg) };
    (@offset {$v:expr}) => { $v };
    (@offset $v:literal) => { $v };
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
