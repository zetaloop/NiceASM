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
    (@row $b:ident $labels:tt $op:ident () $(=> $mods:expr)?) => {
        $crate::x86!(@emit $b $labels $op [] $(=> $mods)?)
    };
    (@row $b:ident $labels:tt $op:ident $(($($arg:tt)+))+ $(=> $mods:expr)?) => {
        $crate::x86!(@emit $b $labels $op [$(($($arg)+))+] $(=> $mods)?)
    };
    (@emit $b:ident $labels:tt $op:ident [$(($($arg:tt)+))*] $(=> $mods:expr)?) => {'instruction: {
        let op = const { $crate::x86::Assembly::from_name(stringify!($op))
            .expect(concat!("unknown x86 mnemonic ", stringify!($op))) };
        let mut target = $crate::x86::Binding::Operand;
        let mut operands: [$crate::x86::Operand; _] = [$(match $crate::x86!(@operand target $labels $($arg)+) {
            Some(op) => op,
            None => break 'instruction $b.displacement_error(),
        }),*];
        if op.mnemonic.takes_target() && let [arg] = &mut operands[..]
            && let $crate::x86::Operand::Immediate(address) = *arg
        {
            *arg = $crate::x86::Operand::Branch(address);
        }
        break 'instruction $b.add_assembled(op, &operands, $crate::x86!(@mods $($mods)?), target)
    }};
    (@mods) => { $crate::x86::Modifiers::default() };
    (@mods $mods:expr) => { $mods };
    (@operand $dst:ident $labels:tt @$name:tt $($offset:tt)*) => {{
        $dst = $crate::x86::Binding::Target($crate::__niceasm!(@target x86 $labels $name $($offset)*));
        Some($crate::x86::Operand::Branch(0))
    }};
    (@operand $dst:ident $labels:tt $($size:ident)? [$($addr:tt)+]) => {{
        $crate::x86!(@memory $dst $labels $($addr)+).map(|mut memory| {
            if matches!(memory.base, $crate::x86::Register::RIP | $crate::x86::Register::EIP)
                && matches!($dst, $crate::x86::Binding::Operand)
            {
                $dst = $crate::x86::Binding::Displacement(memory.displacement);
                memory.displacement = 0;
            }
            $crate::x86::Operand::Memory(memory $(.with_size($crate::x86!(@bytes $size)))?)
        })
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
    (@memory $dst:ident $labels:tt $base:tt + @$name:tt $($offset:tt)*) => {{
        let base = $crate::__niceasm!(@reg x86 $base);
        $dst = $crate::x86::Binding::Target($crate::__niceasm!(@target x86 $labels $name $($offset)*));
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
        $crate::x86!(@disp $($disp)*).map(|d| $crate::x86::Memory::new(base, d))
    }};
    (@indexed $base:expr, $idx:tt, $scale:tt, $($disp:tt)*) => {{
        let base = $base;
        let index = $crate::__niceasm!(@reg x86 $idx);
        let scale = $crate::x86!(@scale $scale);
        $crate::x86!(@disp $($disp)*).map(|d| $crate::x86::Memory::indexed(base, index, scale, d))
    }};
    (@scale {$v:expr}) => { $v };
    (@scale $v:literal) => { $v };
    (@disp) => { Some(0i64) };
    (@disp + $v:literal) => { i64::try_from({ let n: i128 = $v; n }).ok() };
    (@disp - $v:literal) => { i64::try_from({ let n: i128 = $v; -n }).ok() };
    (@disp + {$v:expr}) => { i64::try_from($v).ok() };
    (@disp - {$v:expr}) => { i128::try_from($v).ok().and_then(i128::checked_neg).and_then(|n| i64::try_from(n).ok()) };
    ($block:expr; $($source:tt)*) => { $crate::__niceasm!(x86 x86 $block; $($source)* ;) };
}
