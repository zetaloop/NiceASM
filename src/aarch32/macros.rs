use super::{Assembly, Condition, ItState, Mnemonic, Operand, RegList, Register};

impl Operand {
    /// Combines register ranges and individual members into one assembly list.
    pub const fn register_list(parts: &[(Self, Option<Self>)]) -> Option<Self> {
        let mut mask = 0u16;
        let mut vectors = None::<RegList>;
        let mut i = 0;
        while i < parts.len() {
            let (start, end) = parts[i];
            let end = match end {
                Some(r) => r,
                None => start,
            };
            match (start, end) {
                (Self::Register(a), Self::Register(b)) if vectors.is_none() => {
                    if a as u8 > b as u8 {
                        return None;
                    }
                    let bits = (u16::MAX << a as u8) & (u16::MAX >> (15 - b as u8));
                    if mask & bits != 0 {
                        return None;
                    }
                    mask |= bits;
                }
                (Self::Vector(a), Self::Vector(b)) if mask == 0 && a.bits() == b.bits() => {
                    if a.number() > b.number() {
                        return None;
                    }
                    let length = b.number() - a.number() + 1;
                    let mut list = match vectors {
                        Some(list) => list,
                        None => RegList::new(a, 0),
                    };
                    if list.first.bits() != a.bits() || a.number() < list.first.number() {
                        return None;
                    }
                    let delta = a.number() - list.first.number();
                    if list.count == 1 {
                        list.stride = delta;
                    }
                    if list.stride == 0
                        || delta != list.count * list.stride
                        || length > 1 && list.stride != 1
                    {
                        return None;
                    }
                    list.count += length;
                    vectors = Some(list);
                }
                _ => return None,
            }
            i += 1;
        }
        match vectors {
            Some(list) => Some(Self::Vectors(list)),
            None if mask != 0 => Some(Self::List(mask)),
            None => None,
        }
    }

    #[doc(hidden)]
    pub fn as_list(self) -> Option<Self> {
        match self {
            Self::Immediate(n) => u16::try_from(n.value()).ok().map(Self::List),
            Self::List(_)
            | Self::UserList(_)
            | Self::ExceptionReturn(_)
            | Self::Vectors(_)
            | Self::Lanes(..)
            | Self::Broadcast(_) => Some(self),
            _ => None,
        }
    }
}

impl Assembly {
    #[doc(hidden)]
    pub fn writeback(self, base: Register) -> super::Memory {
        if self.mnemonic.structure() {
            super::Memory::post(base, super::Offset::Transfer)
        } else {
            super::Memory::pre(base, 0)
        }
    }

    #[doc(hidden)]
    pub fn user_list(self, list: Operand) -> Option<Operand> {
        let Operand::List(mask) = list else {
            return None;
        };
        Some(
            if matches!(
                self.mnemonic,
                Mnemonic::LDM | Mnemonic::LDMDB | Mnemonic::LDMIB | Mnemonic::LDMDA
            ) && mask & (1 << Register::PC as u8) != 0
            {
                Operand::ExceptionReturn(mask)
            } else {
                Operand::UserList(mask)
            },
        )
    }

    #[doc(hidden)]
    pub fn resolve_address(self, operands: &mut [Operand]) -> Option<()> {
        if let Some((op, prefix)) = operands.split_last_mut()
            && let Operand::Immediate(n) = *op
            && self.mnemonic.takes_target()
            && !matches!(
                prefix.last(),
                Some(Operand::Memory(_) | Operand::Address(_))
            )
        {
            *op = Operand::Address(u32::try_from(n.value()).ok()?);
        }
        Some(())
    }

    #[doc(hidden)]
    pub const fn single(name: &str, arg: &str) -> Option<(Self, Operand)> {
        if let Some(c) = Condition::from_name(arg)
            && let Some(state) = ItState::from_name(name, c)
        {
            return Some((
                Self {
                    mnemonic: Mnemonic::IT,
                    condition: None,
                    width: None,
                },
                Operand::It(state),
            ));
        }
        match (Self::from_name(name), Operand::from_name(arg)) {
            (Some(op), Some(value)) => Some((op, value)),
            _ => None,
        }
    }
}

/// Appends A32 or Thumb instructions using the block's ISA and IT state.
/// Use `{expr}` for Rust values, `{{expr}}` for a complete register list,
/// `@name` for a local label and `@{expr}` for an external target.
/// A trailing comma makes a single-member list explicit, as in `Push {r4,}`.
///
/// ```
/// use niceasm::aarch32;
/// let mut b = aarch32::Block::new(aarch32::Isa::T32);
/// let saved = 0x4010u16;
/// aarch32!(b;
///     push {{saved}};
///     cbz r0, @done;
///     mov r4, r0;
///     @done: pop {r4, pc};
/// );
/// assert_eq!(b.encode(0x1000).unwrap().0, [0x10, 0xb5, 0, 0xb1, 4, 0x46, 0x10, 0xbd]);
/// ```
#[macro_export]
macro_rules! aarch32 {
    (@row $b:ident $labels:tt $op:ident ($arg:ident) $(=> $cpu:expr)?) => {{
        let (op, arg) = const { $crate::aarch32::Assembly::single(stringify!($op),stringify!($arg))
            .expect(concat!("invalid instruction or operand: ",stringify!($op $arg))) };
        $b.emit((op $(,$cpu)?), &[arg])
    }};
    (@row $b:ident $labels:tt $op:ident $(.$suffix:tt)* $(($($arg:tt)*))+ $(=> $cpu:expr)?) => {
        $crate::aarch32!(@args [$b $labels $op $(.$suffix)*] [] $(($($arg)*))+ $(=> $cpu)?)
    };
    (@args $ctx:tt [$($done:tt)*] ([$base:tt $(: $align:literal)?]) ({$($option:tt)*}) $(=> $cpu:expr)?) => {
        $crate::aarch32!(@emit $ctx [$($done)* ([$base $(: $align)?]) (braced [$($done)* ()] {$($option)*})] $(=> $cpu)?)
    };
    (@args $ctx:tt [$($done:tt)*] ([$base:tt $(: $align:literal)?]) ($($post:tt)+) $(=> $cpu:expr)?) => {
        $crate::aarch32!(@emit $ctx [$($done)* ([$base $(: $align)?], $($post)+)] $(=> $cpu)?)
    };
    (@args $ctx:tt [$($done:tt)*] ({$($in:tt)*} $($tail:tt)*) $($rest:tt)*) => {
        $crate::aarch32!(@args $ctx [$($done)* (braced [$($done)*] {$($in)*} $($tail)*)] $($rest)*)
    };
    (@args $ctx:tt [$($done:tt)*] ($($arg:tt)*) $($rest:tt)*) => {
        $crate::aarch32!(@args $ctx [$($done)* ($($arg)*)] $($rest)*)
    };
    (@args $ctx:tt $args:tt $(=> $cpu:expr)?) => {
        $crate::aarch32!(@emit $ctx $args $(=> $cpu)?)
    };
    (@emit [$b:ident $labels:tt $op:ident $(.$suffix:tt)*] [()] $(=> $cpu:expr)?) => {
        $crate::aarch32!(@emit [$b $labels $op $(.$suffix)*] [] $(=> $cpu)?)
    };
    (@emit [$b:ident $labels:tt $op:ident $(.$suffix:tt)*] $args:tt $(=> $cpu:expr)?) => {
        $crate::aarch32!(@emit $b $labels $op const {
            $crate::aarch32::Assembly::from_name(concat!(stringify!($op),$(".",stringify!($suffix)),*))
                .expect(concat!("unknown AArch32 mnemonic ",stringify!($op)))
        }, $args $(=> $cpu)?)
    };
    (@emit $b:ident $labels:tt $op:ident $request:expr, [$(($($arg:tt)+))*] $(=> $cpu:expr)?) => {'instruction: {
        let request = $request;
        let mut target: Option<$crate::aarch32::Target> = None;
        let mut operands: [$crate::aarch32::Operand; _] =
            [$(match $crate::aarch32!(@input ($request) target $labels $op $($arg)+) {
                Some(op) => op,
                None => break 'instruction $b.operand_error(),
            }),*];
        if request.resolve_address(&mut operands).is_none(){break 'instruction $b.operand_error()}
        let op = (request $(,$cpu)?);
        break 'instruction match target {
            Some(t) => $b.emit_target(op, &operands, t),
            None => $b.emit(op, &operands),
        }
    }};
    (@input $r:tt $dst:ident $labels:tt $op:ident @$name:tt $($offset:tt)*) => {{
        let dest = $crate::__niceasm!(@target aarch32 $labels $name $($offset)*);
        $dst.replace(dest).is_none().then_some($crate::aarch32::Operand::Address(0))
    }};
    (@input $r:tt $dst:ident $labels:tt $op:ident braced $pos:tt $arg:tt ^) => {
        $crate::aarch32!(@list $arg).and_then(|value|$r.user_list(value))
    };
    (@input $r:tt $dst:ident $labels:tt $op:ident braced $pos:tt {{$v:expr}}) => {
        $crate::aarch32!(@value $r, $pos {{$v}})
    };
    (@input $r:tt $dst:ident $labels:tt $op:ident braced $pos:tt {$reg:ident $(-$end:ident)? $([$($lane:tt)*])? , $($rest:tt)*}) => {
        $crate::aarch32!(@list {$reg $(-$end)? $([$($lane)*])?, $($rest)*})
    };
    (@input $r:tt $dst:ident $labels:tt $op:ident braced $pos:tt {$reg:ident []}) => {
        $crate::aarch32!(@list {$reg []})
    };
    (@input $r:tt $dst:ident $labels:tt $op:ident braced $pos:tt $arg:tt) => {
        $crate::__aarch32_braces!($pos ($op) $r, $arg)
    };
    (@input $r:tt $dst:ident $labels:tt $op:ident braced $pos:tt {$v:expr} !) => {
        Some($crate::aarch32::Register::writeback($v))
    };
    (@input $r:tt $dst:ident $labels:tt $op:ident [$base:tt $(:$align:literal)?] !) => {
        $crate::aarch32!(@aligned $r.writeback($crate::__niceasm!(@reg aarch32 $base)), [$($align)?])
    };
    (@input $r:tt $dst:ident $labels:tt $op:ident $($arg:tt)+) => {
        $crate::aarch32!(@operand $($arg)+)
    };
    (@value $r:expr, [$($prev:tt)*] {{$v:expr}}) => {{
        let value = $crate::aarch32::Operand::from($v);
        if const { $r.mnemonic.list_at(<[&str]>::len(&[$(stringify!($prev)),*])) } {
            value.as_list()
        } else {
            Some(value)
        }
    }};
    (@value $r:expr, [$($prev:tt)*] {$v:expr}) => {{
        const { assert!(!$r.mnemonic.list_at(<[&str]>::len(&[$(stringify!($prev)),*])),
            "ambiguous register list: use a trailing comma or a lowercase mnemonic") };
        Some($crate::aarch32::Operand::from($v))
    }};
    (@list {{$expr:expr}}) => { $crate::aarch32::Operand::from($expr).as_list() };
    (@list {$($n:ident $(-$end:ident)?),+ $(,)?}) => {
        Some(const { $crate::aarch32::Operand::register_list(&[$((
            $crate::aarch32::Operand::from_name(stringify!($n)).expect("unknown register"),
            $crate::aarch32!(@end $($end)?)
        )),+]).expect("invalid register list") })
    };
    (@list {$($n:ident [$($i:expr)?]),+ $(,)?}) => {{
        let list = $crate::aarch32!(@list {$($n),+});
        let lanes: &[Option<u8>] = &[$($crate::aarch32!(@lane $($i)?)),+];
        match list {
            Some($crate::aarch32::Operand::Vectors(v)) if lanes.iter().all(|x|*x==lanes[0]) =>
                Some(match lanes[0]{Some(n)=>v.lane(n),None=>v.broadcast()}),
            _=>None,
        }
    }};
    (@end) => {None};
    (@end $r:ident) => {Some($crate::aarch32::Operand::from_name(stringify!($r)).expect("unknown register"))};
    (@lane) => { None };
    (@lane $i:expr) => { Some($i) };
    (@operand [$base:tt $(:$align:literal)?], $($offset:tt)+) => {
        $crate::aarch32!(@address post $base [$($align)?] $($offset)+)
    };
    (@operand [$base:tt, $($offset:tt)+] !) => {
        $crate::aarch32!(@address pre $base [] $($offset)+)
    };
    (@operand [$base:tt $(:$align:literal)? $(, $($offset:tt)+)?]) => {
        $crate::aarch32!(@address new $base [$($align)?] $($($offset)+)?)
    };
    (@address $method:ident $base:tt $align:tt $($offset:tt)*) => {{
        let base = $crate::__niceasm!(@reg aarch32 $base);
        $crate::aarch32!(@offset $($offset)*).and_then(|offset|$crate::aarch32!(@aligned $crate::aarch32::Memory::$method(base,offset), $align))
    }};
    (@aligned $mem:expr, [$($align:literal)?]) => {
        Some($crate::aarch32::Operand::Memory($crate::aarch32::Memory{
            $(alignment:const {let n:u16=$align;assert!(n>=8 && n.is_power_of_two() && n/8<=u8::MAX as u16);(n/8) as u8},)?
            ..$mem
        }))
    };
    (@offset) => { Some(0i32) };
    (@offset # {$v:expr}) => { i32::try_from($v).ok() };
    (@offset $(#)? $v:literal) => { Some({let n:i32=$v;n}) };
    (@offset - $reg:tt $(, $($shift:tt)+)?) => { $crate::aarch32!(@index true $reg $($($shift)+)?) };
    (@offset $reg:tt $(, $($shift:tt)+)?) => { $crate::aarch32!(@index false $reg $($($shift)+)?) };
    (@index $subtract:literal $reg:tt $($shift:tt)*) => {
        Some($crate::aarch32::Offset::Register{index:$crate::__niceasm!(@reg aarch32 $reg),subtract:$subtract,shift:$crate::aarch32!(@shift $($shift)*)})
    };
    (@shift) => {$crate::aarch32::Shift::Immediate($crate::aarch32::ShiftKind::Lsl,0)};
    (@shift rrx) => {$crate::aarch32::Shift::Rrx};
    (@shift $kind:ident # $amount:tt) => {
        $crate::aarch32::Shift::Immediate(const {$crate::aarch32::ShiftKind::from_name(stringify!($kind)).expect("unknown shift")},$amount)
    };
    (@operand $kind:ident # $amount:tt) => {Some($crate::aarch32::Operand::Shift($crate::aarch32!(@shift $kind # $amount)))};
    (@operand $kind:ident $reg:ident) => {Some($crate::aarch32::Operand::Shift($crate::aarch32::Shift::Register(
        const {$crate::aarch32::ShiftKind::from_name(stringify!($kind)).expect("unknown shift")},$crate::__niceasm!(@reg aarch32 $reg))))};
    (@operand $reg:tt !) => {Some($crate::__niceasm!(@reg aarch32 $reg).writeback())};
    (@operand $n:ident [$i:expr]) => {Some(const {$crate::aarch32::VReg::from_name(stringify!($n)).expect("unknown vector register")}.lane($i))};
    (@operand $n:ident) => {Some(const {$crate::aarch32::Operand::from_name(stringify!($n)).expect(concat!("unknown operand ",stringify!($n)))})};
    (@operand # $v:block) => {i128::try_from($v).ok().filter(|n| (i64::MIN as i128..=u64::MAX as i128).contains(n)).map(|n| $crate::aarch32::Operand::from(n as u64))};
    (@operand $(#)? $n:literal) => { Some($crate::aarch32::Operand::from($n)) };
    ($block:expr; $($source:tt)*) => { $crate::__niceasm!(aarch32 aarch32 $block; $($source)* ;) };
}
