use super::{Assembly, Condition, ItState, Memory, Mnemonic, Operand, Register};

impl Memory {
    #[doc(hidden)]
    pub const fn alignment(bits: u16) -> u8 {
        assert!(bits >= 8 && bits.is_power_of_two() && bits / 8 <= u8::MAX as u16);
        (bits / 8) as u8
    }
}

impl Operand {
    #[doc(hidden)]
    pub fn lanes(list: Option<Self>, lanes: &[Option<u8>]) -> Option<Self> {
        let Self::Vectors(v) = list? else { return None };
        let (&first, rest) = lanes.split_first()?;
        if rest.iter().any(|&lane| lane != first) {
            return None;
        }
        Some(match first {
            Some(n) => v.lane(n),
            None => v.broadcast(),
        })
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
    (@reserve $b:ident $plans:ident; $($rows:tt)*) => {};
    (@row $b:ident $labels:tt $op:ident ($arg:ident)) => {{
        let __niceasm_pair = const { $crate::aarch32::Assembly::single(::core::stringify!($op),::core::stringify!($arg))
            .expect(::core::concat!("invalid instruction or operand: ",::core::stringify!($op $arg))) };
        $b.emit(__niceasm_pair.0, &[__niceasm_pair.1])
    }};
    (@row $b:ident $labels:tt $op:ident $(.$suffix:tt)* $(($($arg:tt)*))+) => {
        $crate::aarch32!(@args [$b $labels $op $(.$suffix)*] [] $(($($arg)*))+)
    };
    (@args $ctx:tt [$($done:tt)*] ([$base:tt $(: $align:literal)?]) ({$($option:tt)*})) => {
        $crate::aarch32!(@emit $ctx [$($done)* ([$base $(: $align)?]) (braced [$($done)* ()] {$($option)*})])
    };
    (@args $ctx:tt [$($done:tt)*] ([$base:tt $(: $align:literal)?]) ($($post:tt)+)) => {
        $crate::aarch32!(@emit $ctx [$($done)* ([$base $(: $align)?], $($post)+)])
    };
    (@args $ctx:tt [$($done:tt)*] ({$($in:tt)*} $($tail:tt)*) $($rest:tt)*) => {
        $crate::aarch32!(@args $ctx [$($done)* (braced [$($done)*] {$($in)*} $($tail)*)] $($rest)*)
    };
    (@args $ctx:tt [$($done:tt)*] ($($arg:tt)*) $($rest:tt)*) => {
        $crate::aarch32!(@args $ctx [$($done)* ($($arg)*)] $($rest)*)
    };
    (@args $ctx:tt $args:tt) => {
        $crate::aarch32!(@emit $ctx $args)
    };
    (@emit [$b:ident $labels:tt $op:ident $(.$suffix:tt)*] [()]) => {
        $crate::aarch32!(@emit [$b $labels $op $(.$suffix)*] [])
    };
    (@emit [$b:ident $labels:tt $op:ident $(.$suffix:tt)*] $args:tt) => {
        $crate::aarch32!(@emit $b $labels $op const {
            $crate::aarch32::Assembly::from_name(::core::concat!(::core::stringify!($op),$(".",::core::stringify!($suffix)),*))
                .expect(::core::concat!("unknown AArch32 mnemonic ",::core::stringify!($op)))
        }, $args)
    };
    (@emit $b:ident $labels:tt $op:ident $request:expr, [$(($($arg:tt)+))*]) => {{
        let mut __niceasm_target = ::core::option::Option::<$crate::aarch32::Target>::None;
        $crate::__niceasm!(@operands [] [$(
            $crate::aarch32!(@input ($request) __niceasm_target $labels $op $($arg)+)),*] __niceasm_ops {
            $b.prepared($request, &mut __niceasm_ops, __niceasm_target)
        } else $b.operand_error())
    }};
    (@input $r:tt $dst:ident $labels:tt $op:ident @$name:tt $($offset:tt)*) => {
        match ::core::option::Option::replace(&mut $dst, $crate::__niceasm!(@target aarch32 $labels $name $($offset)*)) {
            ::core::option::Option::None => ::core::option::Option::Some($crate::aarch32::Operand::Address(0)),
            ::core::option::Option::Some(_) => ::core::option::Option::None,
        }
    };
    (@input $r:tt $dst:ident $labels:tt $op:ident braced $pos:tt $arg:tt ^) => {
        $crate::aarch32!(@list $arg).and_then(|__niceasm_list| $r.user_list(__niceasm_list))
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
        ::core::option::Option::Some($crate::aarch32::Register::writeback($v))
    };
    (@input $r:tt $dst:ident $labels:tt $op:ident [$base:tt $(:$align:literal)?] !) => {
        $crate::aarch32!(@aligned $r.writeback($crate::__niceasm!(@reg aarch32 $base)), [$($align)?])
    };
    (@input $r:tt $dst:ident $labels:tt $op:ident $($arg:tt)+) => {
        $crate::aarch32!(@operand $($arg)+)
    };
    (@value $r:expr, [$($prev:tt)*] {{$v:expr}}) => {{
        let __niceasm_value = <$crate::aarch32::Operand as ::core::convert::From<_>>::from($v);
        if const { $r.mnemonic.list_at($crate::__niceasm!(@count $($prev)*)) } {
            __niceasm_value.as_list()
        } else {
            ::core::option::Option::Some(__niceasm_value)
        }
    }};
    (@value $r:expr, [$($prev:tt)*] {$v:expr}) => {{
        const { ::core::assert!(!$r.mnemonic.list_at($crate::__niceasm!(@count $($prev)*)),
            "ambiguous register list: use a trailing comma or a lowercase mnemonic") };
        ::core::option::Option::Some(<$crate::aarch32::Operand as ::core::convert::From<_>>::from($v))
    }};
    (@list {{$expr:expr}}) => { <$crate::aarch32::Operand as ::core::convert::From<_>>::from($expr).as_list() };
    (@list {$($n:ident $(-$end:ident)?),+ $(,)?}) => {
        ::core::option::Option::Some(const { $crate::aarch32::Operand::register_list(&[$((
            $crate::aarch32::Operand::from_name(::core::stringify!($n)).expect("unknown register"),
            $crate::aarch32!(@end $($end)?)
        )),+]).expect("invalid register list") })
    };
    (@list {$($n:ident [$($i:expr)?]),+ $(,)?}) => {
        $crate::aarch32::Operand::lanes($crate::aarch32!(@list {$($n),+}), &[$($crate::aarch32!(@lane $($i)?)),+])
    };
    (@end) => {::core::option::Option::None};
    (@end $r:ident) => {::core::option::Option::Some($crate::aarch32::Operand::from_name(::core::stringify!($r)).expect("unknown register"))};
    (@lane) => { ::core::option::Option::None };
    (@lane $i:expr) => { ::core::option::Option::Some({ $i }) };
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
        let __niceasm_base = $crate::__niceasm!(@reg aarch32 $base);
        $crate::aarch32!(@offset $($offset)*).and_then(|__niceasm_offset|
            $crate::aarch32!(@aligned $crate::aarch32::Memory::$method(__niceasm_base, __niceasm_offset), $align))
    }};
    (@aligned $mem:expr, [$($align:literal)?]) => {
        ::core::option::Option::Some($crate::aarch32::Operand::Memory($crate::aarch32::Memory{
            $(alignment:const { $crate::aarch32::Memory::alignment($align) },)?
            ..$mem
        }))
    };
    (@offset) => { ::core::option::Option::Some(0i32) };
    (@offset # {$v:expr}) => { <::core::primitive::i32 as ::core::convert::TryFrom<_>>::try_from($v).ok() };
    (@offset $(#)? $v:literal) => { ::core::option::Option::Some($crate::aarch32::Offset::Immediate($v)) };
    (@offset - $reg:tt $(, $($shift:tt)+)?) => { $crate::aarch32!(@index true $reg $($($shift)+)?) };
    (@offset $reg:tt $(, $($shift:tt)+)?) => { $crate::aarch32!(@index false $reg $($($shift)+)?) };
    (@index $subtract:literal $reg:tt $($shift:tt)*) => {
        ::core::option::Option::Some($crate::aarch32::Offset::Register{index:$crate::__niceasm!(@reg aarch32 $reg),subtract:$subtract,shift:$crate::aarch32!(@shift $($shift)*)})
    };
    (@shift) => {$crate::aarch32::Shift::Immediate($crate::aarch32::ShiftKind::Lsl,0)};
    (@shift rrx) => {$crate::aarch32::Shift::Rrx};
    (@shift $kind:ident # $amount:tt) => {
        $crate::aarch32::Shift::Immediate(const {$crate::aarch32::ShiftKind::from_name(::core::stringify!($kind)).expect("unknown shift")},$amount)
    };
    (@operand $kind:ident # $amount:tt) => {::core::option::Option::Some($crate::aarch32::Operand::Shift($crate::aarch32!(@shift $kind # $amount)))};
    (@operand $kind:ident $reg:ident) => {::core::option::Option::Some($crate::aarch32::Operand::Shift($crate::aarch32::Shift::Register(
        const {$crate::aarch32::ShiftKind::from_name(::core::stringify!($kind)).expect("unknown shift")},$crate::__niceasm!(@reg aarch32 $reg))))};
    (@operand $reg:tt !) => {::core::option::Option::Some($crate::__niceasm!(@reg aarch32 $reg).writeback())};
    (@operand $n:ident [$i:expr]) => {::core::option::Option::Some(const {$crate::aarch32::VReg::from_name(::core::stringify!($n)).expect("unknown vector register")}.lane($i))};
    (@operand $n:ident) => {::core::option::Option::Some(const {$crate::aarch32::Operand::from_name(::core::stringify!($n)).expect(::core::concat!("unknown operand ",::core::stringify!($n)))})};
    (@operand # $v:block) => { $crate::__niceasm::immediate($v) };
    (@operand $(#)? $n:literal) => { ::core::option::Option::Some(<$crate::aarch32::Operand as ::core::convert::From<_>>::from($n)) };
    (@parse $block:expr; $(
        $(@ $($local:ident)? $({$external:expr})? :)*
        $(
            $(.)? $op:ident $(.$suffix:tt)*
            $(
                $(
                    $($name:ident $($shift:ident)?)?
                    $(# $explicit:tt)? $($value:literal)? $($({$($input:tt)*})?)^+ $([$($addr:tt)*])?
                    $(@$target:tt $(+ $add:literal)? $(- $sub:literal)?)?
                )!+
            ),+
        )? ;
    )*) => {
        $crate::__niceasm!(@lines aarch32 $block; [$($($(::core::stringify!($local),)?)*)*]
        $(
            $(@($($local)? $({$external})?))*
            $([$op $(.$suffix)*
                $(( $(
                    $($name $($shift)?)? $(# $explicit)? $($value)? $($({$($input)*})?)^+ $([$($addr)*])?
                    $(@$target $(+ $add)? $(- $sub)?)?
                )!+ ))+
            ])?;
        )*)
    };
    ($block:expr; $($source:tt)*) => { $crate::aarch32!(@parse $block; $($source)* ;) };
}
