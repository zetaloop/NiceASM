use crate::{
    a64::Code,
    a64_slots::{Class, Fixed, Slot, width},
    address::{Address, Base, Offset},
    matrix::{Index, Matrix},
    model::Span,
    output::intern,
    shapes::Arrangement,
    vectors::{Element, Lane, Vector},
};
use std::fmt::Write;
fn arrangement(a: Arrangement) -> String {
    let mut name = format!("super::Arrangement::{:?}", Class::element(a.bytes));
    if a.count > 0 {
        write!(name, "{}", a.count).unwrap()
    }
    name
}
fn option(a: Option<Arrangement>) -> String {
    a.map_or_else(|| "None".into(), |a| format!("Some({})", arrangement(a)))
}
fn index(i: &Index) -> String {
    let (p, m) = i.field;
    format!(
        "super::matrix::SliceIndex{{index:({p},{m},{}),offset:{:?},count:{}}}",
        i.base, i.offset, i.count
    )
}
fn tile(a: Arrangement, (start, mask): Span) -> String {
    format!(
        "super::matrix::TileForm{{element:{},start:{start},mask:{mask}}}",
        arrangement(a)
    )
}
fn matrix(m: &Matrix) -> String {
    match *m {
        Matrix::Mask(n) => format!("TileMask({n})"),
        Matrix::Table => "Zt0(super::matrix::TableForm::Whole)".into(),
        Matrix::Bytes(p) => format!("Zt0(super::matrix::TableForm::Bytes({p}))"),
        Matrix::Lengths(p) => format!("Zt0(super::matrix::TableForm::VectorLength({p}))"),
        Matrix::Tile(a, s) => format!("Tile({})", tile(a, s)),
        Matrix::Slice(a, s, v, ref i) => format!(
            "TileSlice(&super::matrix::SliceForm{{tile:{},vertical:{v},index:{}}})",
            tile(a, s),
            index(i)
        ),
        Matrix::Array(a, p, ref i, groups) => {
            let elements = if p.is_some() {
                "Some(super::Arrangement::S),Some(super::Arrangement::D)".into()
            } else {
                option(a)
            };
            format!(
                "ArraySlice(&super::matrix::ArrayForm{{elements:&[{elements}],size_bit:{},index:{},groups:{groups}}})",
                p.unwrap_or(0),
                index(i)
            )
        }
    }
}
#[derive(Default)]
pub struct Layouts {
    vectors: Vec<Vector>,
    elements: Vec<Vec<Element>>,
    lanes: Vec<Lane>,
}
fn id<T: Eq + Clone>(items: &mut Vec<T>, x: &T) -> usize {
    items.iter().position(|v| v == x).unwrap_or_else(|| {
        items.push(x.clone());
        items.len() - 1
    })
}
impl Layouts {
    fn vector(&mut self, v: &Vector) -> String {
        format!("&VECTOR_{}", id(&mut self.vectors, v))
    }
    pub fn slot(&mut self, s: &Slot) -> String {
        use Slot::*;
        let expr = match s {
            Reg(c, r) => format!("Register(RegisterClass::{c:?},{r})"),
            Next(c, r) => format!("Next(RegisterClass::{c:?},{r})"),
            Stack(c, r) => format!("StackRegister(RegisterClass::{c:?},{r})"),
            BitRegister(p, b) => format!("BitRegister({p},{b})"),
            Scalar(r, p, table) => {
                let mut arr = String::new();
                for (class, m) in table {
                    match class {
                        Some(c) => write!(arr, "(Some(RegisterClass::{c:?}),{m}),").unwrap(),
                        None => arr.push_str("(None,0),"),
                    }
                }
                format!("Scalar({r},{p},&[{arr}])")
            }
            Modified {
                class,
                register,
                modifier,
                amount,
                extended,
            } => format!(
                "Modified(RegisterForm{{class:RegisterClass::{class:?},register:{register},modifier:{modifier:?},amount:{amount:?},extended:{extended}}})"
            ),
            Predicate {
                class,
                register,
                mask,
                fixed,
                merge,
                select,
            } => format!(
                "Predicate{{class:RegisterClass::{class:?},register:{register},mask:{mask},fixed:{fixed},merge:{merge},select:{select}}}"
            ),
            Vector(v) => format!("Vector({})", self.vector(v)),
            PredicateSlice(v, r) => format!("PredicateSlice({},{r})", self.vector(v)),
            List(l) => format!("List({},{},{})", self.vector(&l.vector), l.count, l.stride),
            Matrix(m) => matrix(m),
            Immediate(w) => format!("Immediate(&{w:?})"),
            Signed(w) => format!("Signed(&{w:?},{})", width(w)),
            Biased(w) => format!("Biased(&{w:?},1)"),
            Scaled(w, n) => format!("Scaled(&{w:?},{n})"),
            Fraction(w, n) => format!("Fraction(&{w:?},{n})"),
            Float(w) => format!("Float(&{w:?})"),
            ByteMask(w) => format!("ByteMask(&{w:?})"),
            ElementShift(w, right) => format!("ElementShift{{wire:&{w:?},right:{right}}}"),
            Shifted {
                wire,
                select,
                count,
                step,
                msl,
                infer,
                signed,
            } => format!(
                "Shifted{{wire:&{wire:?},width:{},select:{select},count:{count},step:{step},kind:super::ImmShift::{},infer:{infer},signed:{signed}}}",
                width(wire),
                if *msl { "Msl" } else { "Lsl" }
            ),
            Logical(p, w) => format!("Logical({p},{w})"),
            VectorLogical(p) => format!("VectorLogical({p})"),
            Numbers(p, m, t) => format!("Numbers({p},{m},&{t:?})"),
            Values(p, t) => {
                let [a, b] = t.map(|n| {
                    format!(
                        "super::Operand::Float(super::FloatImm::new({:?}))",
                        f32::from(n) * 0.5
                    )
                });
                format!("Values({p},const{{&[{a},{b}]}})")
            }
            Fixed(v) => format!("Fixed(super::Operand::{})", fixed(*v)),
            Condition(w) => format!("Condition(&{w:?})"),
            Selector(k, w) => format!("Selector(super::Selector::{k:?},&{w:?})"),
            Hint(p, h) => format!("Hint({p},&[super::Hint::{}])", h.join(",super::Hint::")),
            System(write) => format!("System{{start:5,write:{write}}}"),
            Pstate | PstateImmediate | SysOp => format!("{s:?}"),
            Target => "Address".into(),
            Memory(a) => format!("Memory(&{})", self.address(a)),
        };
        format!("Slot::{expr}")
    }
    fn address(&mut self, a: &Address) -> String {
        let base = match &a.base {
            Base::Stack(p) => format!("Stack({p})"),
            Base::Vector(v) => format!("Vector({})", self.vector(v)),
        };
        let offset = match &a.offset {
            Offset::Fixed(n) => format!("Fixed({n})"),
            Offset::Unsigned(w, shift) => format!("Unsigned{{wire:&{w:?},shift:{shift}}}"),
            Offset::VectorLength(w, scale, signed) => format!(
                "VectorLength{{wire:&{w:?},width:{},scale:{scale},signed:{signed}}}",
                width(w)
            ),
            Offset::Multiple((start, mask), unit) => {
                format!("Multiple{{start:{start},mask:{mask},unit:{unit}}}")
            }
            Offset::Register(field, shift, optional) => {
                format!("Register{{field:{field},shift:{shift},optional:{optional}}}")
            }
            Offset::Indexed(index, option, scaled, shift) => {
                format!("Indexed{{index:{index},option:{option},scaled:{scaled},shift:{shift}}}")
            }
            Offset::Immediate(start, width, shift, sign) => {
                format!("Immediate{{start:{start},width:{width},shift:{shift},sign:{sign:?}}}")
            }
            Offset::Vector(v, kind, signed, amount, (shift, mask)) => format!(
                "Vector(&memory::VectorIndex{{register:{},kind:ModifierKind::{kind:?},signed:{signed},amount:{amount},shift:{shift},mask:{mask}}})",
                self.vector(v)
            ),
        };
        format!(
            "AddressForm{{base:memory::BaseForm::{base},offset:memory::OffsetForm::{offset},writeback:Writeback::{:?}}}",
            a.writeback
        )
    }
    pub fn memory(&mut self, r: &Code) -> String {
        let Some(Slot::Memory(a)) = r.slots.last() else {
            panic!("missing address in {}", r.name)
        };
        format!("{}.read(inst.fields)", self.address(a))
    }
    fn tables(mut self) -> String {
        let mut out = String::new();
        for (i, v) in self.vectors.iter().enumerate() {
            let e = id(&mut self.elements, &v.elements);
            writeln!(out,"const VECTOR_{i}:super::vector::VectorForm=super::vector::VectorForm{{class:RegisterClass::{:?},register:{},shape:&{:?},elements:&ELEMENTS_{e}}};",v.class,v.register,v.shape).unwrap()
        }
        for (i, items) in self.elements.iter().enumerate() {
            write!(
                out,
                "const ELEMENTS_{i}:[super::vector::Element;{}]=[",
                items.len()
            )
            .unwrap();
            for (j, el) in items.iter().enumerate() {
                let lane = id(&mut self.lanes, &el.lane);
                let unbound = items
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| *x == el)
                    .fold(0, |m, (k, _)| m | (j ^ k));
                writeln!(out,"super::vector::Element{{arrangement:{},register_mask:{},fixed:{},unbound:{unbound},lane:Lane::L{lane}}},",option(el.arrangement),el.mask,el.fixed).unwrap()
            }
            out.push_str("];")
        }
        let mut read = String::new();
        let mut write = String::new();
        out.push_str("#[derive(Clone,Copy)]pub(super)enum Lane{");
        for (i, lane) in self.lanes.iter().enumerate() {
            write!(out, "L{i},").unwrap();
            let (r, p, w) = match lane {
                Lane::None => ("None".into(), "None".into(), "Ok((0,0))".into()),
                Lane::Constant(n) => (
                    format!("Some({n})"),
                    format!("Some({n})"),
                    "Ok((0,0))".into(),
                ),
                Lane::Field(parts) => (
                    format!("Some(super::operand::extract(&{parts:?},bits).0 as u8)"),
                    "Some(n)".into(),
                    format!("super::operand::deposit(&{parts:?},n as u64)"),
                ),
            };
            writeln!(read, "Self::L{i}=>{r},").unwrap();
            writeln!(write, "(Self::L{i},{p})=>{w},").unwrap()
        }
        write!(out,"}}impl Lane{{#[inline]pub(super)fn read(self,bits:u32)->Option<u8>{{match self{{{read}}}}}pub(super)const fn encode(self,index:Option<u8>)->Result<(u32,u32),super::Error>{{match(self,index){{{write}_=>Err(super::Error::Operand)}}}}}}").unwrap();
        out
    }
}
fn fixed(v: Fixed) -> &'static str {
    match v {
        Fixed::Zero => "Immediate(0)",
        Fixed::FloatZero => "Float(super::FloatImm::new(0.0))",
        Fixed::X16 => "reg(Register::X16)",
        Fixed::Csync => "Hint(super::Hint::Csync)",
        Fixed::Dsync => "Hint(super::Hint::Dsync)",
    }
}
pub fn generate(rows: &[Code], layouts: &mut Layouts) -> String {
    let (shapes, index) = intern(rows.iter().map(|r| &r.slots));
    let mut out = format!(
        "impl Code{{pub(super)const fn slots(self)->&'static [Slot]{{const INDEX:[u16;{}]={index:?};static SLOTS:[&[Slot];{}]=[",
        rows.len(),
        shapes.len()
    );
    for row in shapes {
        out.push_str("&[");
        for s in row {
            write!(out, "{},", layouts.slot(s)).unwrap()
        }
        out.push_str("],")
    }
    out.push_str("];SLOTS[INDEX[self.0 as usize]as usize]}}");
    out + &crate::spelling::generate(rows, layouts)
        + &crate::syntax::generate(rows, layouts)
        + &std::mem::take(layouts).tables()
}
