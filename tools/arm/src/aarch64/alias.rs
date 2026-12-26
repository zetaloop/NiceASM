use super::{
    encoding::Code,
    layout::Layouts,
    operand::{Class, Selector, Slot},
};
use crate::{
    json::{digits, symbols},
    model::{FlowKind, Form},
    output::enumeration,
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

fn field(f: &Form, x: &Value) -> String {
    let (pos, width) = f.field_range(x);
    let mask = u32::MAX >> (32 - width);
    if pos == 0 {
        format!("bits&{mask}")
    } else {
        format!("bits>>{pos}&{mask}")
    }
}
fn independent(x: &Value) -> bool {
    match x["op"].as_str() {
        Some("&&") => independent(&x["left"]) && independent(&x["right"]),
        Some("||") => independent(&x["left"]) || independent(&x["right"]),
        _ => x["name"] == "IsFeatureImplemented" || x["value"] == true,
    }
}
fn guard(f: &Form, x: &Value) -> String {
    let eval = |y| guard(f, y);
    if independent(x) {
        return "true".into();
    }
    match x["_type"].as_str().unwrap() {
        "AST.Bool" | "AST.Integer" => x["value"].to_string(),
        "Values.Value" => u32::from_str_radix(digits(x), 2).unwrap().to_string(),
        "AST.Identifier" | "AST.SquareOp" => format!("({})", field(f, x)),
        "AST.UnaryOp" => format!("!({})", eval(&x["expr"])),
        "AST.BinaryOp" => {
            let l = &x["left"];
            let r = &x["right"];
            let op = x["op"].as_str().unwrap();
            if op == "&&" {
                fn terms<'a>(x: &'a Value, out: &mut Vec<&'a Value>) {
                    if x["op"] == "&&" {
                        terms(&x["left"], out);
                        terms(&x["right"], out)
                    } else if !independent(x) && !out.contains(&x) {
                        out.push(x)
                    }
                }
                let mut tests = vec![];
                terms(x, &mut tests);
                return format!(
                    "({})",
                    tests.into_iter().map(eval).collect::<Vec<_>>().join("&&")
                );
            }
            if op == "IN" {
                let matches = r["values"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| {
                        let (m, n) = f.field_pattern(l, v);
                        format!("bits&{m:#x}=={n:#x}")
                    })
                    .collect::<Vec<_>>();
                return format!("({})", matches.join("||"));
            }
            if op == "::" {
                return format!("(({}<<{})|{})", eval(l), f.field_range(r).1, eval(r));
            }
            assert!(matches!(
                op,
                "&&" | "||" | "!=" | "==" | ">=" | ">" | "<" | "+"
            ));
            format!("({} {op} {})", eval(l), eval(r))
        }
        "AST.Function" => {
            let name = x["name"].as_str().unwrap();
            let args = x["arguments"].as_array().unwrap();
            let a = eval(&args[0]);
            match name {
                "UInt" => a,
                "IsZero" => format!("({a}==0)"),
                "IsOnes" => format!("({a}=={})", u32::MAX >> (32 - f.field_range(&args[0]).1)),
                "BitCount" => format!("{a}.count_ones()"),
                _ => {
                    let path = match name {
                        "MoveWidePreferred" => "immediate::wide_preferred",
                        "BFXPreferred" => "alias::extract_preferred",
                        "SVEMoveMaskPreferred" => "alias::sve_mask_preferred",
                        _ => panic!("{name}"),
                    };
                    format!(
                        "super::{path}({})",
                        args.iter()
                            .map(|x| field(f, x))
                            .collect::<Vec<_>>()
                            .join(",")
                    )
                }
            }
        }
        _ => panic!("{}: {x}", f.name),
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum Argument {
    Input(usize),
    Value(String),
}
impl std::fmt::Display for Argument {
    fn fmt(&self, o: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(i) => write!(o, "ops[{i}]"),
            Self::Value(s) => o.write_str(s),
        }
    }
}
fn imm(n: impl std::fmt::Display) -> Argument {
    Argument::Value(format!("Operand::Immediate({n})"))
}
fn zero(c: Class) -> Argument {
    Argument::Value(format!("Operand::reg(Register::{c:?}ZR)"))
}
#[derive(Clone, Default, Debug, PartialEq, Eq)]
struct Recipe {
    args: Vec<Argument>,
    setup: String,
}
impl Recipe {
    fn direct(n: usize) -> Self {
        Self {
            args: (0..n).map(Argument::Input).collect(),
            setup: String::new(),
        }
    }
    fn tied(&mut self, i: usize) {
        self.args.remove(i);
        write!(
            self.setup,
            "if !ops[0].same_registers(ops[{i}]){{return Err(Error::Operand);}}"
        )
        .unwrap()
    }
    fn emit(&self) -> String {
        let args = self
            .args
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        format!("{}Instruction::new(code,&[{args}])", self.setup)
    }
}
enum Preferred {
    Never,
    When(String),
    System(bool),
}
struct Alias<'a> {
    name: &'a str,
    read: Vec<String>,
    write: Recipe,
    preferred: Preferred,
}
fn identity<'a>(name: &'a str, read: &[String], preferred: Preferred) -> Alias<'a> {
    Alias {
        name,
        read: read.to_vec(),
        write: Recipe::direct(read.len()),
        preferred,
    }
}
fn omission<'a>(r: &'a Code, read: &[String]) -> Option<Alias<'a>> {
    let f = r.form;
    let mut a = identity(&r.mnemonic, read, Preferred::Never);
    let mut keep = read.len() - 1;
    let mut default = match r.slots.last()? {
        Slot::Biased(_) if f.bindings.contains_key("pattern") => {
            keep -= 1;
            vec![
                (
                    "pattern",
                    31,
                    Argument::Value("Operand::Pattern(super::PredicatePattern::ALL)".into()),
                ),
                ("imm4", 0, imm(1)),
            ]
        }
        Slot::Selector(Selector::Pattern, _) => vec![(
            "pattern",
            31,
            Argument::Value("Operand::Pattern(super::PredicatePattern::ALL)".into()),
        )],
        Slot::Hint(pos, options) if f.mnemonic != "STSHH" => {
            let mask = (options.len() - 1) << pos;
            a.preferred = Preferred::When(format!("bits&{mask}==0"));
            vec![(
                "",
                0,
                Argument::Value(format!("Operand::Hint(super::Hint::{})", options[0])),
            )]
        }
        _ => match f.mnemonic {
            "CLREX" | "ISB" => vec![("CRm", 15, imm(15))],
            "DCPS1" | "DCPS2" | "DCPS3" => vec![("imm16", 0, imm(0))],
            "RET" => vec![(
                "Rn",
                30,
                Argument::Value("Operand::reg(Register::X30)".into()),
            )],
            "IRG" => vec![("Rm", 31, zero(Class::X))],
            _ => return None,
        },
    };
    if matches!(a.preferred, Preferred::Never) {
        a.preferred = Preferred::When(
            default
                .iter()
                .map(|(field, n, _)| format!("bits&{:#x}=={}", f.mask(field), n << f.pos(field)))
                .collect::<Vec<_>>()
                .join("&&"),
        )
    }
    a.read.truncate(keep);
    a.write.args.truncate(keep);
    a.write.args.extend(default.drain(..).map(|(_, _, v)| v));
    Some(a)
}
fn system<'a>(r: &'a Code, read: &[String]) -> Vec<Alias<'a>> {
    let mut result = vec![];
    let index = usize::from(r.mnemonic == "SYSL");
    for alias in r.form.aliases {
        let syntax = symbols(alias).collect::<Vec<_>>();
        let name = syntax[0];
        let generic = syntax
            .iter()
            .any(|s| s.ends_with("_op_option") || *s == "RCTX");
        let optional = syntax.iter().any(|s| s.contains("optional_"));
        let register = syntax.iter().any(|s| s.starts_with("Xt"));
        for regs in [false, true] {
            if !optional && register != regs {
                continue;
            }
            let mut a = identity(name, &[], Preferred::System(regs));
            for (i, reader) in read.iter().enumerate() {
                let pos = a.read.len();
                let arg = if i == index {
                    if generic {
                        a.read.push(reader.clone());
                        a.write.setup = format!(
                            "let Operand::SysOp(op)=ops[{pos}]else{{return Err(Error::Operand)}};let op=pass!(op.for_alias(code,name,{regs}));"
                        );
                        Argument::Value("Operand::SysOp(op)".into())
                    } else {
                        Argument::Value(format!("Operand::SysOp(super::SysOp::{name})"))
                    }
                } else if regs {
                    a.read.push(reader.clone());
                    Argument::Input(pos)
                } else {
                    zero(Class::X)
                };
                a.write.args.push(arg)
            }
            result.push(a)
        }
    }
    if index == 0 {
        let mut a = identity(&r.mnemonic, &read[..1], Preferred::System(false));
        a.write.args.resize(read.len(), zero(Class::X));
        result.push(a)
    }
    result
}
fn aliases<'a>(r: &'a Code, base: &[String], layouts: &mut Layouts) -> Vec<Alias<'a>> {
    use Argument::{Input as Arg, Value as Expr};
    let f = r.form;
    let g = f.group;
    let m = f.mnemonic;
    if matches!(g, "systeminstrs" | "syspairinstrs") {
        return system(r, base);
    }
    let mut result = vec![];
    if !base.is_empty()
        && let Some(a) = omission(r, base)
    {
        result.push(a)
    }
    let n = base.len();
    let class = |i| match r.slots[i] {
        Slot::Reg(c, _) | Slot::Stack(c, _) => c,
        _ => panic!("{} argument {i}", r.name),
    };
    let number = |i: usize| format!("super::alias::number({}).unwrap()", base[i]);
    let merge = "super::register::RegisterView::Predicate(super::Predication::Merge)";
    let plain = "super::register::RegisterView::Plain";
    let z = "super::register::RegisterView::Predicate(super::Predication::Zero)";
    let bytes = "super::register::RegisterView::Arranged(super::Arrangement::B)";
    let view =
        |op: &str, src: &str, dst: &str| format!("super::alias::register_view({op},{src},{dst})");
    if matches!(r.slots.last(), Some(Slot::Biased(_))) {
        let mut a = identity(
            &r.mnemonic,
            &base[..n - 1],
            Preferred::When(format!("bits&{}==0", f.mask("imm4"))),
        );
        a.write.args.push(imm(1));
        result.push(a)
    }
    let mut aliases = f.aliases.iter().collect::<Vec<_>>();
    // LSL is also an insertion whose field reaches the top of the register.
    if g == "bitfield" {
        aliases.sort_by_key(|a| symbols(a).next() != Some("LSL"))
    }
    for alias in aliases {
        let syntax = symbols(alias).collect::<Vec<_>>();
        let name = syntax[0];
        if g == "pstate" {
            let on = u32::from(name == "SMSTART");
            for count in 0..2 {
                let when = if count == 0 {
                    "bits&0x600==0x600"
                } else {
                    "matches!(bits&0x600,0x200|0x400)"
                };
                let mut a = identity(
                    name,
                    &base[..count],
                    Preferred::When(format!("bits&0x709e0=={:#x}&&{when}", 0x30060 | (on << 8))),
                );
                if count == 0 {
                    a.write
                        .args
                        .push(Expr("Operand::Pstate(super::PstateField::Svcrsmza)".into()))
                } else {
                    a.write.setup="if !matches!(ops[0],Operand::Pstate(super::PstateField::Svcrsm|super::PstateField::Svcrza)){return Err(Error::Operand)}".into()
                }
                a.write.args.push(imm(on));
                result.push(a)
            }
            continue;
        }
        let preferred = if alias["preferred"]["value"] == false {
            Preferred::Never
        } else {
            Preferred::When(
                [&alias["condition"], &alias["preferred"]]
                    .into_iter()
                    .filter(|x| !independent(x))
                    .map(|x| guard(f, x))
                    .collect::<Vec<_>>()
                    .join("&&"),
            )
        };
        let mut a = identity(name, base, preferred);
        let args = &mut a.write.args;
        let setup = &mut a.write.setup;
        let read = &mut a.read;
        match (g, name) {
            (_, "CMP" | "CMN" | "CMPP" | "TST") => {
                read.remove(0);
                *args = vec![zero(class(0)), Arg(0), Arg(1)]
            }
            ("memop" | "memop_unpriv", _) => {
                read.remove(1);
                *args = vec![Arg(0), zero(class(1)), Arg(1)]
            }
            ("dp_3src", _) => {
                read.pop();
                args[3] = zero(class(3))
            }
            ("addsub_imm", "MOV") | (_, "SXTL" | "UXTL" | "CFLTZ" | "CFLTNZ") => {
                read.pop();
                args[n - 1] = imm(0)
            }
            ("log_imm" | "log_shift" | "addsub_carry" | "addsub_shift", _) => {
                read.remove(1);
                *args = vec![Arg(0), zero(class(1)), Arg(1)];
                if g == "log_shift" && name == "MOV" {
                    read[1] = format!(
                        "{}.read(inst)",
                        layouts.slot(&Slot::Reg(class(0), f.pos("Rm")))
                    );
                    args[2] = Expr("Operand::reg(pass!(ops[1].bare()))".into())
                }
            }
            ("movewide", "MOV") => {
                let size = 32 << f.fixed("sf");
                let invert = m == "MOVN";
                read[1] = format!(
                    "Operand::Immediate(super::immediate::wide_value({},{size},{invert}))",
                    base[1]
                );
                args[1] = Expr(format!(
                    "pass!(super::immediate::wide(pass!(super::alias::number(ops[1])),{size},{invert}))"
                ))
            }
            ("bitfield", _) => {
                let size = 32 << f.fixed("sf");
                let mask = size - 1;
                match name {
                    "SXTB" | "SXTH" | "SXTW" | "UXTB" | "UXTH" => {
                        read.truncate(2);
                        if size == 64 {
                            read[1] = format!("super::alias::narrow({})", base[1]);
                            args[1] = Expr("pass!(super::alias::widen(ops[1]))".into())
                        }
                        args[2] = imm(0);
                        args[3] = imm(match name.as_bytes()[3] {
                            b'B' => 7,
                            b'H' => 15,
                            _ => 31,
                        })
                    }
                    "ASR" | "LSR" => {
                        read.pop();
                        args[3] = imm(mask)
                    }
                    "LSL" => {
                        read.pop();
                        read[2] =
                            format!("Operand::Immediate({}.wrapping_neg()&{mask})", number(2));
                        *setup = format!(
                            "let shift=pass!(super::alias::number(ops[2]));if shift>={size}{{return Err(Error::Operand)}}"
                        );
                        args[2] = imm(format!("shift.wrapping_neg()&{mask}"));
                        args[3] = imm(format!("{mask}-shift"))
                    }
                    _ => {
                        if name == "BFC" {
                            read.remove(1);
                            args[1] = zero(class(1))
                        }
                        let i = read.len() - 2;
                        *setup = format!(
                            "let(lsb,width)=pass!(super::alias::range(ops[{i}],ops[{}],{size}));",
                            i + 1
                        );
                        if matches!(name, "UBFX" | "SBFX" | "BFXIL") {
                            args[2] = imm("lsb");
                            args[3] = imm("lsb+width-1");
                            read[i + 1] =
                                format!("Operand::Immediate({}+1-{})", number(3), number(2))
                        } else {
                            args[2] = imm(format!("lsb.wrapping_neg()&{mask}"));
                            args[3] = imm("width-1");
                            read[i] =
                                format!("Operand::Immediate({}.wrapping_neg()&{mask})", number(2));
                            read[i + 1] = format!("Operand::Immediate({}+1)", number(3))
                        }
                    }
                }
            }
            ("condsel", _) => {
                read.remove(2);
                if name.starts_with("CSET") {
                    read.remove(1);
                    args[1] = zero(class(1));
                    args[2] = zero(class(2))
                } else {
                    args[2] = Arg(1)
                }
                let i = read.len() - 1;
                read[i] = format!("super::alias::invert({}).unwrap()", base[3]);
                args[3] = Expr(format!("pass!(super::alias::invert(ops[{i}]))"))
            }
            ("extract", _) => {
                read.remove(2);
                *args = vec![Arg(0), Arg(1), Arg(1), Arg(2)]
            }
            ("barriers", _) => {
                read.clear();
                args[0] = imm(if name == "SSBB" { 0 } else { 4 })
            }
            ("compbranch_regs" | "compbranch_regs2", _) => args.swap(0, 1),
            ("compfault_regs", _) => args.swap(1, 2),
            ("compfault_imm" | "compbranch_imm", _) => {
                let i = if g == "compbranch_imm" { 1 } else { 2 };
                let op = if m.ends_with("GT") || m.ends_with("HI") {
                    "sub"
                } else {
                    "add"
                };
                args[i] = imm(format!(
                    "pass!(super::alias::number(ops[{i}])).wrapping_{op}(1)"
                ))
            }
            ("sve_int_log_imm", _) => {
                args[2] = Expr("pass!(super::alias::vector_complement(ops[2],ops[0]))".into())
            }
            (_, "FMOV") if matches!(m, "DUP" | "CPY") => {
                args[n - 1] = imm(0);
                *setup = format!(
                    "if !matches!(ops[{}],Operand::Float(f)if f.value().to_bits()==0){{return Err(Error::Operand)}}",
                    n - 1
                )
            }
            (_, "MOV") if m == "UMOV" => {
                let a = if class(0) == Class::W { "S" } else { "D" };
                *setup = format!(
                    "if !matches!(ops[1],Operand::Register(r)if matches!(r.arrangement(),Some(super::Arrangement::{a}))){{return Err(Error::Operand)}}"
                )
            }
            ("sve_int_perm_dup_i", "MOV") if !syntax.contains(&"[") => {
                let values = (0..32u32)
                    .map(|i| {
                        if i == 0 {
                            (None, 0)
                        } else {
                            (
                                Some(Class::element(i.isolate_lowest_one() as u8)),
                                ((i.isolate_lowest_one() << 1) - 1) & 31,
                            )
                        }
                    })
                    .collect();
                read[1] = format!(
                    "{}.read(inst)",
                    layouts.slot(&Slot::Scalar(f.pos("Zn"), f.pos("tsz"), values))
                );
                args[1] = Expr("pass!(super::alias::vector_element(ops[1]))".into())
            }
            (_, "MOV" | "MOVS") if m == "SEL" => {
                read.pop();
                read[1] = format!("{}.unwrap()", view(&base[1], plain, merge));
                args[1] = Expr(format!("pass!({})", view("ops[1]", merge, plain)));
                args[3] = Arg(0)
            }
            (_, "MOV" | "MOVS") if matches!(m, "AND" | "ANDS" | "ORR" | "ORRS") => {
                if n == 3 {
                    read.pop();
                    args[2] = Arg(1)
                } else if m.starts_with("OR") {
                    *read = vec![base[0].clone(), base[2].clone()];
                    *args = vec![
                        Arg(0),
                        Expr(format!("pass!({})", view("ops[1]", bytes, z))),
                        Arg(1),
                        Arg(1),
                    ]
                } else {
                    read.pop();
                    args[3] = Arg(2)
                }
            }
            (_, "NOT" | "NOTS") => {
                read.pop();
                args[3] = Expr(format!("pass!({})", view("ops[1]", z, bytes)))
            }
            (_, "CMPLE" | "CMPLS" | "CMPLO" | "CMPLT" | "FCMLE" | "FCMLT" | "FACLT" | "FACLE") => {
                args.swap(2, 3)
            }
            (_, "MOV" | "FMOV" | "ROR" | "ASR" | "LSL" | "LSR" | "MVN" | "REV64") => (),
            _ => panic!("{} {name} {g}", f.name),
        }
        result.push(a)
    }
    result
}
type Choices<'a> = BTreeMap<String, Vec<(&'a str, usize, Vec<Recipe>)>>;
fn add<'a>(all: &mut Choices<'a>, r: &'a Code, name: &str, n: usize, recipe: Recipe) {
    let list = all.entry(name.to_owned()).or_default();
    if let Some((_, _, recipes)) = list
        .iter_mut()
        .find(|(code, count, _)| *code == r.name && *count == n)
    {
        if !recipes.contains(&recipe) {
            recipes.push(recipe)
        }
    } else {
        let pos = list
            .iter()
            .rposition(|(code, _, _)| *code == r.name)
            .map_or(list.len(), |i| i + 1);
        list.insert(pos, (&r.name, n, vec![recipe]))
    }
}
fn candidates(mut all: Choices, names: &[String]) -> String {
    let mut entries = vec![];
    let mut index: Vec<String> = vec![];
    let mut transforms: Vec<Vec<Recipe>> = vec![];
    for name in names {
        let Some(values) = all.remove(name) else {
            assert!(name.ends_with('2'));
            index.push(index.last().unwrap().clone());
            continue;
        };
        let start = entries.len();
        for (code, n, recipes) in values {
            let id = if name == "HINT" {
                1
            } else if recipes == [Recipe::direct(n)] {
                0
            } else {
                2 + transforms
                    .iter()
                    .position(|v| v == &recipes)
                    .unwrap_or_else(|| {
                        transforms.push(recipes.clone());
                        transforms.len() - 1
                    })
            };
            let first = recipes
                .iter()
                .all(|r| r.args.first() == Some(&Argument::Input(0)));
            entries.push(format!("Candidate::new(Code::{code},{n},{id},{first})"))
        }
        index.push(format!("(Mnemonic::{name},{start},{})", entries.len()))
    }
    let mut out = format!(
        "use super::alias::Candidate;pub(super)const fn candidates(name:Mnemonic)->(Mnemonic,&'static [Candidate]){{static INDEX:[(Mnemonic,u16,u16);{}]=[{}];static ENTRIES:[Candidate;{}]=[{}];let(base,start,end)=INDEX[name.0 as usize];(base,ENTRIES.split_at(end as usize).0.split_at(start as usize).1)}}",
        index.len(),
        index.join(","),
        entries.len(),
        entries.join(",")
    );
    out.push_str("pub(super)const fn construct(name:Mnemonic,code:Code,transform:u8,ops:&[Operand])->Result<Instruction,Error>{match transform{1=>{let mut i=pass!(Instruction::from_operands(code,ops));let Some((code,bits))=id_hints(i.fields)else{return Err(Error::UnknownInstruction)};i.code=code;i.fields=bits;Ok(i)},");
    for (i, recipes) in transforms.iter().enumerate() {
        write!(out, "{}=>{{", i + 2).unwrap();
        let (last, rest) = recipes.split_last().unwrap();
        for r in rest {
            write!(out,"{{const fn attempt(code:Code,ops:&[Operand])->Result<Instruction,Error>{{{}}}if let Ok(i)=attempt(code,ops){{return Ok(i)}}}}",r.emit()).unwrap()
        }
        out += &last.emit();
        out.push_str("},")
    }
    out + "_=>unreachable!(),}}"
}
pub fn generate(rows: &[Code], layouts: &mut Layouts) -> (String, usize) {
    let mut all = Choices::new();
    let mut names = BTreeSet::new();
    let mut targets = BTreeSet::new();
    let mut branches = BTreeSet::new();
    let mut preferred = String::new();
    let mut spells = vec![];
    let mut flags = vec![0u64; rows.len().div_ceil(64)];
    let mut order: Vec<_> = (0..rows.len()).collect();
    order.sort_by_key(|&i| {
        let r = &rows[i];
        (
            !matches!(r.form.group, "log_shift" | "addsub_shift"),
            r.slots
                .iter()
                .any(|s| matches!(s, Slot::Logical(..) | Slot::VectorLogical(_))),
            r.mnemonic == "MOVN",
        )
    });
    for r in rows {
        let mut read: Vec<_> = r
            .slots
            .iter()
            .map(|s|{
                let expr=layouts.slot(s);
                if matches!(s,Slot::Modified{extended:true,..}){
                    let sp=r.slots.iter().filter_map(|s|if let Slot::Stack(_,p)=s{let mask=31u32<<p;Some(format!("inst.fields&{mask}=={mask}"))}else{None}).collect::<Vec<_>>().join("||");
                    format!("{{let Slot::Modified(form)={expr}else{{unreachable!()}};form.preferred(inst.fields,{sp}).into()}}")
                }else{format!("{expr}.preferred(inst)")}
            })
            .collect();
        if let Some(i) = r.tied {
            read.insert(i, read[0].clone())
        }
        spells.push((r.mnemonic.clone(), read))
    }
    for &i in &order {
        let r = &rows[i];
        let n = r.slots.len();
        if matches!(r.slots.as_slice(), [Slot::Target])
            && matches!(r.flow_kind(), FlowKind::DirectJump | FlowKind::DirectCall)
        {
            branches.insert(&r.mnemonic);
        }
        add(&mut all, r, &r.mnemonic, n, Recipe::direct(n));
    }
    let transfer = |r: &Code| ["size", "VR", "opc"].map(|k| r.form.read(r, k));
    let offsets: BTreeMap<_, _> = rows
        .iter()
        .filter(|r| r.form.group == "ldst_unscaled")
        .map(|r| (transfer(r), r))
        .collect();
    let mut scaled: Vec<_> = rows.iter().filter(|r| r.form.group == "ldst_pos").collect();
    scaled.sort_by_key(|r| transfer(r));
    for r in scaled {
        let other = offsets[&transfer(r)];
        let mut recipe = Recipe::direct(2);
        if let (
            Slot::Selector(Selector::Prefetch(a), _),
            Slot::Selector(Selector::Prefetch(b), _),
        ) = (&r.slots[0], &other.slots[0])
        {
            for bit in 0..32 {
                if (a & !b) >> bit & 1 != 0 {
                    write!(recipe.setup,"if matches!(ops[0],Operand::Immediate({bit})){{return Err(Error::Operand)}}").unwrap()
                }
            }
        }
        add(&mut all, other, &r.mnemonic, 2, recipe)
    }
    for &i in &order {
        let r = &rows[i];
        let mut register = |name: &str| {
            names.insert(name.to_owned());
            if r.form.suffix.contains(&"s_2_option") {
                names.insert(format!("{name}2"));
            }
            if r.relative().is_some() {
                targets.insert(name.to_owned());
            }
        };
        register(&r.mnemonic);
        if let Some(j) = r.tied {
            let n = r.slots.len() + 1;
            let mut recipe = Recipe::direct(n);
            recipe.tied(j);
            add(&mut all, r, &r.mnemonic, n, recipe)
        }
        let mut sys = String::new();
        for mut a in aliases(r, &spells[i].1, layouts) {
            register(a.name);
            let count = a.read.len();
            if let Some(j) = r.tied {
                let mut short = a.write.clone();
                short.args.remove(j);
                short.setup = "let ops=[ops[0],ops[0],ops[1]];".into();

                a.write.tied(j);
                add(&mut all, r, a.name, count, a.write);
                add(&mut all, r, a.name, count - 1, short);
                continue;
            }
            add(&mut all, r, a.name, count, a.write);
            if matches!(a.preferred, Preferred::Never) {
                continue;
            }
            flags[i / 64] |= 1 << (i % 64);
            let spelling = (a.name.to_owned(), a.read);
            let n = spells
                .iter()
                .position(|v| v == &spelling)
                .unwrap_or_else(|| {
                    spells.push(spelling);
                    spells.len() - 1
                });
            match a.preferred {
                Preferred::When(test) => {
                    let when = if test.is_empty() { "" } else { " if " };
                    writeln!(preferred, "Code::{}{when}{test}=>Spelling({n}),", r.name).unwrap()
                }
                Preferred::System(regs) => {
                    write!(sys, "(Mnemonic::{},{regs})=>Spelling({n}),", a.name).unwrap()
                }
                _ => unreachable!(),
            }
        }
        if !sys.is_empty() {
            writeln!(preferred,"Code::{}=>match super::SysOp::spelling(bits,inst.mnemonic()){{{sys}_=>Spelling(inst.code.0)}},",r.name).unwrap()
        }
    }
    let names = names.into_iter().collect::<Vec<_>>();
    let mut out = enumeration("Mnemonic", &names, false);
    crate::output::target_method(&mut out, &targets, true);
    out.push_str("#[cfg(feature=\"alloc\")]impl Mnemonic{pub(super)fn branch_template(self)->Option<Result<super::block::Word,Error>>{match self{");
    for name in branches {
        writeln!(out,"Self::{name}=>Some(const{{super::Block::template(Instruction::template(Mnemonic::{name},&mut [Operand::Address(0)]),Some(false))}}),").unwrap();
    }
    out.push_str("_=>None}}}");
    let (readers, ids) = crate::output::intern(spells.iter().flat_map(|(_, items)| items));
    let mut ids = ids.into_iter();
    let width = spells.iter().map(|s| s.1.len()).max().unwrap();
    let mut labels = String::new();
    let mut operands = String::new();
    for (name, fields) in &spells {
        write!(labels, "Mnemonic::{name},").unwrap();
        let mut values = ids.by_ref().take(fields.len()).collect::<Vec<_>>();
        values.resize(width, 0);
        write!(operands, "({},{values:?}),", fields.len()).unwrap()
    }
    out.push_str("use super::{Instruction,Spelling,Operand,Error};");
    for (i, reader) in readers.iter().enumerate() {
        writeln!(out, "fn arg_{i}(inst:&Instruction)->Operand{{{reader}}}").unwrap()
    }
    write!(
        out,
        "pub(super)static READERS:[fn(&Instruction)->Operand;{}]=[",
        readers.len()
    )
    .unwrap();
    for i in 0..readers.len() {
        write!(out, "arg_{i},").unwrap()
    }
    write!(out,"];pub(super)static MNEMONICS:[Mnemonic;{}]=[{labels}];impl Spelling{{#[inline]pub(super)fn operands(self)->&'static[u16]{{static OPS:[(u8,[u16;{width}]);{}]=[{operands}];let(n,row)=&OPS[self.0 as usize];&row[..*n as usize]}}}}",spells.len(),spells.len()).unwrap();
    write!(out,"pub(super)static ALIAS_CODES:[u64;{}]={flags:?};pub(super)fn preferred(inst:&Instruction)->Spelling{{let bits=inst.fields;match inst.code{{{preferred}_=>Spelling(inst.code.0)}}}}",flags.len()).unwrap();
    (out + &candidates(all, &names), names.len())
}
