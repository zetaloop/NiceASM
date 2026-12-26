use super::{
    address::{Offset, Writeback},
    encoding::Code,
    execution::Mops,
    layout::Layouts,
    memory::Kind,
    operand::{Class, Slot},
};
use crate::{
    model::FlowKind,
    output::{Arms, intern},
};
use std::{
    collections::BTreeMap,
    fmt::{self, Write},
};
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Field {
    X(u32),
    Stack(u32),
    Plus(u32, u32),
    Fixed(u32),
    Sp,
}
use Field::*;
impl fmt::Display for Field {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fixed(i) => write!(f, "Fixed(Register::X{i})"),
            Sp => f.write_str("Fixed(Register::SP)"),
            _ => write!(f, "{self:?}"),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Range {
    Low(u32),
    Slice(u32, u32),
    NoTag,
    Tag,
    Tags,
    Bit,
    Extend(u32),
    Index(u32),
    Shift(u32),
    Variable(u32, bool),
    Extract(u32, bool),
    Bitfield(u32, u8),
    Keep(u32),
    Ct,
    Flags,
    Ptr,
    Optional,
    Modifier,
}
use Range::*;
impl Range {
    fn emit(self) -> String {
        let simple = match self {
            Low(n) => format!("range(0,{n})"),
            Slice(i, n) => format!("range({i},{n})"),
            NoTag => "outside(64,56,4)".into(),
            Tag => "tag_mask(values,Stack(5).register(word))".into(),
            Tags => "tags(values,cpu,Stack(5).register(word),X(0).register(word))".into(),
            Bit => "range(((word>>31)<<5)|(word>>19&31),1)".into(),
            Extend(n) => format!("range(0,(8u32<<(word>>13&3)).min({n}-(word>>10&7)))"),
            Index(shift) => {
                let end = match shift {
                    0 => "64".into(),
                    1 => "64-(word>>12&1)".into(),
                    _ => format!("64-{shift}*(word>>12&1)"),
                };
                format!("range(0,(8u32<<(word>>13&3)).min({end}))")
            }
            Shift(n) => {
                let first = "if matches!(shift,1|2){count}else{0}";
                let length = format!("if shift==3{{{n}}}else{{{n}-count}}");
                return format!(
                    "{{let shift=word>>22&3;let count=word>>10&63;Coverage::range({first},{length})}}"
                );
            }
            Variable(n, left) => format!("shift({n},{left},values,X(16).register(word))"),
            Extract(n, true) => format!("range(word>>10&63,{n}-(word>>10&63))"),
            Extract(_, false) => "range(0,word>>10&63)".into(),
            Bitfield(n, part) => {
                let range = match part {
                    0 => "let start=if r<=s{r}else{0};Coverage::range(start,s+1-start)".into(),
                    1 => format!("Coverage::range(0,if r>s{{{n}-r}}else{{0}})"),
                    _ => format!("let end=({n}+s-r)%{n}+1;Coverage::range(end,{n}-end)"),
                };
                return format!("{{let r=word>>16&63;let s=word>>10&63;{range}}}");
            }
            Keep(n) => format!("outside({n},(word>>21&3)*16,16)"),
            Ct => "range(0,32<<(word>>22&1))".into(),
            Flags => "all(u128::from(u64::from(word&15).rotate_left(word>>15&63)))".into(),
            Ptr => "range(0,64-(word>>10&7))".into(),
            Optional => "optional(64)".into(),
            Modifier => {
                let sp = "Stack(5).register(word)==Register::SP";
                return format!("if {sp}{{Coverage::optional(64)}}else{{Coverage::default()}}");
            }
        };
        format!("Coverage::{simple}")
    }
}
#[derive(Default)]
pub struct General {
    reads: Vec<(Field, Range)>,
    writes: Vec<Field>,
    path: Path,
}
#[derive(Default, Debug)]
enum Path {
    #[default]
    Always,
    Conditional,
    Constrained,
}
impl General {
    pub fn active(&self) -> bool {
        !self.reads.is_empty() || !self.writes.is_empty()
    }
    fn read(&mut self, x: Field, n: u32) {
        self.reads.push((x, Low(n)))
    }
    fn address(&mut self, r: &Code, transfer: Option<&super::memory::Transfer>) {
        let g = r.form.group;
        let m = r.form.mnemonic;
        let mut base = vec![];
        let mut wb = false;
        if let Some(Slot::Memory(a)) = r.slots.last() {
            if let Offset::Indexed(pos, _, _, s) = a.offset {
                base.push((X(pos), Index(s)))
            }
            base.push((Stack(5), Low(64)));
            if let Offset::Register(pos, _, _) = a.offset {
                base.push((X(pos), Low(64)))
            }
            wb = a.writeback != Writeback::None
        }
        let Some(t) = transfer else {
            if let [_, Slot::Reg(Class::X, pos), Slot::Memory(_)] = r.slots.as_slice() {
                base.push((X(*pos), Low(64)))
            }
            self.reads = base;
            return;
        };
        let n = 8 * t.bytes;
        let mut after = false;
        let wide = |p, i| if i == 0 { X(p) } else { Plus(p, i) };
        match t.kind {
            Kind::Compare => {
                after = true;
                let order = if g == "rcwcomswap" { [0, 16] } else { [16, 0] };
                for p in order {
                    for i in 0..=u32::from(t.pair) {
                        self.read(wide(p, i), n)
                    }
                }
                self.writes.push(X(16));
                if t.pair {
                    self.writes.push(Plus(16, 1))
                }
            }
            Kind::Block => {
                after = !t.load;
                for i in 0..8 {
                    let x = wide(0, i);
                    if t.load {
                        self.writes.push(x)
                    } else if i == 0 && m.ends_with('0') {
                        self.reads.push((x, Slice(32, 32)))
                    } else {
                        self.read(x, 64)
                    }
                }
                if m.contains('V') {
                    self.writes.push(X(16))
                }
            }
            Kind::Update if t.pair => {
                after = !r.rcw();
                self.read(X(0), 64);
                self.read(X(16), 64);
                self.writes.extend([X(0), X(16)]);
                self.path = Path::Constrained
            }
            Kind::Update if !t.vector => {
                after = r.rcw();
                self.read(X(16), n);
                self.writes.push(X(0))
            }
            _ if g == "ldsttags" => match m {
                "LDG" => {
                    self.reads.push((X(0), NoTag));
                    self.writes.push(X(0))
                }
                "LDGM" => self.writes.push(X(0)),
                "STGM" | "STZGM" => {
                    after = true;
                    self.reads
                        .push((X(0), if m == "STGM" { Tags } else { Low(4) }))
                }
                _ => {
                    after = m.contains('2');
                    self.reads.push((Stack(0), Slice(56, 4)))
                }
            },
            _ => {
                if !t.vector {
                    let rt2 = if g == "ldiappstilp" { 16 } else { 10 };
                    if t.load {
                        self.writes.push(X(0));
                        if t.pair {
                            self.writes.push(X(rt2))
                        }
                    } else {
                        self.read(X(0), n);
                        if t.pair {
                            self.read(X(rt2), n)
                        }
                        if t.kind == Kind::Exclusive {
                            self.writes.push(X(16))
                        }
                    }
                }
                if t.kind == Kind::Exclusive && (!t.load || t.pair)
                    || t.pair
                        && (t.load
                            || !t.vector && g != "ldstnapair_offs" && !matches!(m, "STGP" | "STLP"))
                    || !t.vector
                        && matches!(
                            g,
                            "ldst_pos"
                                | "ldst_immpre"
                                | "ldst_immpost"
                                | "ldst_pac"
                                | "ldapstl_writeback"
                        )
                {
                    self.path = Path::Constrained
                }
            }
        }
        if after {
            self.reads.extend(base)
        } else {
            self.reads.splice(..0, base);
        }
        if wb {
            self.writes.push(Stack(5))
        }
    }
    fn auth(&mut self, m: &str) {
        let link = Fixed(30);
        if m.ends_with("1716") || m.ends_with("171615") {
            self.read(Fixed(17), 64);
            self.read(Fixed(16), 64);
            self.reads.push((
                Fixed(15),
                if m.ends_with("1716") {
                    Optional
                } else {
                    Low(64)
                },
            ));
            self.writes.push(Fixed(17));
            return;
        }
        if matches!(m, "PACIAZ" | "PACIBZ" | "AUTIAZ" | "AUTIBZ" | "XPACLRI") || m.contains("SP") {
            self.read(link, 64);
            if matches!(m, "AUTIASP" | "AUTIBSP") {
                self.reads.push((Fixed(16), Optional))
            }
            if m.contains("SP") {
                self.read(Sp, 64)
            }
            if m.ends_with("PPCR") {
                self.read(X(5), 64)
            }
            self.writes.push(link)
        } else {
            self.read(X(0), 64);
            if matches!(m, "AUTIA" | "AUTIB") {
                self.reads.push((Fixed(16), Modifier))
            }
            if matches!(
                m,
                "AUTIA" | "AUTIB" | "PACIA" | "PACIB" | "PACDA" | "PACDB" | "AUTDA" | "AUTDB"
            ) {
                self.read(Stack(5), 64)
            }
            self.writes.push(X(0))
        }
    }
    fn branch(&mut self, r: &Code) {
        use FlowKind::*;
        let m = r.form.mnemonic;
        let kind = r.flow_kind();
        if matches!(m, "ERETAA" | "ERETAB") {
            self.read(Sp, 64)
        } else if kind == Return && m != "RET" {
            self.read(Fixed(30), 64);
            self.read(Sp, 64);
            if m.ends_with("PPCR") {
                self.read(X(0), 64)
            } else if !m.ends_with("PPC") {
                self.reads.push((Fixed(16), Optional))
            }
        } else if matches!(kind, IndirectJump | IndirectCall | Return) {
            self.read(X(5), 64);
            if m.ends_with(['A', 'B']) {
                self.read(Stack(0), 64)
            }
        }
        if matches!(kind, DirectCall | IndirectCall) {
            self.writes.push(Fixed(30))
        }
    }
    pub fn new(r: &Code) -> Self {
        let mut p = Self::default();
        let f = r.form;
        let m = f.mnemonic;
        let g = f.group;
        let n = if f.has("sf") {
            32 << f.read(r, "sf")
        } else {
            64
        };
        if r.lanes() {
            return p;
        }
        let transfer = r.transfer();
        if transfer.is_some() || matches!(r.slots.last(), Some(Slot::Memory(_))) {
            p.address(r, transfer.as_ref());
            return p;
        }
        if let Some((kind, _)) = r.mops() {
            if matches!(kind, Mops::Set | Mops::Setg) {
                p.read(X(16), 8)
            }
            p.read(X(0), 64);
            if matches!(kind, Mops::Cpy | Mops::Cpyf) {
                p.read(X(16), 64)
            }
            p.read(X(5), 64);
            return p;
        }
        match g {
            "dp_1src_imm" | "dp_1src" | "hints"
                if m.starts_with("PACI")
                    || m.starts_with("PACD")
                    || m.starts_with("PACN")
                    || m.starts_with("AUT")
                    || m.starts_with("XPAC") =>
            {
                p.auth(m)
            }
            "hints" if m == "CHKFEAT" => {
                p.read(Fixed(16), 64);
                p.writes.push(Fixed(16))
            }
            "branch_imm" | "branch_reg" | "miscbranch" => p.branch(r),
            "testbranch" | "testfault" => p.reads.push((X(0), Bit)),
            "compbranch" | "compbranch_imm" | "compfault_imm" => p.read(X(0), n),
            "compbranch_regs" | "compbranch_regs2" | "compfault_regs" => {
                let width = if f.has("H") { 8 << f.fixed("H") } else { n };
                for pos in [0, 16] {
                    p.read(
                        if g == "compfault_regs" {
                            Stack(pos)
                        } else {
                            X(pos)
                        },
                        width,
                    )
                }
            }
            "condcmp_imm" | "condcmp_reg" => {
                p.path = Path::Conditional;
                p.read(X(5), n);
                if f.has("Rm") {
                    p.read(X(16), n)
                }
            }
            "pcreladdr" | "sve_int_read_vl_a" | "sve_int_read_svl_a" | "tchange_imm" => {
                p.writes.push(X(0))
            }
            "systeminstrswithreg" => p.read(X(0), 64),
            "tchange_reg" => {
                p.read(X(5), 32);
                p.writes.push(X(0))
            }
            "rmif" => p.reads.push((X(5), Flags)),
            "setf" => p.read(X(5), if m == "SETF8" { 9 } else { 17 }),
            "sve_int_cterm" => p.reads.extend([(X(5), Ct), (X(16), Ct)]),
            "movewide" => {
                if m == "MOVK" {
                    p.reads.push((X(0), Keep(n)))
                }
                p.writes.push(X(0))
            }
            "extract" => {
                p.reads
                    .extend([(X(5), Extract(n, false)), (X(16), Extract(n, true))]);
                p.writes.push(X(0))
            }
            "bitfield" => {
                p.reads.push((X(5), Bitfield(n, 0)));
                if m == "BFM" {
                    p.reads
                        .extend([(X(0), Bitfield(n, 1)), (X(0), Bitfield(n, 2))])
                }
                p.writes.push(X(0))
            }
            "dp_2src" if matches!(m, "LSLV" | "LSRV" | "ASRV" | "RORV") => {
                p.read(X(16), n.ilog2());
                p.reads.push((
                    X(5),
                    if m == "RORV" {
                        Low(n)
                    } else {
                        Variable(n, m == "LSLV")
                    },
                ));
                p.writes.push(X(0))
            }
            "addsub_carry" | "addsub_ext" | "addsub_shift" | "addsub_imm" | "addsub_immtags"
            | "addsub_pt" | "dp_1src" | "dp_2src" | "dp_3src" | "log_imm" | "log_shift"
            | "minmax_imm" | "sve_int_arith_vl" | "sve_int_arith_svl" => {
                for (i, s) in r.slots.iter().enumerate() {
                    let (field, bits) = match *s {
                        Slot::Reg(c, v) => (X(v), c.bits()),
                        Slot::Stack(c, v) => (Stack(v), c.bits()),
                        Slot::Modified {
                            class, register, ..
                        } => (X(register), class.bits()),
                        _ => continue,
                    };
                    if i == 0 {
                        p.writes.push(field);
                        continue;
                    }
                    let range = match (m, i) {
                        ("GMI", 1) => Slice(56, 4),
                        ("GMI", 2) => Tag,
                        ("IRG", 1) => NoTag,
                        ("IRG", 2) => Low(16),
                        ("SUBP" | "SUBPS", _) => Low(56),
                        _ if m.starts_with("CRC32") && i == 2 => Low(match m.as_bytes().last() {
                            Some(b'B') => 8,
                            Some(b'H') => 16,
                            _ => bits,
                        }),
                        _ if i == 2 => match g {
                            "addsub_pt" => Ptr,
                            "addsub_ext" => Extend(n),
                            "addsub_shift" | "log_shift" => Shift(n),
                            _ => Low(bits),
                        },
                        _ => Low(bits),
                    };
                    p.reads.push((field, range))
                }
            }
            _ => (),
        }
        p
    }
}
pub fn generate(rows: &[Code], general: &[General], layouts: &mut Layouts) -> (String, String) {
    let mut plans = Arms::default();
    let mut stack = BTreeMap::<(u32, String), Vec<String>>::new();
    let (roles, ids) = intern(general.iter().flat_map(|p| p.reads.iter().map(|v| v.1)));
    let mut ids = ids.into_iter();
    for (r, p) in rows.iter().zip(general) {
        if !p.active() {
            continue;
        }
        let mut reads = String::new();
        let mut writes = String::new();
        for (field, _) in &p.reads {
            write!(reads, "({field},{}),", ids.next().unwrap()).unwrap()
        }
        for field in &p.writes {
            write!(writes, "{field},").unwrap();
            if let Stack(pos) = field {
                let expr = if let Some(s @ Slot::Memory(_)) = r.slots.last() {
                    format!("Writeback(const{{{}}}.read(inst))", layouts.slot(s))
                } else {
                    format!(
                        "Compute(Mnemonic::{},const{{{}}}.read(inst),const{{{}}}.read(inst))",
                        r.mnemonic,
                        layouts.slot(&r.slots[1]),
                        layouts.slot(&r.slots[2])
                    )
                };
                stack
                    .entry((*pos, expr))
                    .or_default()
                    .push(format!("Code::{}", r.name))
            }
        }
        plans.add(
            &r.name,
            format!(
                "General{{reads:&[{reads}],writes:&[{writes}],path:Path::{:?}}}",
                p.path
            ),
        );
    }
    let mut out = String::from(
        "pub(super)fn stack(inst:&Instruction)->Option<super::effects::stack::Stack>{use super::effects::{stack::Stack,general::Field};Some(match inst.code(){",
    );
    for ((p, expr), codes) in stack {
        write!(
            out,
            "{} if Field::Stack({p}).register(inst.fields)==Register::SP=>Stack::{expr},",
            codes.join("|")
        )
        .unwrap()
    }
    out.push_str("_=>return None})}");
    let mut access = format!(
        "use crate::aarch64::effects::{{general::{{Field::*,General,Path}},ranges::Coverage}};pub(in crate::aarch64)fn general(code:Code)->General{{match code{{{}_=>General::default()}}}}pub(in crate::aarch64)fn coverage(id:u8,word:u32,values:&impl RegisterValues,cpu:Option<&(impl crate::aarch64::cpu::Target+?Sized)>)->Coverage{{match id{{",
        plans.emit("Code")
    );
    for (i, r) in roles.iter().enumerate() {
        writeln!(access, "{i}=>{},", r.emit()).unwrap()
    }
    access.push_str("_=>unreachable!()}}");
    (out, access)
}
