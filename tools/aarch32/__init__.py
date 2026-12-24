from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

from .. import names
from ..arm.decode import node_dispatch
from ..arm.slot import Slot
from . import effects, system, vector
from .forms import COPROCESSOR, FP_MEMORY, Form, forms


def selectors(source: Path, ty: str, pages: tuple[str, str]) -> list[str]:
    options: dict[int, str] = {}
    for page in pages:
        table = ET.parse(source / f"{page}.xml")
        values = {}
        for row in table.findall('.//table[@class="valuetable"]//tbody/row'):
            name = row.findtext('entry[@class="symbol"]')
            if name and name not in ("RESERVED", "UNPREDICTABLE"):
                bits = "".join(
                    x.text or "" for x in row.findall('entry[@class="bitfield"]')
                )
                values[int(bits, 2)] = name.upper()
        assert not options or options == values
        options = values
    assert options
    lines = [f"impl {ty} {{"]
    if ty == "BankedReg":
        lines.append(
            f"pub(super) const ALLOCATED:u64={sum(1 << b for b in options):#x};"
        )
    lines.extend(
        f"pub const {name}:Self=Self({bits});" for bits, name in options.items()
    )
    lines.append(
        names.lookup(list(options.values()), f"Self({list(options)}[i as usize])")
    )
    lines.append("pub fn name(self)->Option<&'static str> {match self.0 {")
    lines.extend(f'{bits}=>Some("{name.lower()}"),' for bits, name in options.items())
    lines.append("_ => None }}}")
    return lines


def list_syntax(rows: list[Form]) -> list[str]:
    # A single register in braces can also be a Rust variable. Resolve its
    # position during macro expansion, before Rust tries to resolve the name.
    positions: dict[int, set[str]] = {0: {"VPUSH", "VPOP"}, 1: set()}
    structures = set()
    for form in rows:
        for i, slot in enumerate(form.slots()):
            if slot.kind == "Structure":
                structures.add(form.mnemonic)
            if slot.kind in {"Registers", "StackList", "Vectors", "Structure"}:
                positions[i].add(form.mnemonic)
    lines = [
        '#[cfg(feature="alloc")] #[doc(hidden)] #[macro_export] macro_rules! __aarch32_braces {'
    ]
    for i, mnemonics in positions.items():
        stems = {name.split("_")[0] for name in mnemonics}
        conditions = [
            "",
            *"eq ne cs hs cc lo mi pl vs vc hi ls ge lt gt le al nv".split(),
        ]
        names = [n + c for n in sorted(stems) for c in conditions]
        choices = "".join(f"$({op})?" for n in names for op in (n.lower(), n.upper()))
        prefix = "[]" if i == 0 else "[$first:tt]"
        lines.append(
            f"({prefix} ({choices}) $request:expr, $args:tt)=>{{$crate::aarch32!(@list $args)}};"
        )
    lines.append(
        "($pos:tt $op:tt $request:expr, $args:tt)=>{$crate::aarch32!(@value $request, $pos $args)};}"
    )
    lines.append(
        '#[cfg(feature="alloc")] #[doc(hidden)] impl Mnemonic {pub const fn list_at(self,index:usize)->bool {matches!((self,index),'
    )
    lines.append(
        "|".join(
            "(" + "|".join("Self::" + key for key in sorted(group)) + f",{i})"
            for i, group in positions.items()
        )
    )
    lines.append(")}}")
    lines.append(
        '#[cfg(feature="alloc")] impl Mnemonic {pub(super) const fn structure(self)->bool {matches!(self,'
        + "|".join("Self::" + key for key in sorted(structures))
        + ")}}"
    )
    return lines


def identify(rows: list[Form], held: int = 0) -> list[str]:
    # Dispatch on shared opcode bits before testing exclusions local to a form.
    common = 0xFFFF_FFFF
    for f in rows:
        common &= f.mask
    field = common & ~held
    groups = defaultdict(list)
    for f in rows:
        groups[f.value & field].append(f)
    if 1 < len(groups) < len(rows):
        lines = [f"match word & {field:#x} {{"]
        for bits, group in groups.items():
            lines.append(f"{bits:#x} => {{")
            lines.extend(identify(group, common))
            lines.append("}")
        return [*lines, "_ => None }"]

    lines = []
    guards = defaultdict(list)
    for f in rows:
        guards[tuple(f.excluded)].append(f)
    for excluded, group in guards.items():
        test = [f"word & {mask:#x} != {value:#x}" for mask, value in excluded]
        if len(group) == 1:
            f = group[0]
            if mask := f.mask & ~held:
                test.insert(0, f"word & {mask:#x} == {f.value & mask:#x}")
            target = f"Some(Code::{f.name})"
            if not test:
                return [*lines, target]
            lines.append(f"if {' && '.join(test)} {{return {target};}}")
            continue
        if test:
            lines.append(f"if {' && '.join(test)} {{")
        matches = defaultdict(list)
        for f in group:
            matches[f.mask & ~held].append((f.value & ~held, f"Some(Code::{f.name})"))
        lines.extend(node_dispatch(matches, []))
        if test:
            lines.append("}")
    return [*lines, "None"]


def layouts(rows: list[Form]) -> list[str]:
    slots = {}
    offsets = {}
    fields = []
    layouts = []
    for f in rows:
        shape = tuple(f.slots())
        if shape not in offsets:
            offsets[shape] = len(fields)
            fields.extend(slots.setdefault(s, len(slots)) for s in shape)
        layouts.append(f"Layout::new({offsets[shape]},{len(shape)},Alias::{f.alias()})")
    return [
        "use super::operand::{Alias,Field,Layout};",
        f"pub(super) static SLOTS:[Slot;{len(slots)}]=[{','.join(map(str, slots))}];",
        f"pub(super) static FIELDS:[Field;{len(fields)}]=["
        + ",".join(f"Field({i})" for i in fields)
        + "];",
        f"pub(super) static LAYOUTS:[Layout;{len(rows)}]=[{','.join(layouts)}];",
        f"pub(super) static READERS:[fn(&Instruction)->Operand;{len(slots)}]=["
        + ",".join(f"Field::extract::<{i}>" for i in range(len(slots)))
        + "];",
    ]


def register_plans(rows: list[Form]) -> list[str]:
    masks: dict[tuple[int, ...], int] = {}
    plans = {}
    index = []
    for f in rows:
        rule = effects.register_rule(f, f.group in FP_MEMORY, masks)
        control = effects.fp_control(f)
        scalar = str(effects.scalar_only(f)).lower()
        plan = f"effects::Plan{{rule:effects::Rule::{rule},control:{control},scalar:{scalar}}}"
        index.append(plans.setdefault(plan, len(plans)))
    return [
        f"pub(super) static INTEGER_READS:[&[u32];{len(masks)}]=[",
        *("&[" + ",".join(f"{n:#x}" for n in reads) + "]," for reads in masks),
        "];",
        "impl Code {",
        "pub(super) fn register_plan(self)->&'static effects::Plan{",
        f"static INDEX:[u16;{len(index)}]={index};",
        f"static PLANS:[effects::Plan;{len(plans)}]=[{','.join(plans)}];",
        "&PLANS[INDEX[self.0 as usize] as usize]}",
        "pub(super) fn register_rule(self)->effects::Rule{self.register_plan().rule}",
        "}",
    ]


def candidates(rows: list[Form], mnemonics: list[str]) -> list[str]:
    groups: defaultdict[tuple[str, bool], list[Form]] = defaultdict(list)
    for f in rows:
        for name in dict.fromkeys((f.mnemonic, f.spelling())):
            groups[name, f.encoding != "Arm"].append(f)

    aliases = []
    starts = [0]
    codes = []
    for name in mnemonics:
        if (name, False) not in groups and (name, True) not in groups:
            aliases.append(f"Self::{name}")
        for thumb in (False, True):
            forms = groups[name, thumb]
            forms.sort(key=lambda f: (f.encoding == "Wide", f.group.endswith("_nimm")))
            codes.extend(f"Code::{f.name}" for f in forms)
            starts.append(len(codes))
    return [
        "pub(super) fn alias_only(self)->bool{matches!(self,"
        + "|".join(aliases)
        + ")}",
        "pub(super) fn candidates(self,isa:Isa)->&'static [Code]{",
        f"static STARTS:[u16;{len(starts)}]={starts};",
        f"static CODES:[Code;{len(codes)}]=[{','.join(codes)}];",
        "let i=self.0 as usize*2+isa as usize;",
        "&CODES[STARTS[i] as usize..STARTS[i+1] as usize]}",
    ]


def generate(source: Path, registers: Path, output: Path) -> None:
    rows = list(forms(source))
    lines = ["use super::*;"]
    lines.extend(list_syntax(rows))
    vregs = [
        f"{kind}{i}" for kind, n in (("S", 32), ("D", 32), ("Q", 16)) for i in range(n)
    ]
    lines.append("impl VReg {")
    lines.extend(f"pub const {n}:Self=Self({i});" for i, n in enumerate(vregs))
    lines.append(
        f"pub fn all()->impl ExactSizeIterator<Item=Self>{{(0..{len(vregs)}).map(Self)}}"
    )
    lines.append(names.lookup(vregs, "Self(i as u8)"))
    lines.append(
        "pub const fn name(self)->&'static str {Self::spelling_at(self.0 as usize)} }"
    )
    lines.extend(system.generate(source, registers, rows))
    wires = []
    for pair in (False, True):
        (wire,) = {
            f.wire("cp15", *system.fields(pair)[1:])
            for f in rows
            if f.group in COPROCESSOR and ("Rt2" in f.fields) == pair
        }
        wires.append(wire)
    lines.append(f"pub(super) const CP_FIELDS:[operand::Wire;2]=[{','.join(wires)}];")
    lines.extend(layouts(rows))
    lines.extend(selectors(source, "Barrier", ("dmb", "dsb")))
    lines.extend(selectors(source, "BankedReg", ("mrs_br", "msr_br")))
    lines.append("impl Psr {")
    for mask in range(1, 16):
        letters = "".join(c for i, c in enumerate("FSXC") if mask & (8 >> i))
        for reg in ("CPSR", "SPSR"):
            lines.append(f"pub const {reg}_{letters}:Self=Self::{reg}.fields({mask});")
    lines.append("}")
    codes = [f.name for f in rows]
    reversed_ops = vector.comparisons(source, rows)
    complements = vector.complements(source)
    mnemonics = sorted(
        {n for f in rows for n in (f.mnemonic, f.spelling())}
        | reversed_ops.keys()
        | complements.keys()
        | {"VEXT_16", "VEXT_32", "VEXT_64"}
        | {"VPUSH", "VPOP"}
    )
    mnemonics.extend(
        n + s for n in ("LSL", "LSR", "ASR", "ROR", "RRX") for s in ("", "S")
    )
    for ty, labels in (("Code", codes), ("Mnemonic", mnemonics)):
        lines.append(f"impl {ty}{{")
        if ty == "Mnemonic":
            lines.append(f"pub(super) const MAX_NAME:usize={max(map(len, labels))};")
        lines.extend(f"pub const {n}: Self = Self({i});" for i, n in enumerate(labels))
        lines.append(
            f"pub fn all() -> impl ExactSizeIterator<Item=Self> {{ (0..{len(labels)}).map(Self) }}"
        )
        spellings = (
            [n.replace("_", ".") for n in labels] if ty == "Mnemonic" else labels
        )
        lines.append(names.lookup(spellings, "Self(i)", uppercase=ty == "Code"))
        lines.append(
            "pub const fn name(self)->&'static str {Self::spelling_at(self.0 as usize)} }"
        )
    flags = [effects.flags(f) for f in rows]
    constraints = [f.execution_constraint() or "false" for f in rows]
    steps = [f.transform() for f in rows]
    # Transform zero leaves the word intact. The next IDs also index the PC-relative rules.
    transforms: dict[tuple[str, str | None], int] = {("", None): 0}
    for step in steps:
        if step[1] is not None:
            transforms.setdefault(step, len(transforms))
    relatives = [rule for _, rule in transforms if rule is not None]
    lines.append(
        f"static RELATIVES:[Relative;{len(relatives)}]=[{','.join(relatives)}];"
    )
    lines.append(f"pub(super) static FORMS: [Form;{len(rows)}] = [")
    for f, rule, constraint, step in zip(rows, flags, constraints, steps, strict=True):
        transform = transforms.setdefault(step, len(transforms))
        lines.append(
            f"Form{{encoding:Encoding::{f.encoding},transform:{transform},value:{f.value | f.default:#x},mnemonic:Mnemonic::{f.mnemonic},predicate:Predicate::{f.predicate()},"
            f"has_flags:{str(rule != 'FlagEffects::default()').lower()},constrained_condition:{str(constraint != 'false').lower()}}},"
        )
    lines.append("];")
    lines.append(
        "pub(super) fn transform(inst:&mut Instruction,pc:u32,id:u8){let word=inst.fields;match id{"
    )
    for (body, relative), i in transforms.items():
        if relative is not None:
            body += (
                f"(inst.fields,inst.target)=RELATIVES[{i - 1}].extract(inst.fields,pc);"
            )
        if body:
            lines.append(f"{i}=>{{{body}}},")
    lines.append("_=>unreachable!(),}}")
    lines.extend(register_plans(rows))
    lines.append("impl Code {")
    lines.append(
        "pub(super) fn relative(self)->Option<&'static Relative>{RELATIVES.get(usize::from(self.form().transform.wrapping_sub(1)))}"
    )
    for method, selected in (
        ("copied_source", (f for f in rows if f.copied())),
        ("wide_suffix", (f for f in rows if f.wide_suffix)),
    ):
        variants = "|".join(f"Self::{f.name}" for f in selected)
        lines.append(f"pub(super) fn {method}(self)->bool{{matches!(self,{variants})}}")
    for sig, values, default in [
        ("reserved(self)->u32", [str(f.should) for f in rows], "0"),
        ("zero_sign(self,word:u32)->u32", [f.zero_sign() for f in rows], "0"),
        (
            "binding(self)->Binding",
            ["Binding::" + f.binding() for f in rows],
            "Binding::Direct",
        ),
        (
            "expansion(self)->Option<Expansion>",
            [f"Some({e})" if (e := f.expansion()) else "None" for f in rows],
            "None",
        ),
        (
            "cumulative_saturation(self,inst:&Instruction)->bool",
            [effects.saturation(f) for f in rows],
            "false",
        ),
        (
            "transfer(self,inst:&Instruction)->Option<effects::Transfer>",
            [effects.transfer(f) for f in rows],
            "None",
        ),
        (
            "flag_effects(self,inst:&Instruction)->FlagEffects",
            flags,
            "FlagEffects::default()",
        ),
        (
            "shift_count(self,word:u32)->Option<Register>",
            [effects.shift_count(f) for f in rows],
            "None",
        ),
        (
            "uses_carry(self,inst:&Instruction)->bool",
            [f.uses_carry() for f in rows],
            "false",
        ),
        (
            "outside(self)->Mnemonic",
            [
                "Mnemonic::" + f.spelling()
                if f.mnemonic != f.spelling()
                else "self.mnemonic()"
                for f in rows
            ],
            "self.mnemonic()",
        ),
        (
            "execution_constraint(self,inst:&Instruction)->bool",
            constraints,
            "false",
        ),
        (
            "constrained(self,inst:&Instruction)->bool",
            [f.constraints() or "false" for f in rows],
            "false",
        ),
    ]:
        groups = defaultdict(list)
        for f, expr in zip(rows, values, strict=True):
            if expr != default:
                groups[expr].append(f"Self::{f.name}")
        lines.append(f"pub(super) fn {sig}{{match self{{")
        lines.extend("|".join(keys) + f"=>{value}," for value, keys in groups.items())
        lines.append("_=>" + default + "}}")
    lines.append("}")
    lines.append(
        "impl Mnemonic { pub(super) fn reversed_comparison(self)->Option<Self>{match self {"
    )
    lines.extend(
        f"Self::{alias} => Some(Self::{base}),"
        for alias, base in sorted(reversed_ops.items())
    )
    lines.append("_=>None}}")
    lines.extend(vector.shift_aliases(source, mnemonics))
    lines.append("pub(super) fn complement(self)->Option<(Self,u32)>{match self {")
    lines.extend(
        f"Self::{alias}=>Some((Self::{base},{width})),"
        for alias, (base, width) in sorted(complements.items())
    )
    lines.append("_=>None}}")
    addresses = sorted(
        {f.mnemonic for f in rows if f.slots()[-1:] == [Slot("Address")]}
    )
    lines.append(
        '#[cfg(feature="alloc")] pub(super) fn takes_target(self)->bool{matches!(self,'
        + "|".join(f"Self::{key}" for key in addresses)
        + ")}"
    )
    lines.extend(candidates(rows, mnemonics))
    lines.append("}")
    lines.append(
        "pub(super) fn identify(encoding:Encoding,word:u32)->Option<Code>{match encoding{"
    )
    for kind in ("Arm", "Narrow", "Wide"):
        lines.append(f"Encoding::{kind}=>{{")
        group = [f for f in rows if f.encoding == kind]
        if kind == "Arm":
            # The unconditional encoding space reuses the conditional opcodes.
            cond = 0xF000_0000
            unconditional = []
            conditional = []
            for f in group:
                if f.value & cond == cond:
                    unconditional.append(f)
                else:
                    assert (cond, cond) in f.excluded or f.value & cond != f.mask & cond
                    conditional.append(
                        replace(
                            f, excluded=[x for x in f.excluded if x != (cond, cond)]
                        )
                    )
            lines.append("if word >> 28 == 15 {")
            lines.extend(identify(unconditional, cond))
            lines.append("} else {")
            lines.extend(identify(conditional))
            lines.append("}")
        else:
            lines.extend(identify(group))
        lines.append("}")
    lines.append("}}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "mod.rs").write_text("\n".join(lines) + "\n")
