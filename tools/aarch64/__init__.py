import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from ..arm.decode import remaining
from ..arm.slot import Slot
from ..arm.system import register_fields, sync_fields
from ..names import lookup as lookup_names
from . import alias, effects, memory, registers, requirements, selector, system, vector
from . import format as formatter
from .decode import Patterns, identify
from .forms import Form, forms, text
from .vector import wire


def generate(source: Path, register_source: Path, output: Path) -> None:
    index = ET.parse(source / "encodingindex.xml").getroot()
    vectors = vector.Tables()
    shared = ET.parse(source / "shared_pseudocode.xml").getroot()
    constants = {
        name: val
        for section in shared.iter("pstext")
        for name, val in re.findall(
            r"\bconstant\s+(\w+)\s*:[^=;]+=\s*(\d+);", text(section)
        )
    }
    rows = forms(source, index, vectors, shared, constants)
    targets = list(dict.fromkeys(f.relative for f in rows if f.relative is not None))
    # Bare registers use shifted-register forms; MOV constants try a halfword before a mask.
    ordered = sorted(
        rows,
        key=lambda f: (
            f.group not in {"log_shift", "addsub_shift"},
            f.logical is not None,
            f.mnemonic == "MOVN",
        ),
    )
    aliases = [a for f in ordered for a in f.aliases]
    upper_names = {
        n
        for f in rows
        if f.upper
        for n in (f.mnemonic, *(a.mnemonic for a in f.aliases))
    }
    names = sorted(
        {f.mnemonic for f in rows}
        | {a.mnemonic for a in aliases}
        | {n + "2" for n in upper_names}
    )
    assert all(names[names.index(n) + 1] == n + "2" for n in upper_names)
    masks: defaultdict[int, list[tuple[int, Form]]] = defaultdict(list)
    classes: Patterns = defaultdict(list)
    for form in rows:
        if form.catch_all:
            classes[form.group].append((form.mask, form.value, form.name))
            continue
        patterns = remaining(form.mask, form.value, form.excluded)
        assert patterns, form.name
        for mask, value in patterns:
            for held, group in masks.items():
                if any(not (v ^ value) & mask & held for v, _ in group):
                    raise ValueError(f"overlapping encoding {form.name}")
            masks[mask].append((value, form))
    assert rows
    lines = [
        "pub(super) mod registers;",
        "pub(super) mod requirements;",
        "pub(super) mod system;",
        "use super::{AddressForm, Code, Form, Mnemonic, ModifierKind, Register, RegisterClass, RegisterForm, Relative, Slot, Writeback, memory};",
    ]
    lines.extend(selector.constants([f.selector for f in rows if f.selector]))
    lines.extend(vectors.emit())
    for kind, items in (("Code", [f.name for f in rows]), ("Mnemonic", names)):
        lines.append(f"impl {kind} {{")
        for i, name in enumerate(items):
            lines.append(f"pub const {name}: Self = Self({i});")
        lines.append(
            f"pub fn all() -> impl ExactSizeIterator<Item=Self> {{ (0..{len(items)}).map(Self) }}"
        )
        lines.append(lookup_names(items, "Self(i)", uppercase=kind == "Code"))
        lines.append(
            "pub const fn name(self)->&'static str { Self::spelling_at(self.0 as usize) } }"
        )
    addressed = {f.mnemonic for f in rows if f.relative is not None}
    addressed.update(a.mnemonic for f in rows if f.relative for a in f.aliases)
    assert all(f.operands[-1] == Slot("Address") for f in rows if f.relative)
    lines.append(
        "impl Mnemonic {#[doc(hidden)] pub const fn takes_target(self)->bool {matches!(self,"
        + "|".join(f"Self::{n}" for n in sorted(addressed))
        + ")}}"
    )
    lines.append("impl Register {")
    register_names = {}
    for cls in (*"WXBHSDQVZP", "PN"):
        group = []
        for i in range(16 if cls in {"P", "PN"} else 32):
            name = f"{cls}ZR" if i == 31 and cls in "WX" else f"{cls}{i}"
            group.append(name)
            lines.append(
                f"pub const {name}: Self = Self {{ class: RegisterClass::{cls}, number: {i} }};"
            )
        if cls in "WX":
            group.append("WSP" if cls == "W" else "SP")
        register_names[cls] = group
    lines.append("}")
    lines.extend(formatter.spellings(register_names))
    layouts = {
        slots: i for i, slots in enumerate(dict.fromkeys(f.operands for f in rows))
    }
    width = 8 if len(layouts) <= 256 else 16
    lines.append("impl Code { pub(super) const fn slots(self) -> &'static [Slot] {")
    lines.append(
        f"const INDEX: [u{width}; {len(rows)}] = {[layouts[f.operands] for f in rows]};"
    )
    lines.append(f"static SLOTS: [&[Slot]; {len(layouts)}] = [")
    for slots in layouts:
        lines.append(f"&[{', '.join(map(str, slots))}],")
    lines.append("]; SLOTS[INDEX[self.0 as usize] as usize] } }")
    lines.append(f"pub(super) static FORMS: [Form; {len(rows)}] = [")
    for f in rows:
        lines.append(
            f"Form {{ value: {f.value | f.should[1]:#010x}, mask: {f.mask | f.should[0]:#010x}, "
            f"branch: {str(f.branch).lower()}, upper: {str(f.upper).lower()}, first: {f.first} }},"
        )
    lines.append("];")
    lines.append(f"pub(super) static RELATIVE: [Relative; {len(targets)}] = [")
    for r in targets:
        lines.append(
            f"Relative {{ wire: {wire(r.wire)}, width: {sum(w for _, w in r.wire)}, shift: {r.shift}, "
            f"signed: {str(r.signed).lower()}, subtract: {str(r.subtract).lower()}, base_mask: {(1 << r.align) - 1} }},"
        )
    lines.append("];")
    lines.append(
        "impl Code { pub(super) fn relative(self) -> Option<&'static Relative> {"
    )
    indices = [
        targets.index(f.relative) if f.relative is not None else len(targets)
        for f in rows
    ]
    lines.append(f"const INDEX: [u8; {len(rows)}] = {indices};")
    lines.append("RELATIVE.get(INDEX[self.0 as usize] as usize) } }")
    conditions: defaultdict[Slot, list[str]] = defaultdict(list)
    for f in rows:
        for slot in f.operands:
            if slot.kind == "Condition":
                conditions[slot].append(f.name)
    lines.append(
        "impl Code {pub(super) fn condition(self, inst:&Instruction)->Option<super::Condition>{let operand=match self {"
    )
    lines.extend(
        " | ".join(f"Self::{name}" for name in codes) + f"=>{slot}.read(inst),"
        for slot, codes in conditions.items()
    )
    lines.append(
        "_=>return None,};let Operand::Condition(c)=operand else {unreachable!()};Some(c)}}"
    )
    page_fields: defaultdict[Slot, list[str]] = defaultdict(list)
    for f in rows:
        if f.group == "ldst_pos" or (f.group == "addsub_imm" and f.mnemonic == "ADD"):
            page_fields[f.operands[-1]].append(f.name)
    lines.append(
        '#[cfg(feature="alloc")] impl Code { pub(super) fn page_field(self)->Option<(u8,u8,u32)>{ match self {'
    )
    lines.extend(
        " | ".join(f"Self::{name}" for name in names)
        + f" => Some(const {{{slot}.page_field()}}),"
        for slot, names in page_fields.items()
    )
    lines.append("_=>None, } } }")
    expansions: defaultdict[str, list[str]] = defaultdict(list)
    for f in rows:
        if f.expansion:
            expansions[f.expansion].append(f.name)
    lines.append(
        '#[cfg(feature="alloc")] impl Code {pub(super) fn expansion(self, word:u32)->Option<super::block::Long>{use super::block::Long;Some(match self {'
    )
    lines.extend(
        " | ".join(f"Self::{name}" for name in codes) + f"=>{expr},"
        for expr, codes in expansions.items()
    )
    lines.append("_=>return None,})}}")
    for mask, entries in masks.items():
        for value, form in entries:
            classes[form.group].append((mask, value, form.name))
    canonical = {}
    original = []
    for f in rows:
        if Slot("Pstate") in f.operands:
            canonical[f.name] = "{ super::PstateField::read(word)?; word }"
        constrained, ones = f.should
        if not (f.ignored or constrained or f.logical is not None or f.unused_index):
            continue
        value = "word"
        if mask := f.ignored | constrained:
            value += f" & !{mask:#x}"
        rotation = "0"
        if f.logical is not None:
            field = f"super::immediate::unused_rotation(bits, {f.logical})"
            rotation = f"{field}.unwrap()"
            value += f" & !super::immediate::unused_rotation(word, {f.logical})?"
        index_masks = ["0", "0"]
        if f.unused_index:
            expr, high = f.unused_index
            index_masks[int(high)] = expr
            value += f" & !({expr.replace('bits', 'word')})"
        if ones:
            value += f" | {ones:#x}"
        canonical[f.name] = value
        # An edit may inherit bits only within the same role and should-be polarity.
        original.append(
            (
                f,
                f"[{f.ignored:#x}, {rotation}, {constrained & ~ones:#x}, {ones:#x},{','.join(index_masks)}]",
            )
        )
    overlays = {f.group for f in rows if f.catch_all}
    lines.extend(identify(index, classes, canonical, overlays))
    for name, ty, default, entries in (
        (
            "accepts",
            "bool",
            "true",
            [
                (
                    f,
                    " && ".join(
                        f"(bits & {mask:#x}) != {value:#x}"
                        for mask, value in f.excluded
                    ),
                )
                for f in rows
                if f.excluded
            ]
            + [
                (f, f"matches!(id_{f.group}(bits),Some((c,_)) if c.0 == code.0)")
                for f in rows
                if f.catch_all
            ],
        ),
        ("original_bits", "[u32; 6]", "[0; 6]", original),
        (
            "deviates",
            "bool",
            "false",
            [
                (f, f"bits & {f.should[0]:#x} != {f.should[1]:#x}")
                for f in rows
                if f.should[0]
            ],
        ),
        (
            "unpredictable",
            "bool",
            "false",
            [(f, f.unpredictable) for f in rows if f.unpredictable],
        ),
    ):
        groups: defaultdict[str, list[str]] = defaultdict(list)
        for f, expression in entries:
            groups[expression].append(f"Code::{f.name}")
        qualifier = "const " if name == "accepts" else ""
        lines.append(
            f"pub(super) {qualifier}fn {name}(code: Code, bits: u32) -> {ty} {{ match code {{"
        )
        for expr, codes in groups.items():
            lines.append(f"{' | '.join(codes)} => {expr},")
        lines.append(f"_ => {default}, }} }}")
    lines.extend(alias.emit(rows, ordered, names, vectors, index))
    lines.extend(effects.emit(rows))
    lines.extend(registers.stack(rows))
    lines.extend(formatter.generate(rows))
    output.mkdir(parents=True, exist_ok=True)
    sysregs = system.generate(register_source, source, output / "system.rs")
    lines.extend(sync_fields(sysregs.descriptions))
    lines.extend(memory.transfers(rows, sysregs))
    requirements.generate(rows, sysregs, source, output / "requirements.rs")
    nep = register_fields(sysregs.descriptions, "FPCR")["NEP"]
    lines.append(f"pub(super) const NEP:u32={nep.bit_length() - 1};")
    registers.emit(
        rows, int(constants["MAX_PL"]), output / "registers.rs", sysregs, shared
    )
    (output / "mod.rs").write_text("\n".join(lines) + "\n")
    (output / "notice.xml").write_bytes((source / "notice.xml").read_bytes())
