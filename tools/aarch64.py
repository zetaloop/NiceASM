import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from . import aarch64_alias
from . import aarch64_memory as memory

type Span = tuple[int, int]
type Wire = tuple[Span, ...]


@dataclass(frozen=True)
class Relative:
    wire: Wire
    shift: int
    signed: bool
    subtract: bool
    align: int


@dataclass(frozen=True)
class Form:
    name: str
    mnemonic: str
    mask: int
    value: int
    relative: Relative | None
    operands: tuple[str, ...]
    branch: bool
    excluded: tuple[tuple[int, int], ...] = ()
    ignored: int = 0
    unpredictable: str = ""
    aliases: tuple[aarch64_alias.Alias, ...] = ()
    should: tuple[int, int] = (0, 0)
    logical: int | None = None


def text(element: ET.Element) -> str:
    return "".join(element.itertext())


def diagram(
    boxes: list[ET.Element],
) -> tuple[int, int, dict[str, Span], tuple[int, int]]:
    mask = value = should = default = 0
    fields: dict[str, Span] = {}
    for box in boxes:
        width = int(box.get("width", "1"))
        start = int(box.attrib["hibit"]) + 1 - width
        if name := box.get("name"):
            fields[name] = start, width
        bits = "".join(
            c.text or "x" * int(c.get("colspan", "1")) for c in box.findall("c")
        )
        if bits.startswith("!= ") or set(bits) <= {"N", "Z"}:
            # The encoding index supplies the complete negated field comparison.
            continue
        cells = re.findall(r"\([01]\)|[x01]", bits)
        assert len(cells) == width and "".join(cells) == bits
        should |= (
            int("".join("1" if c.startswith("(") else "0" for c in cells), 2) << start
        )
        default |= int("".join("1" if c == "(1)" else "0" for c in cells), 2) << start
        bits = "".join(c if len(c) == 1 else "x" for c in cells)
        fixed = int("".join("0" if bit == "x" else "1" for bit in bits), 2) << start
        ones = int(bits.replace("x", "0"), 2) << start
        assert not (value ^ ones) & mask & fixed
        mask |= fixed
        value |= ones
    return mask, value, fields, (should & ~mask, default & ~mask)


def wire(parts: Wire) -> str:
    return "&[" + ", ".join(f"({start}, {width})" for start, width in parts) + "]"


def relative(
    decode: str, execute: str, names: tuple[str, ...], fields: dict[str, Span]
) -> tuple[Relative, bool]:
    declaration = re.compile(r"\blet\s+(\w+)\s*:[^=;]+=\s*([^;]+);")
    bases = {"PC64()": 0}
    for var, expr in declaration.findall(execute):
        if page := re.fullmatch(
            r"PC64\(\)\[(\d+):(\d+)\]::Zeros\{(\d+)\}", "".join(expr.split())
        ):
            top, start, zeros = map(int, page.groups())
            if top == 63 and start == zeros:
                bases[var] = zeros
    for var, expr in declaration.findall(decode):
        extended = re.fullmatch(
            r"(SignExtend|ZeroExtend)\{(?:\d+)?\}\((.+)\)", "".join(expr.split())
        )
        if extended is None:
            continue
        parts = extended[2].split("::")
        shift = 0
        if zero := re.fullmatch(r"Zeros\{(\d+)\}|'(0+)'", parts[-1]):
            shift = int(zero[1]) if zero[1] else len(zero[2])
            parts.pop()
        if tuple(parts) != names:
            continue
        for base, align in bases.items():
            address = rf"{re.escape(base)}\s*([+-])\s*{var}\b"
            if use := re.search(address, execute):
                branch = re.search(r"\bBranchTo\{\d+\}\(\s*" + address, execute)
                return Relative(
                    tuple(fields[n] for n in names),
                    shift,
                    extended[1] == "SignExtend",
                    use[1] == "-",
                    align,
                ), branch is not None
    raise ValueError(f"no PC-relative transform for {names}")


def operands(
    symbols: list[tuple[str, Wire]], scales: dict[Wire, int] | None = None
) -> tuple[str, ...]:
    result = []
    tokens = iter(symbols)
    for name, parts in tokens:
        match name:
            case "<label>":
                slot = "Address"
            case "<cond>":
                slot = f"Condition({wire(parts)})"
            case "<imm>" | "<immr>" | "<imms>" | "<lsb>" | "<uimm6>" | "<uimm4>":
                if scales and parts in scales:
                    slot = f"Scaled({wire(parts)}, {scales[parts]})"
                else:
                    slot = f"Immediate({wire(parts)})"
            case "<R>":
                number, field = next(tokens)
                assert number == "<t>"
                slot = f"BitRegister({field[0][0]}, {parts[0][0]})"
            case "<prfop>":
                numeric = next(tokens)
                assert numeric == ("<imm5>", parts)
                slot = f"Prefetch({wire(parts)})"
            case _ if re.fullmatch(r"<[WX][dn]\|W?SP>", name):
                ((start, width),) = parts
                assert width == 5
                slot = f"StackRegister(RegisterClass::{name[1]}, {start})"
            case _ if re.fullmatch(r"<[WXBHSDQ][tdmn]\d?>", name):
                ((start, width),) = parts
                assert width == 5
                slot = f"Register(RegisterClass::{name[1]}, {start})"
            case _:
                raise ValueError(f"unknown operand {name}")
        result.append("Slot::" + slot)
    return tuple(result)


def forms(source: Path) -> list[Form]:
    result = []
    index = ET.parse(source / "encodingindex.xml")
    selected = {}
    for group in index.iterfind("iclass_sect"):
        kind = group.attrib["id"]
        if kind in memory.CLASSES or kind in {
            "bitfield",
            "extract",
            "addsub_immtags",
            "addsub_imm",
            "movewide",
            "minmax_imm",
            "log_imm",
        }:
            columns = [
                text(x)
                for x in group.findall(
                    "instructiontable/thead/tr/th[@class='bitfields']"
                )
            ]
            selected.update(
                (row.attrib["encname"], (kind, row, columns))
                for row in group.iterfind(".//tr[@iformfile]")
            )
    constants = {
        name: val
        for section in ET.parse(source / "shared_pseudocode.xml").iter("pstext")
        for name, val in re.findall(
            r"\bconstant\s+(\w+)\s*:[^=;]+=\s*(\d+);", text(section)
        )
    }
    for filename in sorted(
        {r.attrib["iformfile"] for r in index.iterfind(".//tr[@iformfile]")}
    ):
        root = ET.parse(source / filename).getroot()
        execute = "\n".join(text(s) for s in root.findall("ps_section/ps/pstext"))
        post = "\n".join(
            text(s) for s in root.findall("ps_section/ps/pstext[@section='Postdecode']")
        )
        for cls in root.findall("classes/iclass"):
            decode = "\n".join(text(s) for s in cls.findall("ps_section/ps/pstext"))
            for enc in cls.findall("encoding"):
                syntax = enc.findall("asmtemplate/a")
                name = enc.attrib["name"]
                entry = selected.get(name)
                if entry is None and not any(a.text == "<label>" for a in syntax):
                    continue
                definitions = {
                    e.findtext("symbol"): tuple(re.findall(r"\w+", field))
                    for e in root.findall("explanations/explanation")
                    if name in e.get("enclist", "").split(", ")
                    for node in e
                    if (field := node.get("encodedin"))
                }
                mask, value, fields, should = diagram(
                    cls.findall("regdiagram/box") + enc.findall("box")
                )
                mnemonic = enc.find("docvars/docvar[@key='mnemonic']")
                assert mnemonic is not None
                symbols = [
                    (text(a), tuple(fields[f] for f in definitions[text(a)]))
                    for a in syntax
                ]
                excluded = ()
                ignored = 0
                logical = None
                constraint = ""
                if entry is not None:
                    _, row, columns = entry
                    extra, ones, excluded = memory.selection(
                        row, columns, fields, decode
                    )
                    assert not (value ^ ones) & mask & extra
                    mask |= extra
                    value |= ones
                if entry is not None and entry[0] in memory.CLASSES:
                    body = decode + "\n" + post
                    names = constants | memory.declarations(body)
                    form, redundant = memory.addressing(fields, names, mask, value)
                    if redundant:
                        ignored = 1 << redundant[0]
                    constraint = memory.constraints(body, names, fields)
                    base = next(
                        i
                        for i, (symbol, _) in enumerate(symbols)
                        if symbol == "<Xn|SP>"
                    )
                    separate = symbols[:base]
                    if separate[0][0] == "<rprfop>":
                        ids = tuple(
                            memory.span(ref, fields)
                            for ref in names["operation"].split("::")
                        )
                        separate = [("<prfop>", ids), ("<imm5>", ids), *separate[2:]]
                    slots = (*operands(separate), f"Slot::Memory({form})")
                    target, branch = None, False
                elif entry is not None and entry[0] == "addsub_immtags":
                    field, scale = re.findall(
                        r"\bLSL\(ZeroExtend\{\d+\}\((\w+)\),\s*(\w+)\)", decode
                    )[0]
                    slots = operands(symbols, {(fields[field],): int(constants[scale])})
                    target, branch = None, False
                elif entry is not None and entry[0] in {"addsub_imm", "movewide"}:
                    assert tuple(s for s, _ in symbols[-2:]) == ("<imm>", "<shift>")
                    ((start, width),) = symbols[-2][1]
                    ((select, count),) = symbols[-1][1]
                    names = memory.declarations(decode)
                    if match := re.fullmatch(
                        r"if (\w+) == '0' then Zeros\{(\d+)\}::(\w+) else \3::Zeros\{\2\}",
                        names["imm"],
                    ):
                        step, infer = int(match[2]), True
                        assert fields[match[1]] == (select, count)
                    else:
                        pos = re.fullmatch(r"UInt\((\w+)\) << (\d+)", names["pos"])
                        assert pos and fields[pos[1]] == (select, count)
                        step, infer = 1 << int(pos[2]), False
                    slot = f"Slot::Shifted {{ start: {start}, width: {width}, select: {select}, count: {count}, step: {step}, infer: {str(infer).lower()} }}"
                    slots = (*operands(symbols[:-2]), slot)
                    target, branch = None, False
                elif entry is not None and entry[0] == "log_imm":
                    (n,) = re.findall(
                        r"DecodeBitMasks\{\w+\}\((\w+),\s*\w+,\s*\w+,\s*TRUE\)", decode
                    )
                    logical, size = fields["imms"]
                    assert (
                        size == 6
                        and fields["immr"] == (logical + 6, 6)
                        and fields[n] == (logical + 12, 1)
                    )
                    symbols[-1] = (symbols[-1][0], (fields[n], *symbols[-1][1]))
                    width = 32 << ((value >> fields["sf"][0]) & 1)
                    slots = (
                        *operands(symbols[:-1]),
                        f"Slot::Logical({logical}, {width})",
                    )
                    target, branch = None, False
                elif entry is not None and entry[0] == "minmax_imm":
                    ((start, width),) = symbols[-1][1]
                    (sign,) = re.findall(
                        r"\bimm\s*:\s*integer\s*=\s*([SU])Int\(\w+\)", decode
                    )
                    slot = (
                        f"Slot::Signed({start}, {width})"
                        if sign == "S"
                        else f"Slot::Immediate({wire(symbols[-1][1])})"
                    )
                    slots = (*operands(symbols[:-1]), slot)
                    target, branch = None, False
                elif entry is not None:
                    size = 32 << ((value >> fields["sf"][0]) & 1)
                    for key in ("immr", "imms"):
                        if key in fields:
                            start, width = fields[key]
                            mask |= (((1 << width) - 1) & ~(size - 1)) << start
                    slots = operands(symbols)
                    target, branch = None, False
                else:
                    slots = operands(symbols)
                    target, branch = relative(
                        decode, execute, definitions["<label>"], fields
                    )
                variable = 0
                for _, parts in symbols:
                    for start, width in parts:
                        variable |= ((1 << width) - 1) << start
                if variable | mask | should[0] != 0xFFFF_FFFF:
                    raise ValueError(f"operand fields do not cover {name}")
                result.append(
                    Form(
                        name.upper(),
                        mnemonic.attrib["value"],
                        mask,
                        value,
                        target,
                        slots,
                        branch,
                        excluded,
                        ignored,
                        constraint,
                        aarch64_alias.aliases(
                            source, root, enc, fields, mask, value, execute
                        ),
                        should,
                        logical,
                    )
                )
    return sorted(result, key=lambda f: f.name)


def generate(source: Path, output: Path) -> None:
    rows = forms(source)
    targets = list(dict.fromkeys(f.relative for f in rows if f.relative is not None))
    # A MOV constant uses a literal halfword, an inverted halfword, or a logical mask.
    aliases = [
        a
        for f in sorted(
            rows, key=lambda f: (f.logical is not None, f.mnemonic == "MOVN")
        )
        for a in f.aliases
    ]
    names = sorted({f.mnemonic for f in rows} | {a.mnemonic for a in aliases})
    masks: defaultdict[int, list[tuple[int, Form]]] = defaultdict(list)
    for form in rows:
        patterns = [(form.mask, form.value)]
        for bits, ones in form.excluded:
            split = []
            for mask, value in patterns:
                if (ones ^ value) & bits & mask:
                    split.append((mask, value))
                    continue
                free = bits & ~mask
                while free:
                    bit = 1 << (free.bit_length() - 1)
                    mask |= bit
                    free ^= bit
                    value |= ones & bit
                    split.append((mask, value ^ bit))
            patterns = split
        assert patterns, form.name
        for mask, value in patterns:
            for held, group in masks.items():
                if any(not (v ^ value) & mask & held for v, _ in group):
                    raise ValueError(f"overlapping encoding {form.name}")
            masks[mask].append((value, form))
    assert rows
    lines = [
        "use super::{AddressForm, Code, Form, Mnemonic, Register, RegisterClass, Relative, Slot, Writeback};"
    ]
    for kind, items in (("Code", [f.name for f in rows]), ("Mnemonic", names)):
        lines.append(f"impl {kind} {{")
        for i, name in enumerate(items):
            lines.append(f"pub const {name}: Self = Self({i});")
        lines.append(
            f"pub fn all() -> impl ExactSizeIterator<Item=Self> {{ (0..{len(items)}).map(Self) }}"
        )
        lines.append("pub const fn name(self) -> &'static str {")
        lines.append(
            f"const NAMES: [&str; {len(items)}] = ["
            + ",".join(f'"{n}"' for n in items)
            + "];"
        )
        lines.append("NAMES[self.0 as usize] } }")
    lines.append("impl Register {")
    for cls in "WXBHSDQ":
        for i in range(32):
            name = f"{cls}ZR" if i == 31 and cls in "WX" else f"{cls}{i}"
            lines.append(
                f"pub const {name}: Self = Self {{ class: RegisterClass::{cls}, number: {i} }};"
            )
    lines.append("}")
    lines.append("impl Code { pub(super) const fn slots(self) -> &'static [Slot] {")
    lines.append(f"const SLOTS: [&[Slot]; {len(rows)}] = [")
    for f in rows:
        lines.append(f"&[{', '.join(f.operands)}],")
    lines.append("]; SLOTS[self.0 as usize] } }")
    lines.append(f"pub(super) static FORMS: [Form; {len(rows)}] = [")
    for f in rows:
        lines.append(
            f"Form {{ value: {f.value | f.should[1]:#010x}, mask: {f.mask | f.should[0]:#010x}, mnemonic: Mnemonic::{f.mnemonic}, "
            f"branch: {str(f.branch).lower()} }},"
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
    lines.append("pub(super) fn identify(word: u32) -> Option<Code> {")
    for mask, entries in masks.items():
        if len(entries) == 1:
            value, form = entries[0]
            lines.append(
                f"if word & {mask:#010x} == {value:#010x} {{ return Some(Code::{form.name}); }}"
            )
            continue
        lines.append(f"match word & {mask:#010x} {{")
        for value, f in entries:
            lines.append(f"{value:#010x} => return Some(Code::{f.name}),")
        lines.append("_ => {} }")
    lines.append("None }")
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
            ],
        ),
        (
            "semantic_bits",
            "Option<u32>",
            "Some(bits)",
            [
                (
                    f,
                    f"Some(bits & !{f.ignored | f.should[0]:#x}"
                    + (f" | {f.should[1]:#x}" if f.should[1] else "")
                    + ")",
                )
                for f in rows
                if f.ignored or f.should[0]
            ]
            + [
                (f, f"super::immediate::canonical(bits, {f.logical})")
                for f in rows
                if f.logical is not None
            ],
        ),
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
        lines.append(
            f"pub(super) fn {name}(code: Code, bits: u32) -> {ty} {{ match code {{"
        )
        for expr, codes in groups.items():
            lines.append(f"{' | '.join(codes)} => {expr},")
        lines.append(f"_ => {default}, }} }}")
    lines.extend(aarch64_alias.emit(aliases, [(f.mnemonic, f.name) for f in rows]))
    output.mkdir(parents=True, exist_ok=True)
    (output / "mod.rs").write_text("\n".join(lines) + "\n")
    (output / "notice.xml").write_bytes((source / "notice.xml").read_bytes())
