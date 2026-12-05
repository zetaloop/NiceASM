import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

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
    relative: Relative
    operands: tuple[str, ...]
    branch: bool


def text(element: ET.Element) -> str:
    return "".join(element.itertext())


def diagram(boxes: list[ET.Element]) -> tuple[int, int, dict[str, Span]]:
    mask = value = 0
    fields: dict[str, Span] = {}
    for box in boxes:
        width = int(box.get("width", "1"))
        start = int(box.attrib["hibit"]) + 1 - width
        if name := box.get("name"):
            fields[name] = start, width
        bits = "".join(
            c.text or "x" * int(c.get("colspan", "1")) for c in box.findall("c")
        )
        assert len(bits) == width
        fixed = int("".join("0" if bit == "x" else "1" for bit in bits), 2) << start
        ones = int(bits.replace("x", "0"), 2) << start
        assert not (value ^ ones) & mask & fixed
        mask |= fixed
        value |= ones
    return mask, value, fields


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


def operands(symbols: list[tuple[str, Wire]]) -> tuple[str, ...]:
    result = []
    tokens = iter(symbols)
    for name, parts in tokens:
        match name:
            case "<label>":
                slot = "Address"
            case "<cond>":
                slot = f"Condition({wire(parts)})"
            case "<imm>":
                slot = f"Immediate({wire(parts)})"
            case "<R>":
                number, field = next(tokens)
                assert number == "<t>"
                slot = f"BitRegister({field[0][0]}, {parts[0][0]})"
            case "<prfop>":
                numeric = next(tokens)
                assert numeric == ("<imm5>", parts)
                slot = f"Prefetch({wire(parts)})"
            case _ if re.fullmatch(r"<[WXSDQ][tdmn]>", name):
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
    for filename in sorted(
        {r.attrib["iformfile"] for r in index.iterfind(".//tr[@iformfile]")}
    ):
        root = ET.parse(source / filename).getroot()
        execute = "\n".join(text(s) for s in root.findall("ps_section/ps/pstext"))
        for cls in root.findall("classes/iclass"):
            decode = "\n".join(text(s) for s in cls.findall("ps_section/ps/pstext"))
            for enc in cls.findall("encoding"):
                syntax = enc.findall("asmtemplate/a")
                if not any(a.text == "<label>" for a in syntax):
                    continue
                name = enc.attrib["name"]
                definitions = {
                    e.findtext("symbol"): tuple(re.findall(r"\w+", field))
                    for e in root.findall("explanations/explanation")
                    if name in e.get("enclist", "").split(", ")
                    for node in e
                    if (field := node.get("encodedin"))
                }
                mask, value, fields = diagram(
                    cls.findall("regdiagram/box") + enc.findall("box")
                )
                target, branch = relative(
                    decode, execute, definitions["<label>"], fields
                )
                mnemonic = enc.find("docvars/docvar[@key='mnemonic']")
                assert mnemonic is not None
                symbols = [
                    (text(a), tuple(fields[f] for f in definitions[text(a)]))
                    for a in syntax
                ]
                variable = 0
                for _, parts in symbols:
                    for start, width in parts:
                        variable |= ((1 << width) - 1) << start
                if variable != 0xFFFF_FFFF ^ mask:
                    raise ValueError(f"operand fields do not cover {name}")
                result.append(
                    Form(
                        name.upper(),
                        mnemonic.attrib["value"],
                        mask,
                        value,
                        target,
                        operands(symbols),
                        branch,
                    )
                )
    return sorted(result, key=lambda f: f.name)


def generate(source: Path, output: Path) -> None:
    rows = forms(source)
    targets = list(dict.fromkeys(f.relative for f in rows))
    names = sorted({f.mnemonic for f in rows})
    masks: defaultdict[int, list[Form]] = defaultdict(list)
    for index, form in enumerate(rows):
        if any(
            not (old.value ^ form.value) & old.mask & form.mask for old in rows[:index]
        ):
            raise ValueError(f"overlapping encoding {form.name}")
        masks[form.mask].append(form)
    assert rows
    lines = [
        "use super::{Code, Form, Mnemonic, Register, RegisterClass, Relative, Slot};"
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
    for cls in "WXSDQ":
        for i in range(32):
            name = f"{cls}ZR" if i == 31 and cls in "WX" else f"{cls}{i}"
            lines.append(
                f"pub const {name}: Self = Self {{ class: RegisterClass::{cls}, number: {i} }};"
            )
    lines.append("}")
    lines.append(f"pub(super) static FORMS: [Form; {len(rows)}] = [")
    for f in rows:
        args = ", ".join(f.operands)
        lines.append(
            f"Form {{ value: {f.value:#010x}, mnemonic: Mnemonic::{f.mnemonic}, "
            f"relative: {targets.index(f.relative)}, operands: &[{args}], branch: {str(f.branch).lower()} }},"
        )
    lines.append("];")
    lines.append(f"pub(super) static RELATIVE: [Relative; {len(targets)}] = [")
    for r in targets:
        lines.append(
            f"Relative {{ wire: {wire(r.wire)}, width: {sum(w for _, w in r.wire)}, shift: {r.shift}, "
            f"signed: {str(r.signed).lower()}, subtract: {str(r.subtract).lower()}, base_mask: {(1 << r.align) - 1} }},"
        )
    lines.append("];")
    lines.append("pub(super) fn identify(word: u32) -> Option<Code> {")
    for mask, entries in masks.items():
        lines.append(f"match word & {mask:#010x} {{")
        for f in entries:
            lines.append(f"{f.value:#010x} => return Some(Code::{f.name}),")
        lines.append("_ => {} }")
    lines.append("None }")
    output.mkdir(parents=True, exist_ok=True)
    (output / "mod.rs").write_text("\n".join(lines) + "\n")
    (output / "notice.xml").write_bytes((source / "notice.xml").read_bytes())
