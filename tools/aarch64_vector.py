import re
from xml.etree import ElementTree as ET

from .aarch64_decode import pattern
from .aarch64_memory import Spans, constant, declarations, span

type Wire = tuple[tuple[int, int], ...]


def wire(parts: Wire) -> str:
    return "&[" + ", ".join(f"({start}, {width})" for start, width in parts) + "]"


def arrangement(name: str) -> str:
    m = re.fullmatch(r"(\d*)([BHSDQ])", name)
    assert m is not None, name
    return f"Some(super::Arrangement::{m[2]}{m[1]})"


def index(definition: ET.Element, fields: Spans) -> Wire:
    extents = []
    for row in definition.findall(".//tbody/row"):
        expr = row.findtext("entry[@class='symbol']", "")
        if expr != "RESERVED":
            m = re.fullmatch(r"UInt\(([\w\[\]:]+)\)", expr)
            assert m, expr
            extents.append(span(m[1], fields))
    start, width = max(extents, key=lambda s: s[1])
    assert all(s == start for s, _ in extents)
    return ((start, width),)


def vector(
    operand: str,
    fields: Spans,
    definitions: dict[str, ET.Element],
    decode: str,
    fixed: int,
    bits: int,
) -> tuple[str, list[tuple[int, int]]]:
    count = 0
    if operand.startswith("{"):
        registers = [
            part.strip()
            for part in operand.removeprefix("{").removesuffix("}").split(",")
        ]
        count = len(registers)
        operand = registers[0]
        first, suffix = operand.split(".")
        field = definitions[first].attrib["encodedin"]
        for i, other in enumerate(registers[1:], 1):
            name, shape = other.split(".")
            definition = definitions[name]
            assert shape == suffix and definition.attrib["encodedin"] == field
            assert f'encoded as "{field}" plus {i} modulo 32' in "".join(
                definition.itertext()
            )
    m = re.fullmatch(
        r"(<V[a-z]\d?>)(?:\.(<\w+>|\d*[BHSDQ]))?(?:\[(\d+|<\w+>)\])?", operand
    )
    if not m:
        raise ValueError(f"unsupported vector operand {operand}")
    symbol, shape, lane = m.groups()
    reg, width = span(definitions[symbol].attrib["encodedin"], fields)
    assert width == 5
    exclusions = []
    shape_wire = "&[]"
    if shape in definitions:
        table = definitions[shape].find(".//tgroup")
        assert table is not None
        columns = tuple(
            span(t.text or "", fields)
            for t in table.findall("thead/row/entry[@class='bitfield']")
        )
        shape_wire = wire(columns)
        width = sum(n for _, n in columns)
        entries = [("None", 0)] * (1 << width)
        for row in table.findall("tbody/row"):
            key = ""
            mask = value = 0
            for (pos, width), cell in zip(
                columns, row.findall("entry[@class='bitfield']"), strict=True
            ):
                raw = cell.text or ""
                assert len(raw) == width
                part, n = pattern(raw, pos)
                key += raw
                mask |= part
                value |= n
            name = row.findtext("entry[@class='symbol']", "")
            if name == "RESERVED":
                exclusions.append((mask, value))
            else:
                care, match = pattern(key, 0)
                free = ((1 << len(key)) - 1) ^ care
                for i in range(match, match + free + 1):
                    if i & care == match:
                        entries[i] = arrangement(name), free
    else:
        entries = [(arrangement(shape) if shape else "None", 0)]
    if lane is None:
        selector = "None"
    elif lane.isdecimal():
        selector = f"Fixed({lane})"
    else:
        refs = definitions[lane].attrib["encodedin"].strip("() ")
        if shape is None:
            names = declarations(decode)
            source = re.fullmatch(
                r"if (\w+) == '([01]+)' then UInt\(([^)]+)\) else UInt\(([^)]+)\)",
                names["part"],
            )
            assert source
            match = constant(source[1], names, fields, fixed, bits) == int(source[2], 2)
            refs = source[3] if match else source[4]
        parts = tuple(span(part.strip(), fields) for part in refs.split("::"))
        selector = f"Field({wire(parts)})"
    rows = ", ".join(f"({v},{ignored})" for v, ignored in entries)
    form = f"&super::vector::VectorForm {{ register: {reg}, shape: {shape_wire}, arrangements: &[{rows}], lane: super::vector::Lane::{selector} }}"
    return (
        f"Slot::List({form}, {count})" if count else f"Slot::Vector({form})"
    ), exclusions


def shift(definition: ET.Element, fields: Spans, decode: str) -> str:
    parts = tuple(
        span(s.strip(), fields)
        for s in definition.attrib["encodedin"].strip("() ").split("::")
    )
    (high, nh), (start, nl) = parts
    assert high == start + nl
    width = nh + nl
    var = declarations(decode)
    source = re.sub(r"\s+", "", definition.attrib["encodedin"].strip("() "))
    expr = next(
        v.replace(" ", "") for k, v in var.items() if k in ("shift", "fracbits")
    )
    forward = expr == f"UInt({source})-esize"
    assert forward or expr in (f"(esize*2)-UInt({source})", f"(2*esize)-UInt({source})")
    return f"Slot::ElementShift {{start:{start},width:{width},right:{str(not forward).lower()} }}"


def numbers(definition: ET.Element, fields: Spans) -> tuple[str, list[tuple[int, int]]]:
    start, width = span(definition.attrib["encodedin"], fields)
    values = {}
    excluded = []
    for r in definition.findall(".//tbody/row"):
        bits = r.findtext("entry[@class='bitfield']", "")
        assert len(bits) == width
        value = r.findtext("entry[@class='symbol']", "")
        if value == "RESERVED":
            excluded.append(pattern(bits, start))
        else:
            values[int(bits, 2)] = int(value)
    assert sorted(values) == list(range(len(values)))
    return (
        f"Slot::Numbers({start},{(1 << width) - 1},&{[values[i] for i in range(len(values))]})",
        excluded,
    )
