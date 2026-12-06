import re
from xml.etree import ElementTree as ET

from .aarch64_decode import pattern
from .aarch64_memory import Spans, span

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
    operand: str, fields: Spans, definitions: dict[str, ET.Element]
) -> tuple[str, list[tuple[int, int]]]:
    m = re.fullmatch(r"(<V[a-z]\d?>)\.(<\w+>|\d*[BHSDQ])(?:\[(\d+|<\w+>)\])?", operand)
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
        entries = ["None"] * (1 << sum(width for _, width in columns))
        for row in table.findall("tbody/row"):
            encoded = mask = value = 0
            for (pos, width), cell in zip(
                columns, row.findall("entry[@class='bitfield']"), strict=True
            ):
                raw = cell.text or ""
                assert len(raw) == width
                part, n = pattern(raw, pos)
                encoded = (encoded << width) | (n >> pos)
                mask |= part
                value |= n
            name = row.findtext("entry[@class='symbol']", "")
            if name == "RESERVED":
                exclusions.append((mask, value))
            else:
                assert mask.bit_count() == sum(width for _, width in columns)
                entries[encoded] = arrangement(name)
    else:
        entries = [arrangement(shape)]
    if lane is None:
        selector = "None"
    elif lane.isdecimal():
        selector = f"Fixed({lane})"
    else:
        part = span(definitions[lane].attrib["encodedin"], fields)
        selector = f"Field({wire((part,))})"
    return (
        f"Slot::Vector(&super::vector::VectorForm {{ register: {reg}, shape: {shape_wire}, arrangements: &[{', '.join(entries)}], lane: super::vector::Lane::{selector} }})",
        exclusions,
    )
