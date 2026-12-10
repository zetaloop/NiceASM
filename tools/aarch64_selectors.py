import re
from collections import defaultdict
from dataclasses import dataclass
from xml.etree import ElementTree as ET

from .aarch64_memory import Spans, declarations, span

type Wire = tuple[tuple[int, int], ...]

HINTS = {
    "<nb>": {"[absent]": "Balanced", "NB": "NotBalanced"},
    "<targets>": {
        "[absent]": "Return",
        "r": "Return",
        "c": "Call",
        "j": "Jump",
        "jc": "JumpCall",
    },
    "<policy>": {"KEEP": "Keep", "STRM": "Stream"},
    "PH": {"[absent]": "NoPriority", "[present]": "Priority"},
    "STSHSTRM": {"[absent]": "NoStoreSharedStream", "[present]": "StoreSharedStream"},
}


@dataclass(frozen=True)
class Selector:
    symbol: str
    kind: str
    wire: Wire
    numeric: str
    names: tuple[tuple[str, int], ...]


def selector(
    group: str,
    template: str,
    definitions: dict[str, ET.Element],
    fields: Spans,
    decode: str,
) -> Selector | None:
    if "<rprfop>" in definitions:
        symbol, kind = "<rprfop>", "RangePrefetch"
        ref = declarations(decode)["operation"]
    elif "<prfop>" in definitions:
        symbol, kind = "<prfop>", "Prefetch"
        ref = definitions[symbol].attrib["encodedin"]
    elif "<pattern>" in definitions:
        symbol, kind = "<pattern>", "Pattern"
        ref = definitions[symbol].attrib["encodedin"]
    elif "<vl>" in definitions:
        symbol, kind = "<vl>", "VectorCount"
        ref = definitions[symbol].attrib["encodedin"]
    elif group == "barriers" and "<option>" in definitions:
        symbol = "<option>"
        suffix = template.partition(symbol)[2]
        kind = "BarrierNxs" if suffix == "nXS" else "Barrier"
        ref = definitions[symbol].attrib["encodedin"]
    else:
        return None
    wire = tuple(span(s.strip(), fields) for s in ref.strip("() ").split("::"))
    if kind == "Prefetch" and sum(width for _, width in wire) == 4:
        kind = "ScalablePrefetch"
    alt = re.search(re.escape(symbol) + r"\|#(<\w+>)", template)
    names = []
    for table in definitions[symbol].findall(".//tgroup"):
        columns = [
            span(x.text or "", fields)
            for x in table.findall("thead/row/entry[@class='bitfield']")
        ]
        for row in table.findall("tbody/row"):
            name = row.findtext("entry[@class='symbol']", "")
            if name == "RESERVED" or name.startswith("#uimm"):
                continue
            word = 0
            for (start, width), cell in zip(
                columns, row.findall("entry[@class='bitfield']"), strict=True
            ):
                bits = cell.text or ""
                assert len(bits) == width
                word |= int(bits, 2) << start
            value = 0
            for start, width in wire:
                value = (value << width) | ((word >> start) & ((1 << width) - 1))
            names.append((name + ("_NXS" if kind == "BarrierNxs" else ""), value))
    if kind == "VectorCount":
        assert names == [("VLx2", 0), ("VLx4", 1)]
    return Selector(symbol, kind, wire, alt[1] if alt else "", tuple(names))


def constants(selectors: list[Selector]) -> list[str]:
    kinds = {
        "Prefetch": ("Prefetch", "Memory"),
        "RangePrefetch": ("Prefetch", "Range"),
        "Barrier": ("Barrier", "Access"),
        "BarrierNxs": ("Barrier", "Nxs"),
        "Pattern": ("PredicatePattern", ""),
        "VectorCount": ("VectorCount", ""),
    }
    names: defaultdict[str, dict[str, str]] = defaultdict(dict)
    scalable: dict[int, str] = {}
    for selection in selectors:
        if selection.kind == "ScalablePrefetch":
            for name, value in selection.names:
                assert scalable.setdefault(value, name) == name
            continue
        ty, variant = kinds[selection.kind]
        for name, value in selection.names:
            expr = (
                f"Self {{ bits: {value}, nxs: {str(variant == 'Nxs').lower()} }}"
                if ty == "Barrier"
                else f"Self::{variant}({value})"
                if variant
                else f"Self({value})"
            )
            old = names[ty].setdefault(name.upper(), expr)
            assert old == expr
    lines = []
    for ty, items in sorted(names.items()):
        lines.append(f"impl super::{ty} {{")
        lines.extend(
            f"pub const {name}: Self = {expr};" for name, expr in sorted(items.items())
        )
        lines.append("}")
    if scalable:
        values = [
            f"super::Prefetch::{scalable[i]}"
            if i in scalable
            else f"super::Prefetch::Scalable({i})"
            for i in range(16)
        ]
        lines.append(
            f"pub(super) const SCALABLE_PREFETCH: [super::Prefetch; 16] = [{','.join(values)}];"
        )
    for function, signature, kinds in [
        (
            "prefetch_name",
            "n:u8,range:bool",
            {"Prefetch": "false", "RangePrefetch": "true"},
        ),
        ("barrier_name", "n:u8,nxs:bool", {"Barrier": "false", "BarrierNxs": "true"}),
        ("pattern_name", "n:u8", {"Pattern": ""}),
    ]:
        cases = {}
        for selection in selectors:
            if selection.kind not in kinds:
                continue
            for name, n in selection.names:
                flag = kinds[selection.kind]
                key = f"({n},{flag})" if flag else str(n)
                spelling = name.replace("_NXS", "nXS")
                assert cases.setdefault(key, spelling) == spelling
        subject = (
            "(n,range)"
            if function == "prefetch_name"
            else "(n,nxs)"
            if function == "barrier_name"
            else "n"
        )
        lines.append(
            f"pub(super) fn {function}({signature})->Option<&'static str>{{match {subject}{{"
        )
        lines.extend(f'{key}=>Some("{name}"),' for key, name in cases.items())
        lines.append("_=>None,}}")
    return lines
