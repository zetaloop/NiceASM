import re
from xml.etree import ElementTree as ET

from .aarch64_decode import pattern
from .aarch64_memory import Spans, constant, declarations, span

type Wire = tuple[tuple[int, int], ...]
type Lanes = dict[Wire | int | None, int]


def register_operands(template: str) -> bool:
    tokens = template.split(maxsplit=1)
    if len(tokens) == 1:
        return True
    args = re.sub(r"\{,\s*<pattern>(?:\{,\s*MUL #<imm>\})?\}$", "", tokens[1])
    return all(
        re.fullmatch(
            r"<(?:Z|PN?)[a-z]+\d?>(?:\.(?:[BHSDQ]|<T[a-z]*>)|/(?:M|Z|<ZM>))?|<PNn>\[<imm>\]|<vl>|<[WXBDHSQ][a-z]+\d?>|(?:[BHSDQ]|<V[ab]?>|<R>)<[dnm]>",
            arg.strip(),
        )
        for arg in args.split(",")
    )


def size_operand(terms: list[str], definitions: dict[str, ET.Element]) -> int:
    # A GPR width may admit several element sizes. Encode the operand that selects one first.
    fields: dict[str, bool] = {}
    for i, term in enumerate(terms):
        for symbol in re.findall(r"<\w+>", term):
            rule = definitions[symbol]
            labels = [
                row.findtext("entry[@class='symbol']")
                for row in rule.findall(".//tbody/row")
                if row.findtext("entry[@class='symbol']") != "RESERVED"
            ]
            if labels:
                field = rule.attrib["encodedin"]
                unique = len(set(labels)) == len(labels)
                if fields.get(field) is False and unique:
                    return i
                fields.setdefault(field, unique)
    return 0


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


def unused_index(decode: str, fields: Spans) -> tuple[str, bool] | None:
    m = re.search(r"// (\w+)\[(\d+|size-1):(0|size\+1)\] is IGNORED", decode)
    if m is None:
        return None
    selector = re.search(r"LowestSetBitNZ\((\w+)\[\d+:0\]\)", decode)
    assert selector
    src, _ = fields[selector[1]]
    dst, width = fields[m[1]]
    marker = f"((bits >> {src}) & 15).isolate_lowest_one()"
    high = m[3] == "size+1"
    if high:
        assert int(m[2]) + 1 == width
        mask = f"({(1 << width) - 1} & !(({marker} << 1)-1))"
    else:
        assert m[2] == "size-1"
        mask = f"({marker}-1)"
    return f"{mask} << {dst}", high


def choices(definition: ET.Element, fields: Spans):
    table = definition.find(".//tgroup")
    if table is None:
        return
    columns = tuple(
        span(c.text or "", fields)
        for c in table.findall("thead/row/entry[@class='bitfield']")
    )
    for row in table.findall("tbody/row"):
        mask = value = 0
        key = ""
        for (start, width), cell in zip(
            columns, row.findall("entry[@class='bitfield']"), strict=True
        ):
            raw = cell.text or ""
            assert len(raw) == width
            bits, ones = pattern(raw, start)
            mask |= bits
            value |= ones
            key += raw
        yield key, mask, value, row.findtext("entry[@class='symbol']", "")


def routing(expr: str, fields: Spans, names: dict[str, str]) -> Wire:
    match = re.fullmatch(r"UInt\(([^()]+)\)", expr)
    parts = (match[1] if match else expr.strip("() ")).replace(" ", "").split("::")
    if re.fullmatch(r"'0+'", parts[0]):
        parts.pop(0)
    spans: list[tuple[int, int]] = []
    for part in parts:
        start, width = span(
            names.get(part, part) if part not in fields else part, fields
        )
        if spans and spans[-1][0] == start + width:
            width += spans.pop()[1]
        spans.append((start, width))
    return tuple(spans)


def vector(
    operand: str,
    fields: Spans,
    definitions: dict[str, ET.Element],
    decode: str,
    fixed: int,
    bits: int,
    lanes: Lanes,
) -> tuple[str, list[tuple[int, int]]]:
    if "/" in operand:
        symbol, mode = operand.split("/")
        register, width = span(definitions[symbol].attrib["encodedin"], fields)
        assert symbol.startswith("<P")
        mode_mask = 0
        if mode in definitions:
            definition = definitions[mode]
            start, n = span(definition.attrib["encodedin"], fields)
            assert n == 1 and [
                (k, v) for k, _, _, v in choices(definition, fields)
            ] == [("0", "Z"), ("1", "M")]
            mode_mask = 1 << start
        else:
            assert mode in {"M", "Z"}
        return (
            f"Slot::Predicate {{register:{register},mask:{(1 << width) - 1},merge:{str(mode == 'M').lower()},select:{mode_mask}}}",
            [],
        )
    count = 0
    if operand.startswith("{"):
        body, suffix = operand.split("}", 1)
        registers = [part.strip() for part in body[1:].split(",")]
        count = len(registers)
        operand = registers[0] + suffix
        first, list_shape = registers[0].split(".")
        field = definitions[first].attrib["encodedin"]
        for i, other in enumerate(registers[1:], 1):
            name, shape = other.split(".")
            definition = definitions[name]
            assert shape == list_shape and definition.attrib["encodedin"] == field
            assert f'encoded as "{field}" plus {i} modulo 32' in "".join(
                definition.itertext()
            )
    form, exclusions = vector_form(
        operand, fields, definitions, decode, fixed, bits, lanes
    )
    return (
        f"Slot::List({form}, {count})" if count else f"Slot::Vector({form})"
    ), exclusions


def vector_form(
    operand: str,
    fields: Spans,
    definitions: dict[str, ET.Element],
    decode: str,
    fixed: int,
    bits: int,
    lanes: Lanes,
) -> tuple[str, list[tuple[int, int]]]:
    m = re.fullmatch(
        r"(<(?:V|Z|PN?)[a-z]+\d?>|V<m>)(?:\.(<\w+>|\d*[BHSDQ]))?(?:\[(\d+|<\w+>)\])?",
        operand,
    )
    if not m:
        raise ValueError(f"unsupported vector operand {operand}")
    symbol, shape, lane = m.groups()
    cls = (
        "V"
        if symbol.startswith("V")
        else "PN"
        if symbol.startswith("<PN")
        else symbol[1]
    )
    symbol = symbol.removeprefix("V")
    exclusions = []
    columns = ()
    if shape in definitions:
        columns = routing(definitions[shape].attrib["encodedin"], fields, {})
        width = sum(n for _, n in columns)
        entries = [("None", 0, 0, 0)] * (1 << width)
        for key, mask, value, name in choices(definitions[shape], fields):
            assert len(key) == width
            if name == "RESERVED":
                exclusions.append((mask, value))
            else:
                care, match = pattern(key, 0)
                free = ((1 << len(key)) - 1) ^ care
                for i in range(match, match + free + 1):
                    if i & care == match:
                        entries[i] = arrangement(name), free, mask, value
    else:
        entries = [(arrangement(shape) if shape else "None", 0, 0, 0)]
    names = declarations(decode)

    def expressions(token: str):
        rows = list(choices(definitions[token], fields))
        if rows:
            exclusions.extend(
                (mask, val) for _, mask, val, v in rows if v == "RESERVED"
            )
            return [(mask, val, v) for _, mask, val, v in rows if v != "RESERVED"]
        expr = definitions[token].attrib["encodedin"]
        if lane and token in {"<Vm>", "<m>"} and "m" in names:
            expr = names["m"]
        elif token == lane:
            if shape is None and names.get("part", "").startswith("if "):
                source = re.fullmatch(
                    r"if (\w+) == '([01]+)' then UInt\(([^)]+)\) else UInt\(([^)]+)\)",
                    names["part"],
                )
                assert source
                expr = (
                    source[3]
                    if constant(source[1], names, fields, fixed, bits)
                    == int(source[2], 2)
                    else source[4]
                )
            elif field := re.search(
                r'encoded in (?:the )?"([\w<>:]+)"',
                "".join(definitions[token].itertext()),
            ):
                expr = field[1].replace(":", "::").replace("<", "[").replace(">", "]")
            else:
                expr = names.get("index", names.get("part", expr))
        return [(0, 0, expr)]

    registers = expressions(symbol)
    indices = expressions(lane) if lane in definitions else []

    def select(choices: list[tuple[int, int, str]], mask: int, value: int) -> Wire:
        (expr,) = {
            text
            for test, expected, text in choices
            if not (test & mask & (expected ^ value))
        }
        return routing(expr, fields, names)

    starts = set()
    rows = []
    for arr, free, mask, value in entries:
        rmask = 0
        selector = None
        if (arr != "None" or not columns) and not ((bits ^ value) & fixed & mask):
            register = select(registers, mask | fixed, value | bits)
            start = register[-1][0]
            n = sum(w for _, w in register)
            assert (
                n <= 5
                and sum(((1 << w) - 1) << s for s, w in register)
                == ((1 << n) - 1) << start
            )
            starts.add(start)
            rmask = (1 << n) - 1
            if indices:
                selector = select(indices, mask | fixed, value | bits)
            elif lane:
                selector = int(lane)
        number = lanes.setdefault(selector, len(lanes))
        rows.append(
            f"super::vector::Element {{arrangement:{arr},unbound:{free},register_mask:{rmask},lane:Lane::L{number}}}"
        )
    (reg,) = starts
    reg_bias = 0
    if m := re.search(
        r'encoded as "\w+" plus (\d+)\.', "".join(definitions[symbol].itertext())
    ):
        reg_bias = int(m[1])
    form = f"&super::vector::VectorForm {{ class:RegisterClass::{cls},register: {reg}, fixed:{reg_bias}, shape: {wire(columns)}, elements: &[{', '.join(rows)}] }}"
    return form, exclusions


def lane_methods(lanes: Lanes) -> list[str]:
    read = []
    write = []
    for value, i in lanes.items():
        case = f"Self::L{i}"
        if value is None:
            read.append(f"{case} => None,")
            write.append(f"({case},None) => Some((0,0)),")
        elif isinstance(value, int):
            read.append(f"{case} => Some({value}),")
            write.append(f"({case},Some({value})) => Some((0,0)),")
        else:
            parts = wire(value)
            read.append(
                f"{case} => Some(super::operand::extract({parts},bits).0 as u8),"
            )
            write.append(
                f"({case},Some(n)) => super::operand::deposit({parts},u64::from(n)),"
            )
    return [
        "#[derive(Clone,Copy)] pub(super) enum Lane {"
        + ",".join(f"L{i}" for i in lanes.values())
        + "}",
        "impl Lane { #[inline] pub(super) fn read(self,bits:u32)->Option<u8>{ match self {",
        *read,
        "} }",
        "pub(super) fn encode(self,index:Option<u8>)->Option<(u32,u32)>{ match (self,index) {",
        *write,
        "_=>None,} } }",
    ]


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


def scalar(
    kind: str, symbol: str, definitions: dict[str, ET.Element], fields: Spans
) -> tuple[str, list[tuple[int, int]]]:
    start, width = span(definitions[symbol].attrib["encodedin"], fields)
    assert width == 5
    if kind not in definitions:
        return f"Slot::Register(RegisterClass::{kind},{start})", []
    desc = definitions[kind]
    if not desc.attrib["encodedin"]:
        fixed = re.search(r"width specifier, ([BHSDQ])\.", "".join(desc.itertext()))
        assert fixed
        return f"Slot::Register(RegisterClass::{fixed[1]},{start})", []
    pos, n = span(desc.attrib["encodedin"], fields)
    entries = ["(None,0)"] * (1 << n)
    exclusions = []
    for key, mask, value, name in choices(desc, fields):
        if name == "RESERVED":
            exclusions.append((mask, value))
        else:
            assert name in {"B", "H", "S", "D", "Q", "W", "X"}
            care, bits = pattern(key, 0)
            for i in range(len(entries)):
                if i & care == bits:
                    entries[i] = f"(Some(RegisterClass::{name}),{care})"
    return f"Slot::Scalar({start},{pos},&[{','.join(entries)}])", exclusions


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


def modified_immediate(
    template: str, definitions: dict[str, ET.Element], fields: Spans
) -> str:
    imm = definitions.get("<imm8>")
    if imm is None:
        imm = definitions["<imm>"]
    ref = imm.attrib["encodedin"]
    parts = routing(ref, fields, {})
    assert sum(w for _, w in parts) == 8
    data = wire(parts)
    if "<imm8>" not in definitions:
        facts = " ".join("".join(imm.itertext()).split())
        if "floating-point constant" in facts:
            return f"Slot::Float({data})"
        names = ref.strip("() ").split(" :: ")
        assert "'" + "".join(n * 8 for n in names) + "'" in facts
        return f"Slot::ByteMask({data})"
    if "<amount>" not in definitions:
        return f"Slot::Immediate({data})"
    definition = definitions["<amount>"]
    start, count = span(definition.attrib["encodedin"], fields)
    m = re.search(r"\b(LSL|MSL) #<amount>", template)
    assert m
    values = {int(key, 2): int(n) for key, _, _, n in choices(definition, fields)}
    base = values[0]
    step = values[1] - base
    assert values == {i: base + step * i for i in range(1 << count)}
    assert base == (step if m[1] == "MSL" else 0)
    return f"Slot::Shifted {{wire:{data},width:8,select:{start},count:{count},step:{step},kind:super::ImmShift::{m[1].title()},infer:false}}"
