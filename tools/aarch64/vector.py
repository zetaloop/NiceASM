import re
from xml.etree import ElementTree as ET

from ..arm.decode import pattern
from ..arm.fields import Spans, constant, declarations, span
from ..arm.slot import Slot
from . import matrix

type Wire = tuple[tuple[int, int], ...]
type Lanes = dict[Wire | int | None, int]


class Tables:
    def __init__(self) -> None:
        self.lanes: Lanes = {}
        self.elements: dict[tuple[str, ...], int] = {}
        self.forms: dict[str, int] = {}
        self.readers: dict[str, str] = {}

    def register(self, cls: str, start: int, *, stack: bool = False) -> Slot:
        kind = "StackRegister" if stack else "Register"
        slot = Slot(kind, f"(RegisterClass::{cls}, {start})", start)
        return self.direct(slot, f"{slot}.read(inst)")

    def direct(self, slot: Slot, reader: str) -> Slot:
        for method in ("preferred", "read"):
            self.readers[f"{slot}.{method}(inst)"] = reader
        return slot

    def emit(self) -> list[str]:
        return [
            *lane_methods(self.lanes),
            *(
                f"const ELEMENTS_{i}:[super::vector::Element;{len(rows)}]=[{','.join(rows)}];"
                for rows, i in self.elements.items()
            ),
            *(
                f"const VECTOR_{i}:super::vector::VectorForm={form};"
                for form, i in self.forms.items()
            ),
        ]


def register_operands(template: str) -> bool:
    tokens = template.split(maxsplit=1)
    if len(tokens) == 1:
        return True
    args = re.sub(r"\{,\s*<pattern>(?:\{,\s*MUL #<imm>\})?\}$", "", tokens[1])
    args = re.sub(r"\{,\s*<shift>\}$", "", args)
    lane = r"(?:\{?\[(?:<Wv>,\s*)?(?:<imm>|<index>)\]\}?)?"
    vector = rf"<(?:V|Z|PN?)[a-z]+\d?>(?:\.(?:[BHSDQ]|<T[a-z]*>)|/(?:M|Z|<ZM>))?{lane}"
    group = rf"\{{\s*{vector}(?:\s*[,-]\s*{vector})*\s*\}}{lane}"
    term = rf"(?:{vector}|{group}|<ZA[a-z]+>\.[BHSDQ]|<vl>|<[WXBDHSQ][a-z]+\d?(?:\|W?SP)?>|(?:[BHSDQ]|<V[ab]?>|<R>)<(?:dn|[dnm])>|#?<(?:imm\d?|const)>|#0\.0)"
    return re.fullmatch(rf"{term}(?:\s*,\s*{term})*", args.strip()) is not None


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
        if local := re.fullmatch(r"(\w+)\[(\d+)(?::(\d+))?\]", part):
            if local[1] not in fields:
                hi, lo = int(local[2]), int(local[3] or local[2])
                parts = routing(names[local[1]], fields, names)
                end = sum(n for _, n in parts)
                for start, width in parts:
                    begin = end - width
                    low, high = max(lo, begin), min(hi + 1, end)
                    if low < high:
                        spans.append((start + low - begin, high - low))
                    end = begin
                continue
        start, width = span(
            names.get(part, part) if part not in fields else part, fields
        )
        if spans and spans[-1][0] == start + width:
            width += spans.pop()[1]
        spans.append((start, width))
    return tuple(spans)


def number_field(
    definition: ET.Element, expr: str, fields: Spans, names: dict[str, str]
) -> tuple[dict[int, int], int]:
    # Register diagrams may interleave literal number bits with instruction fields.
    offset = fixed = shift = 0
    parts: dict[int, int] = {}
    if definition.tag == "account" and (
        m := re.search(
            r'encoded as "([\w:\']+)"(?: times (\d+))?(?: plus (\d+))?(?: modulo \d+)?\.',
            "".join(definition.itertext()),
        )
    ):
        expr = m[1].replace(":", "::")
        scale = int(m[2] or 1)
        assert scale.bit_count() == 1
        shift = scale.bit_length() - 1
        offset = int(m[3] or 0)
    expr = expr.removeprefix("UInt(").strip("() ")
    for field in reversed(expr.replace(" ", "").split("::")):
        if re.fullmatch("'[01]+'", field):
            fixed |= int(field[1:-1], 2) << shift
            shift += len(field) - 2
        else:
            pos, width = span(
                field if field in fields else names.get(field, field), fields
            )
            parts[pos - shift] = parts.get(pos - shift, 0) | ((1 << width) - 1) << shift
            shift += width
    assert min(parts) >= 0 and shift <= 5, expr
    return parts, fixed + offset


def operand(
    operand: str,
    fields: Spans,
    definitions: dict[str, ET.Element],
    decode: str,
    fixed: int,
    bits: int,
    tables: Tables,
) -> tuple[Slot, list[tuple[int, int]]]:
    if re.match(r"(?:\{\s*)?(?:ZA(?:0|\.|\[)|<ZA[a-z]+>|ZT0)", operand):
        return matrix.operand(operand, fields, definitions), []
    if dynamic := re.fullmatch(r"(<Pm>\.<T>)\[(<Wv>),\s*(<imm>)\]", operand):
        desc = definitions[dynamic[2]]
        start, width = span(desc.attrib["encodedin"], fields)
        assert (
            width == 2
            and f'encoded as "{desc.attrib["encodedin"]}" plus 12'
            in "".join(desc.itertext())
        )
        form, excluded = vector_form(
            f"{dynamic[1]}[{dynamic[3]}]",
            fields,
            definitions,
            decode,
            fixed,
            bits,
            tables,
        )
        return Slot("PredicateSlice", f"(&{form},{start})"), excluded
    if "/" in operand:
        symbol, mode = operand.split("/")
        desc = definitions[symbol]
        parts, base = number_field(desc, desc.attrib["encodedin"], fields, {})
        ((register, mask),) = parts.items()
        cls = "PN" if symbol.startswith("<PN") else "P"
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
            Slot(
                "Predicate",
                f" {{class:RegisterClass::{cls},register:{register},mask:{mask},fixed:{base},merge:{str(mode == 'M').lower()},select:{mode_mask}}}",
            ),
            [],
        )
    count = 0
    stride = 1
    if operand.startswith("{"):
        body, suffix = operand.split("}", 1)
        registers = [part.strip() for part in re.split(r"[,-]", body[1:])]
        count = len(registers)
        if "-" in body:
            last = re.search(r"(\d+)>", registers[-1])
            assert last
            count = int(last[1])
        operand = registers[0] + suffix
        first, _, list_shape = registers[0].partition(".")
        field = definitions[first].attrib["encodedin"]
        parts, base = number_field(definitions[first], field, fields, {})
        for i, other in enumerate(registers[1:], 1):
            name, _, shape = other.partition(".")
            definition = definitions[name]
            assert shape == list_shape and definition.attrib["encodedin"] == field
            other_parts, next_base = number_field(definition, field, fields, {})
            assert other_parts == parts
            index = count - 1 if "-" in body else i
            delta = next_base - base
            if delta:
                if i == 1:
                    stride, remainder = divmod(delta, index)
                    assert stride > 0 and remainder == 0
                assert delta == index * stride
            else:
                assert stride == 1
    form, exclusions = vector_form(
        operand, fields, definitions, decode, fixed, bits, tables
    )
    if count:
        return Slot("List", f"(&{form}, {count},{stride})"), exclusions
    return tables.direct(
        Slot("Vector", f"(&{form})"), f"{form}.read(inst.fields).into()"
    ), exclusions


def vector_form(
    operand: str,
    fields: Spans,
    definitions: dict[str, ET.Element],
    decode: str,
    fixed: int,
    bits: int,
    tables: Tables,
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
        rules = list(choices(definitions[shape], fields))
        used = 0
        for _, mask, _, _ in rules:
            used |= mask
        # A shape table needs only the bits tested by its value table.
        selected = []
        for start, width in routing(definitions[shape].attrib["encodedin"], fields, {}):
            for bit in reversed(range(start, start + width)):
                if used & (1 << bit):
                    if selected and selected[-1][0] == bit + 1:
                        _, count = selected.pop()
                        selected.append((bit, count + 1))
                    else:
                        selected.append((bit, 1))
        columns = tuple(selected)
        width = sum(n for _, n in columns)
        entries = [("None", 0, 0, 0)] * (1 << width)
        for _, mask, value, name in rules:
            if name == "RESERVED":
                exclusions.append((mask, value))
            else:
                care = match = 0
                for start, n in columns:
                    care = care << n | (mask >> start) & ((1 << n) - 1)
                    match = match << n | (value >> start) & ((1 << n) - 1)
                free = ((1 << width) - 1) ^ care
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
            branch = re.search(r"case ([\w:]+) of(.*?)\nend;", decode, re.S)
            if branch and shape in definitions:
                cases = []
                for part in re.split(r"\bwhen ", branch[2])[1:]:
                    key = part.partition(" =>")[0].strip("' ")
                    assigned = re.search(r"\b(?:imm|index) = (UInt\([^;]+\));", part)
                    if assigned:
                        high = 0
                        tested = expected = 0
                        for start, width in routing(branch[1], fields, names):
                            mask, value = pattern(key[high : high + width], start)
                            tested |= mask
                            expected |= value
                            high += width
                        assert high == len(key)
                        cases.append((tested, expected, assigned[1]))
                if cases:
                    return cases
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
    numbers = {
        expr: number_field(definitions[symbol], expr, fields, names)
        for _, _, expr in registers
    }
    # Register bits with a different shift select a row, just like arrangement bits.
    extra = 0
    for parts, _ in numbers.values():
        for shift, number_mask in list(parts.items())[1:]:
            extra |= number_mask << shift
    for shift, width in columns:
        extra &= ~(((1 << width) - 1) << shift)
    while extra:
        bit = extra & -extra
        columns += ((bit.bit_length() - 1, 1),)
        entries = [
            (a, u << 1, m | bit, v | n) for a, u, m, v in entries for n in (0, bit)
        ]
        extra ^= bit

    def select(choices: list[tuple[int, int, str]], mask: int, value: int) -> str:
        (expr,) = {
            text
            for test, expected, text in choices
            if not (test & mask & (expected ^ value))
        }
        return expr

    starts = set()
    rows = []
    for arr, free, mask, value in entries:
        rmask = base = 0
        selector = None
        if (arr != "None" or shape is None) and not ((bits ^ value) & fixed & mask):
            expr = select(registers, mask | fixed, value | bits)
            parts, base = numbers[expr]
            (start, rmask), *rest = parts.items()
            for shift, n in rest:
                base |= ((value | bits) >> shift) & n
            assert not base & rmask
            starts.add(start)
            if indices:
                if portion := re.fullmatch(
                    r"UInt\((\w+)\[(\d+):\((\w+)\+1\)\]\)", names.get("index", "")
                ):
                    size = re.fullmatch(r"LowestSetBit\((\w+)\)", names[portion[3]])
                    assert (
                        size
                        and shape in definitions
                        and definitions[shape].get("encodedin") == size[1]
                    )
                    skip = (
                        "BHSDQ".index(
                            arr.removeprefix("Some(super::Arrangement::").removesuffix(
                                ")"
                            )
                        )
                        + 1
                    )
                    parts = list(routing(names[portion[1]], fields, names))
                    assert sum(n for _, n in parts) == int(portion[2]) + 1
                    while skip:
                        start, width = parts.pop()
                        taken = min(skip, width)
                        if width > taken:
                            parts.append((start + taken, width - taken))
                        skip -= taken
                    selector = tuple(parts)
                else:
                    selector = routing(
                        select(indices, mask | fixed, value | bits), fields, names
                    )
            elif lane:
                selector = int(lane)
        number = tables.lanes.setdefault(selector, len(tables.lanes))
        rows.append((arr, free, rmask, base, number))
    equivalent: dict[tuple[str, int, int, int], int] = {}
    varying: dict[tuple[str, int, int, int], int] = {}
    for i, (arr, _, rmask, base, number) in enumerate(rows):
        key = arr, rmask, base, number
        varying[key] = varying.get(key, 0) | (i ^ equivalent.setdefault(key, i))
    entries = tuple(
        f"super::vector::Element {{arrangement:{arr},unbound:{free | varying[arr, rmask, base, number]},register_mask:{rmask},fixed:{base},lane:Lane::L{number}}}"
        for arr, free, rmask, base, number in rows
    )
    (reg,) = starts
    elements = tables.elements.setdefault(entries, len(tables.elements))
    form = f"super::vector::VectorForm {{ class:RegisterClass::{cls},register:{reg},shape:{wire(columns)},elements:&ELEMENTS_{elements} }}"
    index = tables.forms.setdefault(form, len(tables.forms))
    return f"VECTOR_{index}", exclusions


def lane_methods(lanes: Lanes) -> list[str]:
    read = []
    write = []
    for value, i in lanes.items():
        case = f"Self::L{i}"
        if value is None:
            read.append(f"{case} => None,")
            write.append(f"({case},None) => Ok((0,0)),")
        elif isinstance(value, int):
            read.append(f"{case} => Some({value}),")
            write.append(f"({case},Some({value})) => Ok((0,0)),")
        else:
            parts = wire(value)
            read.append(
                f"{case} => Some(super::operand::extract({parts},bits).0 as u8),"
            )
            write.append(
                f"({case},Some(n)) => super::operand::deposit({parts},n as u64),"
            )
    return [
        "#[derive(Clone,Copy)] pub(super) enum Lane {"
        + ",".join(f"L{i}" for i in lanes.values())
        + "}",
        "impl Lane { #[inline] pub(super) fn read(self,bits:u32)->Option<u8>{ match self {",
        *read,
        "} }",
        "pub(super) const fn encode(self,index:Option<u8>)->Result<(u32,u32),Error>{ match (self,index) {",
        *write,
        "_=>Err(Error::Operand),} } }",
    ]


def shift(definition: ET.Element, fields: Spans, decode: str) -> Slot:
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
    return Slot(
        "ElementShift",
        f" {{wire:&[({start},{width})],right:{str(not forward).lower()} }}",
    )


def scalar(
    kind: str,
    symbol: str,
    definitions: dict[str, ET.Element],
    fields: Spans,
    tables: Tables,
) -> tuple[Slot, list[tuple[int, int]]]:
    start, width = span(definitions[symbol].attrib["encodedin"], fields)
    assert width == 5
    if kind not in definitions:
        return tables.register(kind, start), []
    desc = definitions[kind]
    if not desc.attrib["encodedin"]:
        fixed = re.search(r"width specifier, ([BHSDQ])\.", "".join(desc.itertext()))
        assert fixed
        return tables.register(fixed[1], start), []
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
    return Slot("Scalar", f"({start},{pos},&[{','.join(entries)}])"), exclusions


def numbers(
    definition: ET.Element, fields: Spans
) -> tuple[Slot, list[tuple[int, int]]]:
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
            values[int(bits, 2)] = int(value.removeprefix("#"))
    assert sorted(values) == list(range(len(values)))
    return (
        Slot(
            "Numbers",
            f"({start},{(1 << width) - 1},&{[values[i] for i in range(len(values))]})",
        ),
        excluded,
    )


def numeric(
    definition: ET.Element, fields: Spans, decode: str
) -> tuple[Slot, list[tuple[int, int]]]:
    parts = routing(definition.attrib["encodedin"], fields, {})
    if definition.find(".//tgroup") is not None:
        labels = [
            v.removeprefix("#")
            for _, _, _, v in choices(definition, fields)
            if v != "RESERVED"
        ]
        if any("." in label for label in labels):
            ((start, width),) = parts
            values = ["Operand::Float(super::FloatImm::new(0.0))"] * (1 << width)
            excluded = []
            for key, mask, bits, value in choices(definition, fields):
                if value == "RESERVED":
                    excluded.append((mask, bits))
                else:
                    values[int(key, 2)] = (
                        f"Operand::Float(super::FloatImm::new({float(value.removeprefix('#'))}))"
                    )
            return Slot(
                "Values", f"({start},const {{&[{','.join(values)}]}})"
            ), excluded
        return numbers(definition, fields)
    width = sum(n for _, n in parts)
    text = " ".join("".join(definition.itertext()).split())
    if "floating-point" in text:
        assert width == 8
        return Slot("Float", f"({wire(parts)})"), []
    if "signed immediate" in text and "unsigned immediate" not in text:
        return Slot("Signed", f"({wire(parts)},{width})"), []
    if "DecodeBitMasks" in decode and width == 13:
        ((start, _),) = parts
        return Slot("VectorLogical", f"({start})", start), []
    if "shift amount" in text:
        names = declarations(decode)
        expr = names.get("shift", names.get("rot", "")).replace(" ", "")
        if names.get("esize", "").isdecimal():
            size = int(names["esize"])
            assert expr.startswith("esize-UInt(")
            return Slot("Fraction", f"({wire(parts)},{size})"), []
        forward = expr.startswith("UInt(") and expr.endswith("-esize")
        assert forward or re.fullmatch(r"\(?[28]\*esize\)?-UInt\([\w:]+\)", expr), expr
        return (
            Slot(
                "ElementShift",
                f" {{wire:{wire(parts)},right:{str(not forward).lower()}}}",
            ),
            [],
        )
    return Slot("Immediate", f"({wire(parts)})"), []


def modified_immediate(
    template: str, definitions: dict[str, ET.Element], fields: Spans
) -> Slot:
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
            return Slot("Float", f"({data})")
        names = ref.strip("() ").split(" :: ")
        assert "'" + "".join(n * 8 for n in names) + "'" in facts
        return Slot("ByteMask", f"({data})")
    if "<amount>" not in definitions:
        return Slot("Immediate", f"({data})")
    definition = definitions["<amount>"]
    start, count = span(definition.attrib["encodedin"], fields)
    m = re.search(r"\b(LSL|MSL) #<amount>", template)
    assert m
    values = {int(key, 2): int(n) for key, _, _, n in choices(definition, fields)}
    base = values[0]
    step = values[1] - base
    assert values == {i: base + step * i for i in range(1 << count)}
    assert base == (step if m[1] == "MSL" else 0)
    return Slot(
        "Shifted",
        f" {{wire:{data},width:8,select:{start},count:{count},step:{step},kind:super::ImmShift::{m[1].title()},infer:false,signed:false}}",
    )


def shifted(definitions: dict[str, ET.Element], fields: Spans) -> Slot:
    data = routing(definitions["<imm>"].attrib["encodedin"], fields, {})
    width = sum(n for _, n in data)
    desc = "".join(definitions["<imm>"].itertext())
    signed = "signed immediate" in desc and "unsigned immediate" not in desc
    ((select, count),) = routing(definitions["<shift>"].attrib["encodedin"], fields, {})
    rows = [(k, v) for k, _, _, v in choices(definitions["<shift>"], fields)]
    assert rows == [("0", "LSL #0"), ("1", "LSL #8")]
    return Slot(
        "Shifted",
        f" {{wire:{wire(data)},width:{width},select:{select},count:{count},step:8,kind:super::ImmShift::Lsl,infer:true,signed:{str(signed).lower()}}}",
    )
