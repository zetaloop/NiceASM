import re
from collections.abc import Iterator

type Spans = dict[str, tuple[int, int]]


def declarations(source: str) -> dict[str, str]:
    return dict(
        re.findall(r"\b(?:let|var|constant)\s+(\w+)\s*:[^;=]+=\s*([^;]+);", source)
    )


def span(expr: str, fields: Spans) -> tuple[int, int]:
    if expr in fields:
        return fields[expr]
    match = re.fullmatch(r"(\w+)\[(\d+)(?::(\d+))?\]", expr)
    if match is None:
        raise ValueError(expr)
    name, top, bottom = match.groups()
    hi, lo = int(top), int(bottom or top)
    start, width = fields[name]
    assert 0 <= lo <= hi < width
    return start + lo, hi - lo + 1


def decode_values(decode: str, fields: Spans, mask: int, word: int):
    names = declarations(decode)

    def field(name: str, grouped: bool = True) -> int | str:
        start, count = span(name, fields)
        limit = (1 << count) - 1
        if (mask >> start) & limit == limit:
            return (word >> start) & limit
        expr = f"(word >> {start}) & {limit}" if start else f"word & {limit}"
        return f"({expr})" if grouped else expr

    def width(expr: str) -> int | str:
        if expr.isdecimal():
            return int(expr)
        if expr in names:
            return width(names[expr])
        if expr in fields:
            return field(expr)
        if cast := re.fullmatch(r"\((.+) as integer\{[\d.]+\}\)", expr):
            return width(cast[1])
        if cast := re.fullmatch(r"(.+) as integer\{[\d.]+\}", expr):
            return width(cast[1])
        if choice := re.fullmatch(
            r"if (\w+(?:\[\d+\])?) == '1' then (.+?) else (.+)", expr
        ):
            cond = field(choice[1])
            if isinstance(cond, int):
                return width(choice[2] if cond else choice[3])
            yes, no = width(choice[2]), width(choice[3])
            if yes == no:
                return yes
            return f"(if {cond}!=0 {{{yes}}}else{{{no}}})"
        if expr.endswith("-1"):
            n = width(expr[:-2])
            return n - 1 if isinstance(n, int) else f"({n} - 1)"
        if m := re.fullmatch(
            r"(UInt|LowestSetBitNZ|HighestSetBitNZ)\(([^()]+)\)", expr
        ):
            source = names.get(m[2], m[2])
            if "::" in source:
                value: int | str = 0
                for part in source.split("::"):
                    v = field(part)
                    _, count = span(part, fields)
                    if value == 0:
                        value = v
                    elif isinstance(value, int) and isinstance(v, int):
                        value = value << count | v
                    else:
                        value = f"(({value} << {count}) | {v})"
                v = value
            else:
                v = field(m[2])
            if m[1] == "UInt":
                return v
            if m[1] == "HighestSetBitNZ":
                return v.bit_length() - 1 if isinstance(v, int) else f"{v}.ilog2()"
            if isinstance(v, int):
                assert v != 0
                return (v & -v).bit_length() - 1
            return f"{v}.trailing_zeros()"
        if m := re.fullmatch(r"(.+?)\s*(<<|\+|\*|\bDIV\b)\s*(.+)", expr):
            a, b = width(m[1]), width(m[3])
            if isinstance(a, int) and isinstance(b, int):
                match m[2]:
                    case "<<":
                        return a << b
                    case "+":
                        return a + b
                    case "*":
                        return a * b
                    case _:
                        return a // b
            operator = "/" if m[2] == "DIV" else m[2]
            return f"({a} {operator} {b})"
        raise ValueError(f"unresolved field width: {expr}")

    return names, field, width


def constant(
    expr: str, names: dict[str, str], fields: Spans, mask: int, value: int
) -> int:
    expr = re.sub(r"\(([^()]*\([^()]*\)) as integer\{[\d.]+\}\)", r"\1", expr.strip())
    if expr.isdecimal():
        return int(expr)
    if expr in names:
        return constant(names[expr], names, fields, mask, value)
    if m := re.fullmatch(r"if (.+?) == '([01]+)' then (.+?) else (.+)", expr):
        choice = constant(m[1], names, fields, mask, value) == int(m[2], 2)
        return constant(m[3] if choice else m[4], names, fields, mask, value)
    if "+" in expr:
        return sum(constant(p, names, fields, mask, value) for p in expr.split("+"))
    if m := re.fullmatch(r"UInt\((.+)\)", expr):
        expr = m[1]
    start, width = span(expr, fields)
    bits = ((1 << width) - 1) << start
    if mask & bits != bits:
        raise ValueError(f"variable address scale: {expr}")
    return (value & bits) >> start


def word_slices(op: str) -> Iterator[tuple[str, int]]:
    for source in re.finditer(
        r"\b(\w+)\s*(?::\s*bits\(128\))?\s*=\s*(?:V\{(?:128)?\}|Q)\(([dnma])(?:>>1)?\);",
        op,
    ):
        variable = source[1]
        tail = op[source.end() :]
        # An assignment can still read the original value on its right-hand side.
        if update := re.search(rf"\b{variable}\s*=(?!=)([^;]*);", tail):
            tail = tail[: update.start()] + update[1]
        uses = re.findall(rf"\b{variable}\b(?:\[([^]]+)\])?", tail)
        if remove := re.search(rf"LSR\({variable}, (\d+)\)", tail):
            assert uses == [""]
            uses = [f"127:{remove[1]}"]
        if not uses or not all(re.fullmatch(r"\d+:\d+", u) for u in uses):
            continue
        bits = 0
        for use in uses:
            high, low = map(int, use.split(":"))
            bits |= ((1 << (high + 1)) - 1) ^ ((1 << low) - 1)
        if bits != (1 << 128) - 1:
            assert all(
                (bits >> (32 * i)) & 0xFFFFFFFF in (0, 0xFFFFFFFF) for i in range(4)
            )
            words = sum(((bits >> (32 * i)) & 1) << i for i in range(4))
            yield source[2], words
