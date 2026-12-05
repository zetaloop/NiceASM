import re
from xml.etree import ElementTree as ET

CLASSES = {
    "ldst_pos",
    "ldst_unscaled",
    "ldst_unpriv",
    "ldst_immpre",
    "ldst_immpost",
    "ldstpair_off",
    "ldstpair_pre",
    "ldstpair_post",
    "ldstnapair_offs",
    "ldst_regoff",
}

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


def constraints(source: str, names: dict[str, str], fields: Spans) -> str:
    # ConstrainUnpredictable is an execution choice. Only its triggering predicate is needed.
    predicates = re.findall(
        r"\bif\s+([^;\n]+?)\s+then\s+(?:(?:var|let)\s+\w+\s*:[^;=]+?=\s*|\w+\s*=\s*)ConstrainUnpredictable\(",
        source,
    )
    if len(predicates) != source.count("ConstrainUnpredictable("):
        raise ValueError("unsupported unpredictable constraint")
    parts: list[str] = []
    for expr in predicates:
        if expr.startswith("wback && "):
            if names["wback"] == "FALSE":
                continue
            assert names["wback"] == "TRUE"
            expr = expr.removeprefix("wback && ")

        def register(m: re.Match[str]) -> str:
            field = re.fullmatch(r"UInt\((\w+)\)", names[m[0]])
            assert field is not None
            start, width = fields[field[1]]
            return (
                f"((bits >> {start}) & {(1 << width) - 1})"
                if start
                else f"(bits & {(1 << width) - 1})"
            )

        parts.append(re.sub(r"\b[A-Za-z_]\w*\b", register, expr))
    return " || ".join(parts)


def addressing(
    fields: Spans,
    names: dict[str, str],
    mask: int,
    value: int,
) -> tuple[str, tuple[int, int] | None]:
    base, width = fields["Rn"]
    assert width == 5
    expr = names.get("offset")
    if expr:
        shift = 0
        if scaled := re.fullmatch(r"LSL\((.+),\s*([^,]+)\)", expr):
            expr, times = scaled.groups()
            shift = constant(times, names, fields, mask, value)
        field = re.fullmatch(r"(Sign|Zero)Extend\{\d*\}\((\w+)\)", expr)
        if field is None:
            raise ValueError(f"unsupported memory offset: {expr}")
        start, size = fields[field[2]]
        wb = names.get("wback", names.get("writeback", "FALSE"))
        post = names.get("postindex", "FALSE")
        mode = {
            ("FALSE", "FALSE"): "None",
            ("TRUE", "FALSE"): "Pre",
            ("TRUE", "TRUE"): "Post",
        }[wb, post]
        return (
            f"AddressForm::Immediate {{ base: {base}, start: {start}, width: {size}, shift: {shift}, signed: {str(field[1] == 'Sign').lower()}, writeback: Writeback::{mode} }}",
            None,
        )
    if "shift" in names and "extend_type" in names:
        assert names["extend_type"] == "DecodeRegExtend(option)"
        scale = names["shift"]
        if scaled := re.fullmatch(r"if S == '1' then (.+) else 0", scale):
            scale = scaled[1]
        shift = constant(scale, names, fields, mask, value)
        index, option, scaled_bit = (fields[k][0] for k in ("Rm", "option", "S"))
        ignored = (scaled_bit, 1) if shift == 0 else None
        return (
            f"AddressForm::Indexed {{ base: {base}, index: {index}, option: {option}, scaled: {scaled_bit}, shift: {shift} }}",
            ignored,
        )
    return f"AddressForm::Base({base})", None


def selection(
    row: ET.Element, columns: list[str], fields: Spans, decode: str
) -> tuple[int, int, tuple[tuple[int, int], ...]]:
    mask = value = 0
    exclusions = []
    for name, cell in zip(columns, row.findall("td[@class='bitfield']"), strict=True):
        pattern = (cell.text or "").strip()
        if not pattern:
            continue
        exclude = pattern.startswith("!= ")
        pattern = pattern.removeprefix("!= ")
        start, width = fields[name]
        assert len(pattern) == width
        bits = int("".join("0" if c == "x" else "1" for c in pattern), 2) << start
        ones = int(pattern.replace("x", "0"), 2) << start
        if exclude:
            exclusions.append((bits, ones))
        else:
            mask |= bits
            value |= ones
    for expr, bits in re.findall(
        r"\bif ([\w\[\]:]+) == '([01]+)' then EndOfDecode\(Decode_UNDEF\);", decode
    ):
        start, width = span(expr, fields)
        assert len(bits) == width
        if width == 1:
            mask |= 1 << start
            value |= (1 - int(bits)) << start
        else:
            exclusions.append((((1 << width) - 1) << start, int(bits, 2) << start))
    return mask, value, tuple(exclusions)
