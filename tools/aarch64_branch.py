import re

from .aarch64_memory import Spans


def expansion(group: str, decode: str, fields: Spans, value: int) -> str:
    def shifted(name: str, operator: str, bits: int) -> str:
        return f"({name} {operator} {bits})" if bits else name

    if group == "condbranch":
        start, width = fields["cond"]
        assert width == 4
        return f"if {shifted('word', '>>', start)} & 14 == 14 {{Long::Direct}} else {{Long::Skip(word ^ {1 << start})}}"
    if group in {"compbranch", "testbranch"}:
        start, width = fields["op"]
        assert width == 1
        return f"Long::Skip(word ^ {1 << start})"
    if group not in {"compbranch_regs", "compbranch_regs2", "compbranch_imm"}:
        return ""
    start, width = fields["cc"]
    rules = {
        int(key, 2): (op, unsigned)
        for key, op, unsigned in re.findall(
            r"when '([01]+)' => op = Cmp_(\w+); unsigned = (TRUE|FALSE);", decode
        )
    }
    cc = (value >> start) & ((1 << width) - 1)
    op, unsigned = rules[cc]
    immediate = group == "compbranch_imm"
    other = {
        "EQ": "NE",
        "NE": "EQ",
        "GT": "LT" if immediate else "GE",
        "LT": "GT",
        "GE": "GT",
    }[op]
    (reverse,) = (key for key, rule in rules.items() if rule == (other, unsigned))
    inverted = f"word ^ {(cc ^ reverse) << start:#x}"
    if op in {"EQ", "NE"}:
        return f"Long::Skip({inverted})"
    if immediate:
        field, n = fields["imm6"]
        limit = (1 << n) - 1
        # x > k and x < k+1 are complements; the inverse must fit the same immediate field.
        end, change = (limit, "+") if op == "GT" else (0, "-")
        return f"if (word >> {field}) & {limit} == {end} {{Long::Taken}} else {{Long::Skip(({inverted}) {change} {1 << field:#x})}}"
    left, n = fields["Rt"]
    right, m = fields["Rm"]
    assert n == m
    return f"{{let swap=({shifted('word', '>>', left)} ^ {shifted('word', '>>', right)}) & {(1 << n) - 1}; Long::Skip({inverted} ^ {shifted('swap', '<<', left)} ^ {shifted('swap', '<<', right)})}}"
