import json
import re
from pathlib import Path

FIELDS = ("op0", "op1", "CRn", "CRm", "op2")


def value(node: dict, variable: str, index: int) -> int:
    expr = node["value"]
    if node["_type"] == "Values.EquationValue":
        assert expr == variable
        (part,) = node["slice"]
        return index >> part["start"] & ((1 << part["width"]) - 1)
    parts = re.findall(r"'[01]+'|\w+\[\d+(?::\d+)?\]", expr)
    assert ":".join(parts) == expr
    result = 0
    for part in parts:
        if part.startswith("'"):
            literal = part.strip("'")
            result = result << len(literal) | int(literal, 2)
        else:
            m = re.fullmatch(r"(\w+)\[(\d+)(?::(\d+))?\]", part)
            assert m is not None and m[1] == variable
            end, start = int(m[2]), int(m[3] or m[2])
            width = end - start + 1
            result = result << width | (index >> start & ((1 << width) - 1))
    return result


def registers(source: Path) -> list[tuple[int, str, int]]:
    entries: dict[tuple[int, str], int] = {}
    directions = {
        "A64.MRS": 1,
        "A64.MRRS": 1,
        "A64.MSRregister": 2,
        "A64.MSRRregister": 2,
    }
    with source.open(encoding="utf-8") as f:
        rows = json.load(f)
    for row in rows:
        if row.get("state") != "AArch64":
            continue
        for accessor in row.get("accessors", ()):
            permission = directions.get(accessor.get("name", ""))
            if permission is None:
                continue
            variable = accessor.get("index_variable", "")
            ranges = accessor.get("indexes", ({"start": 0, "width": 1},))
            for entry in accessor["encoding"]:
                for bounds in ranges:
                    for i in range(bounds["start"], bounds["start"] + bounds["width"]):
                        name = entry["asmvalue"].replace(f"<{variable}>", str(i))
                        if "<" in name:
                            # Generic S<...> accessors describe numeric selectors.
                            assert re.fullmatch(r"S\d+_<op1>_C<Cn>_C<Cm>_<op2>", name)
                            continue
                        raw = 0
                        for field, width in zip(FIELDS, (2, 3, 4, 4, 3), strict=True):
                            n = value(entry["encodings"][field], variable, i)
                            assert 0 <= n < 1 << width
                            raw = raw << width | n
                        assert raw & 0x8000
                        key = raw, name
                        entries[key] = entries.get(key, 0) | permission
    shared = {}
    result = []
    for (raw, name), access in sorted(entries.items()):
        assert not shared.get(raw, 0) & access, (raw, name)
        shared[raw] = shared.get(raw, 0) | access
        result.append((raw, name, access))
    assert len({name.upper() for _, name, _ in result}) == len(result) <= 0x8000
    return result


def generate(source: Path, output: Path) -> None:
    rows = registers(source)
    names = [name for _, name, _ in rows]
    offsets = [0]
    for name in names:
        offsets.append(offsets[-1] + len(name.encode()))
    width = 16 if offsets[-1] < 65536 else 32
    out = ["use super::super::SysReg;", "impl SysReg {"]
    out.extend(
        f"pub const {name.upper()}: Self = Self({i});" for i, name in enumerate(names)
    )
    out.extend(
        [
            "}",
            f"pub(crate) static REGISTERS:[(u16,u8);{len(rows)}]=[{','.join(f'({bits},{a})' for bits, _, a in rows)}];",
            f"pub(crate) fn name(index:u16)->&'static str{{const TEXT:&str={json.dumps(''.join(names))};",
            f"static OFFSETS:[u{width};{len(offsets)}]={offsets}; let i=usize::from(index);&TEXT[OFFSETS[i]as usize..OFFSETS[i+1]as usize]}}",
        ]
    )
    output.write_text("\n".join(out), encoding="utf-8")
