import json
import re
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from . import aarch64_storage
from .aarch64_alias import Alias, condition, document
from .aarch64_decode import pattern
from .aarch64_memory import Spans, span
from .aarch64_sysop import operations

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


def registers(
    rows: list[dict], accessors: list[tuple[str, dict, int]]
) -> list[tuple[int, str, int]]:
    entries: dict[tuple[int, str], int] = {}
    directions = {
        "A64.MRS": 1,
        "A64.MRRS": 1,
        "A64.MSRregister": 2,
        "A64.MSRRregister": 2,
    }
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
                        accessors.append((name.upper(), accessor, i))
                        entries[key] = entries.get(key, 0) | permission
    shared = {}
    result = []
    for (raw, name), access in sorted(entries.items()):
        assert not shared.get(raw, 0) & access, (raw, name)
        shared[raw] = shared.get(raw, 0) | access
        result.append((raw, name, access))
    assert len({name.upper() for _, name, _ in result}) == len(result) <= 0x8000
    return result


def field_variant(name: str) -> str:
    words = re.findall(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z][a-z]+", name)
    assert "".join(words) == name
    return "".join(w.capitalize() for w in words)


def pstate(rows: list[dict]) -> list[str]:
    fields = []
    for row in rows:
        for accessor in row.get("accessors", ()):
            if accessor.get("name") != "A64.MSRimmediate":
                continue
            for entry in accessor["encoding"]:
                pieces = entry["encodings"]
                assert (
                    pieces["op0"]["value"] == "'00'"
                    and pieces["CRn"]["value"] == "'0100'"
                )
                selector = "".join(
                    pieces[k]["value"].strip("'") if k in pieces else "x" * w
                    for k, w in zip(FIELDS[1:], (3, 4, 4, 3), strict=True)
                )
                mask, bits = pattern(selector, 5)
                name = entry["asmvalue"]
                variant = field_variant(name)
                fields.append((variant, name, row["name"].upper(), bits, mask))
    assert len(set(f[0] for f in fields)) == len(fields)
    grid = {}
    indices = []
    for opcode in range(64):
        row = []
        for crm in range(16):
            word = (opcode >> 3) << 16 | 4 << 12 | crm << 8 | (opcode & 7) << 5
            hits = [v for v, _, _, bits, mask in fields if word & mask == bits]
            assert len(hits) <= 1
            row.append(f"Some(PstateField::{hits[0]})" if hits else "None")
        indices.append(grid.setdefault(tuple(row), len(grid)))
    return [
        "#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)] #[repr(u8)] pub enum PstateField {",
        *(f"{variant}," for variant, *_ in fields),
        "}",
        "impl PstateField { pub const fn name(self)->&'static str {match self {",
        *(f'Self::{v}=>"{name}",' for v, name, *_ in fields),
        "}}",
        "pub(crate) fn from_spelling(s:&str,op:Mnemonic)->Option<Self>{[",
        *(f"Self::{v}," for v, *_ in fields),
        "].into_iter().find(|f| f.spelling(op).eq_ignore_ascii_case(s))}",
        "pub const fn register(self)->SysReg {match self {",
        *(f"Self::{v}=>SysReg::{reg}," for v, _, reg, _, _ in fields),
        "}}",
        "pub(crate) const fn encoding(self)->(u32,u32) {match self {",
        *(f"Self::{v}=>({bits:#x},{mask:#x})," for v, _, _, bits, mask in fields),
        "}}",
        "pub(crate) const fn read(word:u32)->Option<Self> {",
        f"const ROW:[u8;64]={indices};",
        f"const FIELDS:[[Option<PstateField>;16];{len(grid)}]=[{','.join('[' + ','.join(row) + ']' for row in grid)}];",
        "let opcode=((word>>13)&56)|((word>>5)&7); FIELDS[ROW[opcode as usize]as usize][((word>>8)&15)as usize]",
        "}}",
    ]


def pstate_aliases(
    source: Path, base: ET.Element, code: str, fields: Spans, mask: int, value: int
) -> tuple[Alias, ...]:
    aliases = []
    for ref in base.findall("alias_list/aliasref"):
        doc = document(source / ref.attrib["aliasfile"])
        enc = doc.find("classes/iclass/encoding")
        assert enc is not None
        name = enc.find("docvars/docvar[@key='alias_mnemonic']")
        equivalent = enc.find("equivalent_to/asmtemplate")
        assert name is not None and equivalent is not None
        number = int("".join(equivalent.itertext()).split("#")[1])
        args = f"Operand::Immediate({number})"
        options = {}
        table = doc.find("explanations/explanation/definition//tgroup")
        assert table is not None
        start, width = span(
            table.findtext("thead/row/entry[@class='bitfield']", ""), fields
        )
        for row in table.findall("tbody/row"):
            symbol = row.findtext("entry[@class='symbol']")
            assert symbol is not None
            if symbol == "RESERVED":
                continue
            description = row.find("entry[@class='description']")
            assert description is not None
            match = re.search(
                r"Maps to <pstatefield> (\w+)\.", "".join(description.itertext())
            )
            assert match
            raw = row.findtext("entry[@class='bitfield']", "")
            assert len(raw) == width
            options[symbol] = (
                f"super::PstateField::{field_variant(match[1])}",
                int(raw, 2) << start,
            )
        absent = options.pop("[absent]")
        field_read = "Slot::Pstate.read(inst)"
        prefix = condition(ref.findtext("aliaspref", ""), fields, mask, value)
        for count, selected in ((0, [absent]), (1, list(options.values()))):
            allowed = " | ".join(f for f, _ in selected)
            values = " | ".join(hex(v) for _, v in selected)
            matched = f"matches!(bits & {((1 << width) - 1) << start:#x}, {values})"
            aliases.append(
                Alias(
                    name.attrib["value"],
                    code.upper(),
                    f"{prefix} && {matched}",
                    (field_read,) * count,
                    ("ops[0]" if count else f"Operand::Pstate({absent[0]})", args),
                    (
                        f"if !matches!(ops[0],Operand::Pstate({allowed})) {{return Err(Error::Operand);}}",
                    )
                    if count
                    else (),
                    tuple((field, symbol) for symbol, (field, _) in options.items())
                    if count
                    else (),
                )
            )
    return tuple(aliases)


def text_table(function: str, names: list[str]) -> list[str]:
    offsets = [0]
    for name in names:
        offsets.append(offsets[-1] + len(name.encode()))
    width = 16 if offsets[-1] < 65536 else 32
    return [
        f"pub(crate) fn {function}(index:u16)->&'static str{{const TEXT:&str={json.dumps(''.join(names))};",
        f"static OFFSETS:[u{width};{len(offsets)}]={offsets}; let i=usize::from(index);&TEXT[OFFSETS[i]as usize..OFFSETS[i+1]as usize]}}",
    ]


@dataclass
class System:
    descriptions: list[dict]
    names: list[str]
    accessors: list[tuple[str, dict, int]]
    ops: list[tuple[int, str, str, str]]
    operations: dict[int, dict]


def generate(source: Path, isa: Path, output: Path) -> System:
    with source.open(encoding="utf-8") as f:
        descriptions = json.load(f)
    accessors: list[tuple[str, dict, int]] = []
    rows = registers(descriptions, accessors)
    primary = []
    aliases = []
    for row in rows:
        if primary and primary[-1][0] == row[0]:
            aliases.append(row)
        else:
            primary.append(row)
    rows = primary + aliases
    names = [name for _, name, _ in rows]
    selectors = [s for s, _, _ in rows]
    directory = [0] * 512
    readable = [0]
    writable = [0]
    starts = [0]
    for i, (raw, _, access) in enumerate(primary):
        page = (raw & 0x7FFF) >> 6
        if not directory[page]:
            directory[page] = len(starts)
            readable.append(0)
            writable.append(0)
            starts.append(i)
        bit = 1 << (raw & 63)
        if access & 1:
            readable[-1] |= bit
        if access & 2:
            writable[-1] |= bit
    out = [
        "use super::super::{Mnemonic,SysOp,SysReg,system::RegisterUse};",
        "impl SysReg {",
    ]
    out.extend(
        f"pub const {name.upper()}: Self = Self({i});" for i, name in enumerate(names)
    )
    out.extend(
        [
            "}",
            f"pub(crate) static REGISTERS:[u16;{len(rows)}]={selectors};",
            f"pub(crate) static ACCESS:[u8;{len(rows)}]={[a for _, _, a in rows]};",
            f"pub(crate) static PAGES:[u{8 if len(starts) <= 256 else 16};{len(directory)}]={directory};",
            f"pub(crate) static READABLE:[u64;{len(readable)}]={readable};",
            f"pub(crate) static WRITABLE:[u64;{len(writable)}]={writable};",
            f"pub(crate) static STARTS:[u16;{len(starts)}]={starts};",
            "pub(crate) const fn alternate(raw:u16,access:u8)->SysReg {match raw {",
            *(
                f"{raw} if access & {a} == access => SysReg({i}),"
                for i, (raw, _, a) in enumerate(aliases, len(primary))
            ),
            "_=>SysReg(raw),}}",
            *text_table("name", names),
        ]
    )
    out.extend(pstate(descriptions))
    symbols = [n.upper() for n in names]
    bindings = aarch64_storage.routes(accessors, set(symbols))
    out.extend(aarch64_storage.emit(bindings, symbols))
    op_accessors: dict[int, dict] = {}
    ops = operations(descriptions, isa, op_accessors)
    out.append("impl SysOp {")
    out.extend(
        f"pub const {g + '_' + n if n else g}:Self=Self({i});"
        for i, (_, g, n, _) in enumerate(ops)
    )
    out.extend(
        [
            "}",
            f"pub(crate) static OPERATIONS:[u16;{len(ops)}]={[k for k, *_ in ops]};",
            f"pub(crate) static SPELLINGS:[(Mnemonic,RegisterUse);{len(ops)}]=[{','.join(f'(Mnemonic::{g},RegisterUse::{u})' for _, g, _, u in ops)}];",
            *text_table("operation_name", [n or g for _, g, n, _ in ops]),
        ]
    )
    output.write_text("\n".join(out), encoding="utf-8")
    return System(descriptions, symbols, accessors, ops, op_accessors)
