import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from xml.etree import ElementTree as ET

from .. import names
from ..arm import trace
from ..arm.requirements import Groups, both, condition, either, extent
from ..arm.system import register_fields, sync_fields, value
from . import requirements

if TYPE_CHECKING:
    from .forms import Form


def fields(pair: bool) -> tuple[str, ...]:
    return (
        ("coproc", "opc1", "CRm") if pair else ("coproc", "opc1", "CRn", "CRm", "opc2")
    )


def accesses(registers: list[dict]):
    for reg in registers:
        if reg.get("state") != "AArch32":
            continue
        for access in reg["accessors"]:
            op = access["name"].removeprefix("A32.")
            if op not in ("MRC", "MCR", "MRRC", "MCRR"):
                continue
            pair = len(op) == 4
            direction = int(op.startswith("MC"))
            usage = system_access(reg, access, direction)
            required = both(condition(reg["condition"]), condition(access["condition"]))
            var = access.get("index_variable", "")
            for entry in access["encoding"]:
                for span in access.get("indexes", ({"start": 0, "width": 1},)):
                    for i in range(span["start"], span["start"] + span["width"]):
                        label = entry["asmvalue"].replace(f"<{var}>", str(i))
                        raw = selector(entry["encodings"], var, i, pair)
                        yield (
                            label,
                            pair,
                            direction,
                            raw,
                            usage,
                            both(required, extent(access, i)),
                        )

    # Consecutive identities let both halves report bits in the low selector's storage.
    for reg in trace.registers():
        for high in range(1 + reg.doubleword):
            name = reg.name + ("_HI" if high else "")
            raw = reg.selector + (high << 3)
            for write in range(2):
                if "RW"[write] not in reg.access:
                    continue
                bits = reg.mask(bool(write))
                if high and bits not in ("Address", "Data"):
                    # The access exists even when every bit is RES0.
                    bits = 0
                if isinstance(bits, str):
                    role = f"Trace(crate::arm::trace::Width::{bits},{str(bool(high)).lower()})"
                    mask = 0xFFFFFFFF << (high * 32)
                else:
                    role = "Register"
                    mask = 0 if high else bits
                levels = 0b1110 if reg.required else 0
                optional = levels if reg.optional(bool(write)) else 0
                usage = Usage(mask, levels, 0, optional, role, "Always")
                yield name, False, write, raw, usage, reg.requirements(write)


def selector(encoding: dict, var: str, index: int, pair: bool) -> int:
    raw = 0
    widths = (4, 4, 4) if pair else (4, 3, 4, 4, 3)
    for field, width in zip(fields(pair), widths, strict=True):
        part = value(encoding[field], var, index)
        assert 0 <= part < 1 << width
        raw = raw << width | part
    # The high three bits of p14/p15 are fixed. Use them to distinguish field layouts.
    bits = 9 if pair else 15
    assert raw >> bits == 7
    return (raw & ((1 << bits) - 1)) | (0x4000 if pair else 0x8000)


def actions(node: dict) -> Iterator[dict]:
    if node["_type"] != "Accessors.Permission.SystemAccess":
        yield node
    elif isinstance(node["access"], list):
        for branch in node["access"]:
            yield from actions(branch)
    else:
        yield from actions(node["access"])


def levels(cond: dict) -> int:
    if cond.get("op") == "&&":
        return levels(cond["left"]) & levels(cond["right"])
    if cond.get("name") == "IsHighestEL":
        return 0b1110
    left = cond.get("left", {})
    if [v.get("value") for v in left.get("values", [])] == ["PSTATE", "EL"]:
        right = cond["right"]
        assert cond["op"] in ("==", "!=", "IN")
        selected = sum(
            1 << int(v["value"].removeprefix("EL"))
            for v in right.get("values", [right])
        )
        return selected ^ 15 if cond["op"] == "!=" else selected
    return 0b1111


class Usage(NamedTuple):
    mask: int
    levels: int
    indirect: int
    optional: int
    role: str
    el3: str

    def merge(self, other: Usage) -> Usage:
        assert self.role == other.role and self.el3 == other.el3
        return Usage(
            self.mask | other.mask,
            self.levels | other.levels,
            self.indirect | other.indirect,
            self.optional | other.optional,
            self.role,
            self.el3,
        )


def system_access(reg: dict, access: dict, write: int) -> Usage:
    mask = 0
    for layout in reg["fieldsets"]:
        for field in layout["values"]:
            if field["_type"] != "Fields.Reserved":
                for span in field["rangeset"]:
                    mask |= ((1 << span["width"]) - 1) << span["start"]

    # Project the transfer, not the permission checks or traps preceding it.
    branches = access["access"]["access"]
    permitted = indirect = optional = 0
    calls: set[str] = set()
    el3 = "Always"
    for branch in branches:
        cond = branch["condition"]
        active = levels(cond)
        if active == 8 and isinstance(branch["access"], list):
            first = branch["access"][0]
            check, result = first["condition"], first["access"]
            if isinstance(result, dict) and result.get("name") == "Undefined":
                if check.get("left", {}).get("value") == {
                    "name": "SCR",
                    "field": "NS",
                    "instance": None,
                    "state": "AArch32",
                    "slices": None,
                }:
                    assert check["op"] == "==" and check["right"]["value"] == "'0'"
                    el3 = "NonSecureBank"
                if check.get("expr", {}).get("name") == "EL2Enabled":
                    assert check["op"] == "!"
                    el3 = "El2Enabled"
        sources = set()
        for action in actions(branch):
            op = action.get("name", action["_type"])
            if (
                op in ("Undefined", "Halt", "ConstrainUnpredictableProcedure")
                or "Trap" in op
            ):
                continue
            calls.add(op)
            permitted |= active
            if op in ("AST.Return", "ExecuteAsNOP"):
                optional |= active
            if op == "AST.Assignment":
                field = action["var" if write else "val"]
                while field["_type"] == "AST.SquareOp":
                    field = field["var"]
                name = field.get("name")
                if name == "Zeros":
                    optional |= active
                elif name:
                    sources.add(name.removesuffix("_NS").removesuffix("_S"))
        if len(sources) > 1:
            indirect |= active
    assert permitted
    if "AST.Assignment" in calls or any(c.startswith("Write_") for c in calls):
        role = "Register"
    elif "AArch32_AT" in calls:
        role = "Translate"
    else:
        assert access["name"] == "A32.MCR"
        role = "Operation"
    return Usage(mask, permitted, indirect, optional, role, el3)


def generate(source: Path, registers: Path, forms: list[Form]) -> list[str]:
    by_name: dict[str, list[int]] = {}
    by_selector: dict[int, list[int]] = {}
    ids: dict[str, int] = {}
    descriptions = json.loads(registers.read_bytes())
    uses: dict[tuple[str, int], Usage] = {}
    hardware: dict[str, list[Groups]] = {}
    for label, pair, direction, raw, usage, required in accesses(descriptions):
        key = label, direction
        previous = uses.get(key)
        uses[key] = usage if previous is None else previous.merge(usage)
        index = ids.setdefault(label, len(ids))
        row = by_name.setdefault(label, [0, 0, 0])
        assert row[pair] in (0, raw)
        row[pair] = raw
        row[2] |= 1 << (2 * pair + direction)
        choices = hardware.setdefault(label, [()] * 4)
        pos = 2 * pair + direction
        choices[pos] = either(choices[pos], required)
        names_for_access = by_selector.setdefault(raw, [raw, raw])
        assert names_for_access[direction] in (raw, index)
        names_for_access[direction] = index
    profiles = {v: i for i, v in enumerate(dict.fromkeys(uses.values()))}
    records = [
        [profiles[uses[n, d]] if (n, d) in uses else 0 for d in range(2)] for n in ids
    ]
    fp = {}
    for reg in descriptions:
        for access in reg.get("accessors", ()):
            if access.get("name") not in ("A32.VMRS", "A32.VMSR"):
                continue
            write = access["name"] == "A32.VMSR"
            for entry in access["encoding"]:
                bits = value(entry["encodings"]["reg"], "", 0)
                fp[write, bits] = entry["asmvalue"]
    valid = []
    for write, page in enumerate(("vmrs", "vmsr")):
        xml = ET.parse(source / f"{page}.xml")
        valid.append(0)
        for row in xml.findall('.//table[@class="valuetable"]//tbody/row'):
            name = row.findtext('entry[@class="symbol"]')
            if name == "UNPREDICTABLE":
                continue
            field = row.findtext("entry")
            assert name and field
            bits = int(field, 2)
            assert fp.pop((write, bits)) == name
            valid[write] |= 1 << bits
            raw = 0x2000 | bits
            index = ids.setdefault(name, len(ids))
            record = by_name.setdefault(name, [raw, 0, 0])
            assert record[0] == raw
            record[2] |= 1 << write
            by_selector.setdefault(raw, [raw, raw])[write] = index
    assert not fp and len(ids) < 0x2000
    lines = ["impl SysReg {"]
    for name, index in ids.items():
        lines.append(f"pub const {name.upper().replace('-', '_')}:Self=Self({index});")
    lines.append(names.lookup(list(ids), "Self(i)"))
    lines.append(
        "pub fn name(self)->Option<&'static str>{(self.0<Self::FP).then(|| Self::spelling_at(self.0 as usize))}}"
    )
    lines.append(f"pub(super) const FP_ACCESS:[u16;2]={valid};")
    lines.extend(sync_fields(descriptions, aarch32=True))
    lines.extend(requirements.generate(forms, list(hardware.values()), descriptions))
    fpscr = register_fields(descriptions, "FPSCR", state="AArch32")
    lines.append(
        f"pub(super) const FP_VECTOR_MODE:u32={fpscr['Len'] | fpscr['Stride']:#x};"
    )
    lines.append("pub(super) mod fpscr {")
    lines.append(f"pub const QC:u32={fpscr['QC']:#x};")
    for name in (
        "AHP",
        "DN",
        "FZ",
        "FZ16",
        "RMode",
        "IOC",
        "DZC",
        "OFC",
        "UFC",
        "IXC",
        "IDC",
    ):
        lines.append(f"pub const {name.upper()}:u32={fpscr[name]:#x};")
    shift = fpscr["IOE"].bit_length() - fpscr["IOC"].bit_length()
    for name in ("IO", "DZ", "OF", "UF", "IX", "ID"):
        assert fpscr[name + "C"] << shift == fpscr[name + "E"]
    lines.append(f"pub const ENABLE:u32={shift};")
    lines.append("}")
    lines.append(f"pub(super) static SYSTEM_USAGE:[[u8;2];{len(records)}]={records};")
    lines.append(
        f"pub(super) static SYSTEM_RULES:[effects::SystemAccess;{len(profiles)}]=["
    )
    for bits, permitted, indirect, optional, role, el3 in profiles:
        lines.append(
            f"effects::SystemAccess{{mask:{bits:#x},levels:{permitted},indirect:{indirect},optional:{optional},role:effects::SystemRole::{role},el3:effects::El3Access::{el3}}},"
        )
    lines.append("];")
    lines.append(
        f"pub(super) static SYSTEM_FIELDS: [[u16;2];{len(ids)}] = {[r[:2] for r in by_name.values()]};"
    )
    lines.append(
        f"pub(super) static SYSTEM_ACCESS: [u8;{len(ids)}] = {[r[2] for r in by_name.values()]};"
    )
    rows = [[raw, *access] for raw, access in sorted(by_selector.items())]
    lines.append(f"pub(super) static SYSTEM_NAMES: [[u16;3];{len(rows)}] = {rows};")
    shared = ET.parse(source / "shared_pseudocode.xml")
    node = shared.find(
        ".//ps[@name='aarch32/functions/system/AArch32_SysRegReadCanWriteAPSR']/pstext"
    )
    assert node is not None
    body = " ".join("".join(node.itertext()).split())
    positions = {
        k: (int(lo), int(hi) - int(lo) + 1)
        for k, hi, lo in re.findall(
            r"(\w+) : integer\{\} = UInt\(instr\[(\d+):(\d+)\]\)", body
        )
    }
    positions["cp_num"] = (8, 4)
    checks = re.findall(r"(\w+) == (\d+)", body)
    assert len(checks) == len(positions) == 5
    mask = sum(((1 << positions[k][1]) - 1) << positions[k][0] for k, _ in checks)
    word = sum(int(n) << positions[k][0] for k, n in checks)
    lines.append(
        f"pub(super) fn apsr_source(word:u32)->bool{{word & {mask:#x} == {word:#x}}}"
    )
    return lines
