import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET

from . import aarch64_float, names
from .aarch64_system import value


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
            var = access.get("index_variable", "")
            for entry in access["encoding"]:
                for span in access.get("indexes", ({"start": 0, "width": 1},)):
                    for i in range(span["start"], span["start"] + span["width"]):
                        label = entry["asmvalue"].replace(f"<{var}>", str(i))
                        yield label, pair, direction, entry["encodings"], var, i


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


def generate(source: Path, registers: Path) -> list[str]:
    by_name: dict[str, list[int]] = {}
    by_selector: dict[int, list[int]] = {}
    ids: dict[str, int] = {}
    descriptions = json.loads(registers.read_bytes())
    for label, pair, direction, encoding, var, i in accesses(descriptions):
        raw = selector(encoding, var, i, pair)
        index = ids.setdefault(label, len(ids))
        row = by_name.setdefault(label, [0, 0, 0])
        assert row[pair] in (0, raw)
        row[pair] = raw
        row[2] |= 1 << (2 * pair + direction)
        names_for_access = by_selector.setdefault(raw, [raw, raw])
        assert names_for_access[direction] in (raw, index)
        names_for_access[direction] = index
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
        "pub fn name(self)->Option<&'static str>{(self.0<Self::FP).then(|| Self::NAMES.get(self.0 as usize))}}"
    )
    lines.append(f"pub(super) const FP_ACCESS:[u16;2]={valid};")
    fpscr = aarch64_float.fields(descriptions, "FPSCR", state="AArch32")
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
