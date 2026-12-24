import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from ..arm.decode import pattern
from ..arm.slot import Slot

if TYPE_CHECKING:
    from .forms import Form


def wire(form: Form, kind: str, field: str) -> str:
    lo = form.fields["V" + field]
    hi = form.fields[field.upper()]
    if kind == "Q":
        assert lo[1] == 4 and form.mask & 1 << lo[0]
        lo = lo[0] + 1, 3
    return "&" + str([lo, hi] if kind == "S" else [hi, lo])


def table(root: ET.Element, name: str, token: str):
    (entry,) = (
        e
        for e in root.findall("explanations/explanation")
        if e.findtext("symbol") == token
        and name in e.attrib["enclist"].upper().split(", ")
    )
    keys = [
        cell.text or ""
        for cell in entry.findall('.//thead/row/entry[@class="bitfield"]')
    ]
    assert keys and all(keys)
    for row in entry.findall(".//tbody/row"):
        fields = [cell.text or "" for cell in row.findall('entry[@class="bitfield"]')]
        label = row.findtext('entry[@class="symbol"]')
        if label == "RESERVED":
            continue
        assert label and all(fields)
        yield dict(zip(keys, fields, strict=True)), label


def enabled(form: Form, test: str) -> bool:
    if test == "to_arm_registers":
        test = "op == '1'"
    field, bits = test.split(" == ")
    pos, width = form.fields[field]
    mask = (1 << width) - 1
    assert form.mask >> pos & mask == mask
    return form.value >> pos & mask == int(bits.strip("'"), 2)


def source(form: Form, expr: str) -> list[tuple[int, int]]:
    if choice := re.fullmatch(r"if (.+) then (.+) else (.+)", expr):
        expr = choice[2] if enabled(form, choice[1]) else choice[3]
    if expr == "0":
        return []
    assert expr.startswith("UInt(") and expr.endswith(")")
    parts = []
    for piece in expr[5:-1].split("::"):
        match = re.fullmatch(r"(\w+)(?:\[(\d+)(?::(\d+))?\])?", piece)
        assert match
        pos, width = form.fields[match[1]]
        if match[2]:
            lo = int(match[3] or match[2])
            assert lo <= int(match[2]) < width
            pos += lo
            width = int(match[2]) - lo + 1
        parts.append((pos, width))
    return parts


def lane(form: Form, kind: str, field: str) -> Slot:
    if "opc1::opc2" in form.decode:
        reg = wire(form, kind, field)
        bits = [(form.fields["opc1"][0], 1)]
        pos, width = form.fields["opc2"]
        skip = (form.mask >> pos & ((1 << width) - 1)).bit_count()
        if skip < width:
            bits.append((pos + skip, width - skip))
    elif "LowestSetBit(imm4" in form.decode:
        reg = wire(form, kind, field)
        pos, width = form.fields["imm4"]
        skip = (form.mask >> pos & ((1 << width) - 1)).bit_count()
        bits = [(pos + skip, width - skip)]
    else:
        assert field == "m"
        values = dict(re.findall(r"let (m|index|i) : integer = ([^;]+);", form.decode))
        reg = "&" + str(source(form, values["m"]))
        bits = source(form, values.get("index") or values["i"])
    return Slot("Lane", f"(VReg::{kind}0,{reg},&{bits})")


def element_sizes(form: Form):
    for size in range(3):
        if "opc1::opc2" in form.decode:
            parts = {"opc1": ("1x", "0x", "0x")[size], "opc2": ("xx", "x1", "00")[size]}
        elif "LowestSetBit(imm4" in form.decode:
            parts = {"imm4": "x" * (3 - size) + "1" + "0" * size}
        else:
            assert "32 >> UInt(B::E)" in form.decode
            parts = {"B": str((2 - size) >> 1), "E": str((2 - size) & 1)}
        if "U" in form.fields and "opc1::opc2" in form.decode:
            for u, ty in enumerate(("S", "U") if size != 2 else ("",)):
                yield {**parts, "U": str(u)}, f"{ty}{8 << size}"
        else:
            yield parts, str(8 << size)


def amount(form: Form) -> Slot:
    pos, width = form.fields["imm6"]
    variable = ~(form.mask >> pos) & ((1 << width) - 1)
    assert variable and variable & (variable + 1) == 0
    wire = f"&[({pos},{variable.bit_length()})]"
    if " - esize;" in form.decode:
        return Slot("Imm", f"({wire},0)")
    assert " - UInt(" in form.decode
    return Slot("Fraction", f"({wire},{variable + 1})")


def shift_aliases(source: Path, mnemonics: list[str]) -> list[str]:
    lines = [
        "pub(super) fn shift_alias(self, amount:u64)->Option<Self>{match (self,amount) {"
    ]
    for name in mnemonics:
        if m := re.fullmatch(r"VSHLL_[SU](\d+)", name):
            lines.append(f"(Self::{name},{m[1]})=>Some(Self::VSHLL_I{m[1]}),")
    for page in ("vmovn", "vqmovn", "vorr_r"):
        for ref in ET.parse(source / f"{page}.xml").findall("alias_list/aliasref"):
            if ref.findtext("aliaspref") != "Never":
                continue
            xml = ET.parse(source / ref.attrib["aliasfile"])
            entry = xml.find("classes/iclass/encoding")
            assert entry is not None
            alias, target = [
                "".join(t.itertext()) for t in entry.findall(".//asmtemplate")
            ]
            assert alias.endswith("#0")
            name, base = alias.split("{")[0], target.split("{")[0]
            for m in mnemonics:
                if m.startswith(name + "_"):
                    op = base if base == "VORR" else base + m[len(name) :]
                    assert op in mnemonics
                    lines.append(f"(Self::{m},0)=>Some(Self::{op}),")
    lines.append("_=>None}}")
    return lines


def complements(source: Path) -> dict[str, tuple[str, int]]:
    aliases = {}
    for page in ("vbic_i", "vorr_i"):
        for ref in ET.parse(source / f"{page}.xml").findall("alias_list/aliasref"):
            xml = ET.parse(source / ref.attrib["aliasfile"])
            for entry in xml.findall("classes/iclass/encoding"):
                alias, base = [
                    "".join(t.itertext()) for t in entry.findall(".//asmtemplate")
                ]
                assert "#~<imm>" in base
                (size,) = re.findall(r"\.I(\d+)", alias)
                target = base.split("{")[0] + f"_I{size}"
                aliases[alias.split("{")[0] + f"_I{size}"] = (target, int(size))
    return aliases


def constraints(form: Form, checks: list[str]) -> str:
    tests = []
    for q in checks:
        if q == "n == 15 && CurrentInstrSet() != InstrSet_A32":
            if form.encoding != "Arm":
                tests.append(f"{form.register_value('n')} == 15")
            continue
        *gates, condition = q.split(" && ")
        if not all(enabled(form, test) for test in gates):
            continue
        # Instruction has no target CPU. Only field and IT constraints are intrinsic.
        if condition == "!IsFeatureImplemented(FEAT_PMULL)":
            continue
        for part in condition.split(" || "):
            if part == "cond != '1110'":
                tests.append("inst.fields >> 28 != 14")
            elif part == "InITBlock()":
                tests.append("inst.slot != ItSlot::Outside")
            elif part == "frac_bits < 0":
                if enabled(form, "sx == '0'"):
                    tests.append(
                        f"operand::read({form.wire('imm4', 'i')},inst.fields) > 16"
                    )
            elif part == "m == 31":
                assert form.fields["Vm"] == (0, 4) and form.fields["M"] == (5, 1)
                tests.append("inst.fields & 0x2f == 0x2f")
            else:
                left, right = part.split(" == ")
                tests.append(
                    f"{form.register_value(left)} == {form.register_value(right)}"
                )
    return " || ".join(tests)


def comparisons(source: Path, rows: list[Form]) -> dict[str, str]:
    aliases = {}
    for page in ("vcge_r", "vcgt_r", "vacge", "vacgt"):
        for ref in ET.parse(source / f"{page}.xml").findall("alias_list/aliasref"):
            xml = ET.parse(source / ref.attrib["aliasfile"])
            for entry in xml.findall("classes/iclass/encoding"):
                alias, base = [
                    "".join(t.itertext()).split("{")[0]
                    for t in entry.findall(".//asmtemplate")
                ]
                source_name = entry.attrib["name"].removeprefix(alias + "_").upper()
                for f in rows:
                    if f.name.startswith(source_name + "_"):
                        assert f.mnemonic.startswith(base + "_")
                        aliases[alias + f.mnemonic[len(base) :]] = f.mnemonic
    return aliases


def project(form: Form, root: ET.Element):
    name = form.template.split()[0].replace("{<c>}", "").replace("{<q>}", "")
    if "opc1::opc2" in form.decode:
        name = name.replace("{.", ".").removesuffix("}")
    if "{.<dt>}" in name:
        explanations = root.find("explanations")
        assert explanations is not None
        assert "ignored by assemblers" in " ".join(
            "".join(explanations.itertext()).split()
        )
        name = name.replace("{.<dt>}", "")
    form.optional = bool(re.search(r"\{<[SDQ]d>, \}", form.template))
    if "<Sm1>" in form.template:
        assert "m2 : integer = m + 1" in form.decode
    if check := re.search(r"if size != '([01]+)' then Undefined\(\)", form.decode):
        pos, width = form.fields["size"]
        assert width == len(check[1])
        mask, value = pattern(check[1], pos)
        assert not (value ^ form.value) & form.mask & mask
        form.mask |= mask
        form.value |= value
    if check := re.search(
        r"(?:if | \|\| )Q (==|!=) '([01])' then Undefined\(\)", form.decode
    ):
        bit = 1 << form.fields["Q"][0]
        required = (check[1] == "!=") == (check[2] == "1")
        assert not form.mask & bit or bool(form.value & bit) == required
        form.mask |= bit
        if required:
            form.value |= bit
    for field in re.findall(r"<Q([dnm])>", form.template):
        assert f"V{field}[0] == '1'" in form.decode
        form.mask |= 1 << form.fields["V" + field][0]
    if "imm4[3] == '1' then Undefined()" in form.decode and enabled(form, "Q == '0'"):
        form.mask |= 8 << form.fields["imm4"][0]
    if "<rotate>" in form.template:
        angles = {
            int(v["rot"], 2): int(a) for v, a in table(root, form.name, "<rotate>")
        }
        assert angles in ({0: 90, 1: 270}, {0: 0, 1: 90, 2: 180, 3: 270})
    if "shift_amount : integer = esize;" in form.decode:
        assert "size == '11'" in form.decode and "8 << UInt(size)" in form.decode
        pos, width = form.fields["size"]
        for size in range((1 << width) - 1):
            suffix = f"_I{8 << size}"
            yield replace(
                form,
                name=form.name + suffix,
                mnemonic=form.mnemonic + suffix,
                mask=form.mask | 3 << pos,
                value=form.value | size << pos,
            )
        return
    variants = [(name, form.mask, form.value)]
    if 'See("VMOVL")' in form.decode:
        pos, width = form.fields["imm6"]
        sign = form.fields["U"][0]
        for length in range(3, width):
            size = 1 << length
            low = (size - 1) << pos
            fixed = (((1 << width) - 1) << pos) & ~low
            for u, ty in enumerate("SU"):
                suffix = f"_{ty}{size}"
                yield replace(
                    form,
                    name=form.name + suffix,
                    mnemonic=form.mnemonic + suffix,
                    mask=form.mask | fixed | 1 << sign,
                    value=form.value | size << pos | u << sign,
                    excluded=[*form.excluded, (low, 0)],
                )
        return
    if "src_unsigned : boolean = (U == '1' && op == '1')" in form.decode and enabled(
        form, "op == '0'"
    ):
        assert enabled(form, "U == '1'")
        name = name.replace("<type>", "S")
        variants = [(name, form.mask, form.value)]
    for token in re.findall(r"<\w+>", name):
        choices = []
        rows = (
            element_sizes(form)
            if form.group in {"movsimdgp", "simd_dup_el", "simd2reg_dup", "simd_dup_sc"}
            else table(root, form.name, token)
        )
        for fields, label in rows:
            mask = value = 0
            for k, bits in fields.items():
                pos, width = form.fields[k]
                assert len(bits) == width
                m, v = pattern(bits, pos)
                mask |= m
                value |= v
            for spelling, fixed, word in variants:
                if not (word ^ value) & mask & fixed:
                    choices.append(
                        (spelling.replace(token, label), fixed | mask, word | value)
                    )
        assert choices, form.name
        variants = choices
    for spelling, mask, value in variants:
        if "64 - UInt(imm6)" in form.decode:
            pos, _ = form.fields["imm6"]
            # Half precision excludes imm6=10xxxx, leaving just four fraction bits.
            prefix = 0b110000 if value >> form.fields["op"][0] & 2 == 0 else 0b100000
            mask |= prefix << pos
            value |= prefix << pos
        mnemonic = spelling.replace(".", "_")
        suffix = (
            "_" + mnemonic[len(form.mnemonic) :].lstrip("_")
            if len(variants) > 1
            else ""
        )
        yield replace(
            form, name=form.name + suffix, mnemonic=mnemonic, mask=mask, value=value
        )
