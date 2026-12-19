import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from .aarch64_decode import pattern

if TYPE_CHECKING:
    from .aarch32 import Form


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


def constraints(form: Form, checks: list[str]) -> str:
    tests = []
    for q in checks:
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
    for token in re.findall(r"<\w+>", name):
        choices = []
        for fields, label in table(root, form.name, token):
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
        mnemonic = spelling.replace(".", "_")
        suffix = (
            "_" + mnemonic[len(form.mnemonic) :].lstrip("_")
            if len(variants) > 1
            else ""
        )
        yield replace(
            form, name=form.name + suffix, mnemonic=mnemonic, mask=mask, value=value
        )
