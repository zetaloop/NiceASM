import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from ..arm.decode import diagram
from .alias import Alias, SystemSpelling, document


@dataclass(frozen=True)
class Family:
    code: str
    base: str
    space: int
    selector: int
    slots: tuple[int, ...]
    optional: bool


@cache
def families(source: Path) -> dict[str, Family]:
    result = {}
    index = document(source / "encodingindex.xml")
    for group in ("systeminstrs", "syspairinstrs"):
        for row in index.findall(f"iclass_sect[@id='{group}']//tr[@iformfile]"):
            doc = document(source / row.attrib["iformfile"])
            code = row.attrib["encname"]
            cls = next(
                c
                for c in doc.findall("classes/iclass")
                if c.find(f"encoding[@name='{code}']") is not None
            )
            enc = cls.find(f"encoding[@name='{code}']")
            assert enc is not None
            template = enc.find("asmtemplate")
            assert template is not None
            base = "".join(template.itertext()).split()[0]
            mask, word, fields, _ = diagram(
                cls.findall("regdiagram/box") + enc.findall("box")
            )
            assert mask >> 21 & 3 == 3 and [
                fields[n] for n in ("op1", "CRn", "CRm", "op2", "Rt")
            ] == [(16, 3), (12, 4), (8, 4), (5, 3), (0, 5)]
            symbols = [
                n.text
                for n in template.findall("a")
                if n.text not in ("<Cn>", "<Cm>", "<op2>")
            ]
            selector = symbols.index("<op1>")
            for ref in doc.findall("alias_list/aliasref"):
                alias = document(source / ref.attrib["aliasfile"])
                t = alias.find("classes/iclass/encoding/asmtemplate")
                assert t is not None
                name, _, operands = " ".join("".join(t.itertext()).split()).partition(
                    " "
                )
                slots = tuple(
                    symbols.index(s) if s in symbols else selector
                    for s in re.findall(r"<[^>]+>|\w+", operands)
                )
                result[name] = Family(
                    code.upper(), base, word >> 21 & 3, selector, slots, "{" in operands
                )
    return result


def aliases(source: Path, code: str, readers: tuple[str, ...]) -> tuple[Alias, ...]:
    result = []
    for name, f in families(source).items():
        if f.code != code:
            continue
        has_reg = any(i != f.selector for i in f.slots)
        for keep in (False, True) if f.optional else (has_reg,):
            slots = [i for i in f.slots if keep or i == f.selector]
            args = ["Operand::reg(Register::XZR)"] * len(readers)
            setup = ()
            if f.selector in slots:
                i = slots.index(f.selector)
                setup = (
                    f"let Operand::SysOp(operation)=ops[{i}] else {{return Err(Error::Operand);}};",
                    f"let operation=pass!(operation.for_alias(code,name,{str(keep).lower()}));",
                )
                args[f.selector] = "Operand::SysOp(operation)"
            else:
                args[f.selector] = f"Operand::SysOp(super::SysOp::{name})"
            for i, slot in enumerate(slots):
                if slot != f.selector:
                    args[slot] = f"ops[{i}]"
            result.append(
                Alias(
                    name,
                    code,
                    SystemSpelling(keep),
                    tuple(readers[i] for i in slots),
                    tuple(args),
                    setup,
                )
            )
    if f_base := next((f for f in families(source).values() if f.code == code), None):
        if f_base.base != "SYSL":
            args = ["Operand::reg(Register::XZR)"] * len(readers)
            args[f_base.selector] = "ops[0]"
            result.append(
                Alias(
                    f_base.base,
                    code,
                    SystemSpelling(False),
                    (readers[f_base.selector],),
                    tuple(args),
                    (),
                )
            )
    return tuple(result)


def operations(
    rows: list[dict], source: Path, accessors: dict[int, dict]
) -> list[tuple[int, str, str, str]]:
    known = families(source)
    out = []
    for r in rows:
        if r.get("state") != "AArch64":
            continue
        for a in r.get("accessors", ()):
            group = a.get("name", "").removeprefix("A64.")
            if group not in known:
                continue
            family = known[group]
            meaningful = {v["_type"] for s in r["fieldsets"] for v in s["values"]} - {
                "Fields.Reserved"
            }
            if not meaningful:
                usage = "Absent"
            elif family.optional and (
                family.selector not in family.slots or "Fields.Field" not in meaningful
            ):
                usage = "Optional"
            else:
                usage = "Required"
            for e in a["encoding"]:
                parts = e["encodings"]
                assert parts["op0"]["value"] == "'01'"
                key = family.space
                for field, width in zip(
                    ("op1", "CRn", "CRm", "op2"), (3, 4, 4, 3), strict=True
                ):
                    bits = parts[field]["value"].strip("'")
                    assert len(bits) == width
                    key = key << width | int(bits, 2)
                name = e["asmvalue"] or ""
                assert bool(name) == (family.selector in family.slots)
                out.append((key, group, name, usage))
                accessors[key] = a
    assert set(known) == {g for _, g, _, _ in out}
    assert len({key for key, *_ in out}) == len(out) < 0x8000
    return sorted(out)
