import ast
import re
from collections import defaultdict
from functools import cache
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from ..arm.decode import pattern
from ..arm.fields import Spans
from ..arm.requirements import (
    RESOURCE,
    YES,
    Groups,
    assuming,
    both,
    condition,
    either,
    extent,
)
from .system import System, field_variant

if TYPE_CHECKING:
    from . import Form


type Encoding = tuple[Groups, tuple[tuple[int, int, str], ...]]


@cache
def features(expr: str) -> Groups:
    def translate(node: ast.expr) -> Groups:
        if isinstance(node, ast.Name):
            assert node.id.startswith("FEAT_")
            return ((node.id[5:].upper(),),)
        assert isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.BitAnd, ast.BitOr)
        )
        return (both if isinstance(node.op, ast.BitAnd) else either)(
            translate(node.left), translate(node.right)
        )

    return translate(
        ast.parse(expr.replace("&&", "&").replace("||", "|"), mode="eval").body
    )


def encoding(
    cls: ET.Element,
    enc: ET.Element,
    decode: str,
    operation: str,
    fields: Spans,
    mask: int,
    word: int,
) -> Encoding:
    variants = enc.findall("arch_variants/arch_variant") or cls.findall(
        "arch_variants/arch_variant"
    )
    expr = variants[0].attrib["feature"] if variants else ""
    # Size-dependent features occur both in arch_variant and in the Decode ASL.
    expr = re.sub(r" && \(\w+ == '0' \|\| FEAT_\w+\)", "", expr)
    base = features(expr) if expr else YES
    if not all("FP" in group or "ADVSIMD" in group for group in base):
        if "AArch64_CheckFPAdvSIMDEnabled()" in operation:
            base = both(base, (("ADVSIMD",),))
        elif "AArch64_CheckFPEnabled()" in operation:
            base = both(base, (("FP",),))
    extra = []
    for line in decode.splitlines():
        feature = re.search(r"!IsFeatureImplemented\(FEAT_(\w+)\)", line)
        if not feature or "&&" not in line:
            continue
        for match in re.finditer(r"(\w+) (?:== '|IN \{')([01x]+)'", line):
            name, bits = match.groups()
            if name not in fields:
                continue
            if "||" in line and match.start() < line.index("||"):
                continue
            start, width = fields[name]
            assert width == len(bits)
            check, value = pattern(bits, start)
            if (word ^ value) & mask & check:
                continue
            f = feature[1].upper()
            if check & ~mask:
                extra.append((check, value, f))
            else:
                base = both(base, ((f,),))
    return base, tuple(extra)


# ETE constraints in the Arm TRCIDR field descriptions, absent from the JSON value sets.
# A positive NUMVMIDC already implies a nonzero VMIDSIZE.
KNOWN = {
    "AA64",
    "TRCIDR0.TRCBB==1",
    "TRCIDR0.TRCCCI==1",
    "TRCIDR0.TSSIZE!=0",
    "TRCIDR2.CIDSIZE>0",
    "TRCIDR2.VMIDSIZE>0",
}


def generate(forms: list[Form], system: System, source: Path, output: Path) -> None:
    rules: dict[Groups, int] = {YES: 0, (): 1, RESOURCE: 2}

    def rule(paths: Groups) -> int:
        return rules.setdefault(assuming(paths, KNOWN), len(rules))

    lines = [
        "use super::super::{Code,Feature,Instruction,SysReg,SysOp,PstateField,cpu::{Test,Requirements}};",
        "pub(in crate::aarch64) fn requirements(inst:&Instruction)->Requirements{let word=inst.fields;let code=inst.code();let mut reg=None;let id=match code{",
    ]
    codes = {f.name: f for f in forms}
    parents = {id(a): r for r in system.descriptions for a in r.get("accessors", ())}

    def path(a: dict) -> Groups:
        return both(condition(parents[id(a)]["condition"]), condition(a["condition"]))

    accesses: defaultdict[tuple[str, str], list[Groups]] = defaultdict(list)
    for name, a, index in system.accessors:
        accesses[a["name"], name].append(both(path(a), extent(a, index)))
    arrays = []
    for family, code in [
        ("MRS", "MRS_RS_SYSTEMMOVE"),
        ("MSRregister", "MSR_SR_SYSTEMMOVE"),
        ("MRRS", "MRRS_RS_SYSTEMMOVEPR"),
        ("MSRRregister", "MSRR_SR_SYSTEMMOVEPR"),
    ]:
        base = codes[code].requirements[0]
        write = family.startswith("MS")
        ids = [
            rule(both(base, either(*accesses["A64." + family, name])))
            for name in system.names
        ]
        lines.append(
            f"Code::{code}=>{{let r=SysReg::decode((word>>5)as u16|0x8000,{str(write).lower()});reg=Some(r);"
        )
        if "RR" in family:
            lines.append("match r{")
            lines.extend(
                f"SysReg::{name}=>{v},"
                for name, v in zip(system.names, ids, strict=True)
                if v != 1
            )
            lines.append(f"_ if r.0&0x8000!=0=>{rule(both(base, RESOURCE))},_=>1,}}")
        else:
            arrays.append((family.upper(), ids))
            lines.append(
                f"{family.upper()}.get(r.0 as usize).copied().unwrap_or({rule(RESOURCE)})"
            )
        lines.append("},")
    lines.append("Code::MSR_SI_PSTATE=>match PstateField::read(word).unwrap(){")
    for row in ET.parse(source / "msr_imm.xml").findall(".//tbody/row"):
        v = row.find(".//arch_variant")
        if v is not None:
            symbol = row.findtext("entry[@class='symbol']")
            assert symbol
            lines.append(
                f"PstateField::{field_variant(symbol)}=>{rule(features(v.attrib['feature']))},"
            )
    lines.append("_=>0,},")
    op_codes = ["SYS_CR_SYSTEMINSTRS", "SYSL_RC_SYSTEMINSTRS", "SYSP_CR_SYSPAIRINSTRS"]
    ops = []
    for key, _, _, _ in system.ops:
        code = op_codes[key >> 14]
        ops.append(
            rule(both(codes[code].requirements[0], path(system.operations[key])))
        )
    arrays.append(("OPS", ops))
    for code in op_codes:
        base = codes[code].requirements[0]
        lines.append(
            f"Code::{code}=>OPS.get(SysOp::read(word).0 as usize).copied().unwrap_or({rule(both(base, RESOURCE))}),"
        )
    dynamic = defaultdict(list)
    for f in forms:
        base, extra = f.requirements
        if f.selector and f.selector.features:
            assert not extra
            extra = f.selector.features
        if extra:
            dynamic[base, extra].append(f.name)
    for (base, extra), names in dynamic.items():
        lines.append("|".join(f"Code::{n}" for n in names) + "=>{")
        for (mask, feature), tests in groupby(extra, lambda t: (t[0], t[2])):
            values = "|".join(str(v) for _, v, _ in tests)
            lines.append(
                f"if matches!(word&{mask},{values}){{{rule(both(base, ((feature,),)))}}}else"
            )
        lines.append(f"{{{rule(base)}}}}},")
    arrays.append(("CODES", [rule(f.requirements[0]) for f in forms]))
    lines.append("_=>CODES[code.0 as usize],};Requirements{code,register:reg,id}}")
    lines.extend(f"static {name}:[u16;{len(ids)}]={ids};" for name, ids in arrays)
    groups = [0]
    offsets = [0]
    size = max(
        len(
            {
                t.lstrip("!")
                for group in paths
                for t in group
                if "." not in t and t != "?"
            }
        )
        for paths in rules
    )
    lines.append(f"pub(in crate::aarch64) const INPUTS:usize={size};")
    lines.append("pub(in crate::aarch64) static TESTS:&[Test]=&[")
    config = {}
    for paths in rules:
        assert (
            len(
                {
                    tuple(t for t in g if "." in t)
                    for g in paths
                    if any("." in t for t in g)
                }
            )
            <= 1
        )
        for group in paths:
            terms = []
            raw = []
            for atom in group:
                if "." in atom:
                    raw.append(atom)
                elif atom == "?":
                    continue
                else:
                    terms.append(
                        f"Test::Feature(Feature::{atom.lstrip('!')},{str(not atom.startswith('!')).lower()})"
                    )
            if "?" in group:
                terms.append("Test::Resource")
            elif raw:
                terms.append(
                    f"Test::Config({config.setdefault(tuple(raw), len(config))})"
                )
            lines.extend(term + "," for term in terms)
            offsets.append(offsets[-1] + len(terms))
        groups.append(len(offsets) - 1)
    lines.append("];")
    lines.append(f"pub(in crate::aarch64) static GROUPS:&[u16]=&{groups};")
    lines.append(f"pub(in crate::aarch64) static OFFSETS:&[u16]=&{offsets};")
    lines.append(
        "pub(in crate::aarch64) fn config(id:u8,read:impl FnOnce(SysReg)->Option<u64>)->Option<bool>{match id{"
    )
    for group, i in config.items():
        tests = []
        regs = set()
        for atom in group:
            m = re.fullmatch(r"(\w+)\.(\w+)(==|!=|>)(\d+)", atom)
            assert m
            reg, field, op, value = m.groups()
            regs.add(reg)
            (desc,) = (
                s
                for s in system.descriptions
                if s.get("state") == "AArch64" and s["name"] == reg
            )
            offsets = {
                (v["rangeset"][0]["start"], v["rangeset"][0]["width"])
                for layout in desc["fieldsets"]
                for v in layout["values"]
                if v.get("name") == field
                or any(
                    part["field"].get("name") == field for part in v.get("fields", ())
                )
            }
            (span,) = offsets
            start, width = span
            shift = f"v>>{start}" if start else "v"
            tests.append(f"(({shift})&{(1 << width) - 1}){op}{value}")
        (reg,) = regs
        lines.append(f"{i}=>read(SysReg::{reg}).map(|v|" + "&&".join(tests) + "),")
    lines.append("_=>unreachable!(),}}")
    output.write_text("\n".join(lines) + "\n")
