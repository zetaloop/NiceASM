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
    configuration,
    either,
    extent,
)
from ..arm.trace import WIDTH_REGISTERS
from .system import System, field_variant

if TYPE_CHECKING:
    from .forms import Form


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
ETE = {
    "TRCIDR0.TRCBB==1",
    "TRCIDR0.TRCCCI==1",
    "TRCIDR0.TSSIZE!=0",
    "TRCIDR2.CIDSIZE>0",
    "TRCIDR2.VMIDSIZE>0",
}


def generate(forms: list[Form], system: System, source: Path, output: Path) -> None:
    rules: dict[Groups, int] = {YES: 0, (): 1, RESOURCE: 2}

    def rule(paths: Groups) -> int:
        return rules.setdefault(assuming(paths, {"AA64"}), len(rules))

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
        groups = both(path(a), extent(a, index))
        if all("ETE" in group for group in groups):
            groups = assuming(groups, ETE)
        accesses[a["name"], name].append(groups)
    for name, reg in system.etm.items():
        for write, op in enumerate(("A64.MRS", "A64.MSRregister")):
            accesses[op, name].append(reg.requirements(write))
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
            "if SysReg::trace_selector(r.0) {1} else {"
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
        lines.append("}},")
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
    registers = len(WIDTH_REGISTERS)
    for paths in rules:
        registers = max(
            registers, len({t.split(".")[0] for g in paths for t in g if "." in t})
        )
        for group in paths:
            terms = []
            raw: dict[str, list[str]] = {}
            for atom in group:
                if "." in atom:
                    raw.setdefault(atom.partition(".")[0], []).append(atom)
                elif atom == "?":
                    continue
                else:
                    terms.append(
                        f"Test::Feature(Feature::{atom.lstrip('!')},{str(not atom.startswith('!')).lower()})"
                    )
            if "?" in group:
                terms.append("Test::Resource")
            else:
                terms.extend(
                    f"Test::Config({config.setdefault(tuple(tests), len(config))})"
                    for tests in raw.values()
                )
            lines.extend(term + "," for term in terms)
            offsets.append(offsets[-1] + len(terms))
        groups.append(len(offsets) - 1)
    lines.append("];")
    lines.append(f"pub(in crate::aarch64) static GROUPS:&[u16]=&{groups};")
    lines.append(f"pub(in crate::aarch64) static OFFSETS:&[u16]=&{offsets};")
    lines.append(f"pub(in crate::aarch64) const REGISTERS:usize={registers};")
    lines.extend(configuration(config, system.descriptions, "pub(in crate::aarch64)"))
    output.write_text("\n".join(lines) + "\n")
