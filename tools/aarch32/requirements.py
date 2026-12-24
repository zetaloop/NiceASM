import re
from typing import TYPE_CHECKING

from ..arm.requirements import RESOURCE, YES, Groups, assuming, configuration
from .vector import enabled

if TYPE_CHECKING:
    from .forms import Form


def half(f: Form) -> bool:
    (test,) = re.findall(
        r"if ([^;]*?!IsFeatureImplemented\(FEAT_FP16\).*?) then", f.decode
    )
    if test == "!IsFeatureImplemented(FEAT_FP16)":
        return True
    if "esize == 16" in test:
        assert "16 << UInt(S)" in f.decode
        return enabled(f, "S == '0'")
    if "op[1]" in test:
        bit, width = f.fields["op"]
        assert width == 2 and f.mask & (2 << bit)
        return not f.value & (2 << bit)
    if "F == '1' &&" in test and not enabled(f, "F == '1'"):
        return False
    (gate,) = re.findall(r"(?:size == '01'|sf == '01'|sz == '1'|S == '0')", test)
    return enabled(f, gate)


def encoding(f: Form) -> Groups:
    required = set(re.findall(r"!IsFeatureImplemented\(FEAT_(\w+)\)", f.decode))
    if f.feature:
        required.add(f.feature.removeprefix("FEAT_"))
    if "FP16" in required and not half(f):
        required.remove("FP16")
    if "PMULL" in required and not (
        enabled(f, "op == '1'") and enabled(f, "size == '10'")
    ):
        required.remove("PMULL")
    op = f.operation
    if "CheckAdvSIMDOrVFPEnabled(" in op:
        (test,) = re.findall(r"let advsimd : boolean = ([^;]+);", f.decode)
        if test == "(esize < 32)":
            assert "opc1::opc2" in f.decode
            pos, width = f.fields["opc2"]
            assert width == 2
            simd = f.mask >> pos & 3 != 3 or not enabled(f, "opc2 == '00'")
        else:
            assert test in {"TRUE", "FALSE"}
            simd = test == "TRUE"
        required.add("AdvSIMD" if simd else "FP")
    elif "CheckAdvSIMDEnabled(" in op or "CheckCryptoEnabled32(" in op:
        required.add("AdvSIMD")
    elif "CheckVFPEnabled(" in op:
        required.add("FP")
    if "AArch32_CallHypervisor(" in op or f.mnemonic == "DCPS2":
        required.add("EL2")
    if "AArch32_CheckForSMCUndefOrTrap(" in op or f.mnemonic == "DCPS3":
        required.add("EL3")
    return (tuple(sorted(k.upper() for k in required)),)


def generate(
    rows: list[Form], systems: list[list[Groups]], descriptions: list[dict]
) -> list[str]:
    rules = {YES: 0, (): 1, RESOURCE: 2}

    def rule(groups: Groups) -> int:
        return rules.setdefault(
            assuming(groups, {"AA32"}),
            len(rules),
        )

    codes = [rule(encoding(f)) for f in rows]
    selectors = [[rule(g) for g in r] for r in systems]
    count = max(
        len({f for path in group for f in path if f.isidentifier()}) for group in rules
    )
    registers = max(
        len({t.partition(".")[0] for g in paths for t in g if "." in t})
        for paths in rules
    )
    tests = {}
    lines = [
        f"pub(super) const UNALLOCATED:u8={rules[()]};",
        f"pub(super) const IMPLEMENTATION:u8={rules[RESOURCE]};",
        f"pub(super) const INPUTS:usize={count + 1};",
        f"pub(super) const REGISTERS:usize={registers};",
        f"pub(super) static REQUIREMENTS:[u8;{len(rows)}]={codes};",
        f"pub(super) static RESOURCES:[[u8;4];{len(selectors)}]={selectors};",
        f"pub(super) static CONDITIONS:[&[cpu::Group];{len(rules)}]=[",
    ]
    for groups in rules:
        paths = []
        for group in groups:
            fs = ",".join("Feature::" + k for k in group if k.isidentifier())
            raw = tuple(k for k in group if "." in k)
            assert all(k == "?" or k.isidentifier() or k in raw for k in group)
            config = (
                f"Some({tests.setdefault(raw, len(tests))})"
                if raw or "?" in group
                else "None"
            )
            paths.append(f"cpu::Group{{features:&[{fs}],config:{config}}}")
        lines.append("&[" + ",".join(paths) + "],")
    return [*lines, "];", *configuration(tests, descriptions, "pub(super)")]
