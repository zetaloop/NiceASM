import re
from collections import defaultdict
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from .aarch64_memory import Spans, constant, declarations, span

if TYPE_CHECKING:
    from .aarch64 import Form


def bits(names: str) -> int:
    return sum(1 << n for n, flag in enumerate("VCZN") if flag in names)


FLAGS = r"PSTATE\.(\[[NZCV, ]+\]|[NZCV]\b)"


def member_bits(source: str, member: str) -> int:
    return sum(
        1 << int(n) for n in set(re.findall(rf"\b{member}\.nzcv\[(\d+)\]", source))
    )


def parameter_reads(shared: ET.Element) -> dict[str, int]:
    reads = {}
    for section in shared.iter("ps"):
        source = "".join(
            part for text in section.findall("pstext") for part in text.itertext()
        )
        match = re.search(r"\b(\w+)\.nzcv\[\d+\]", source)
        if match:
            reads[section.attrib["name"].rsplit("/", 1)[-1]] = member_bits(
                source, match[1]
            )
    return reads


def nzcv(
    op: str,
    decode: str,
    fields: Spans,
    mask: int,
    word: int,
    parameters: dict[str, int],
    slots: tuple[str, ...],
) -> str:
    op = re.sub(r"//[^\n]*", "", op)
    names = declarations(decode)
    if "AArch64_ExceptionReturn(" in op or "DRPSInstruction(" in op:
        return "F::masks(0,15)"
    if re.search(
        r"\b(?:AArch64_(?:CallSupervisor|CallHypervisor|CallSecureMonitor|SoftwareBreakpoint|TakeException)|Halt)\(",
        op,
    ):
        return "F::masks(15,0)"
    if "AArch64_ConditionalFault(" in op:
        if "ConditionHolds(" in op:
            return "F::fault_condition(inst)"

        def source(var: str) -> str:
            start, width = span(
                names[var].removeprefix("UInt(").removesuffix(")"), fields
            )
            assert width == 5
            return f"((inst.fields >> {start}) & 31)" if start else "(inst.fields & 31)"

        left = source("t")
        if test := re.search(r"if operand\[bit_pos\] (==|!=) '0' then", op):
            return f"F::save(({left}==31).then_some({str(test[1] == '==').lower()}))"
        case = re.search(r"case (\w+) of\s*when '[01]+' => cmp = Cmp_", decode)
        assert case
        cc = constant(case[1], names, fields, mask, word)
        cmp, unsigned = next(
            (op, u == "TRUE")
            for raw, op, u in re.findall(
                r"when '([01]+)' => cmp = Cmp_(\w+); unsigned = (TRUE|FALSE);", decode
            )
            if int(raw, 2) == cc
        )

        if "m" in names:
            equal = cmp in {"EQ", "GE"}
            return f"F::save(({left} == {source('m')}).then_some({str(equal).lower()}))"
        operator = {"LT": "<", "GT": ">", "EQ": "==", "NE": "!="}[cmp]
        assert len(slots) == 3
        zero = f"Some(0i64 {operator} (imm as i64))"
        end = "(imm==0).then_some(false)" if unsigned and cmp == "LT" else "None"
        return f"{{let Operand::Immediate(imm)={slots[-1]}.read(inst) else {{unreachable!()}}; F::save(if {left}==31 {{{zero}}}else{{{end}}})}}"
    if "if setflags then" in op:
        enabled = names["setflags"]
        assert enabled in {"TRUE", "FALSE"}
        op = re.sub(
            r"\bif setflags then\s*(PSTATE\.\[N,Z,C,V\] = [^;]+;)\s*end;",
            r"\1" if enabled == "TRUE" else "",
            op,
        )
        assert "if setflags then" not in op
    if match := re.search(r"\b(\w+)\.nzcv\s*=\s*PSTATE\.\[N,Z,C,V\];", op):
        var = match[1]
        stages = re.search(
            rf"case ([\w\[\]:]+) of\s*when '([01]+)' => {var}\.stage = MOPSStage_Prologue;",
            decode,
        )
        assert stages
        if constant(stages[1], names, fields, mask, word) == int(stages[2], 2):
            return "F::masks(0,15)"
        used = member_bits(op, var)
        for callee in re.findall(rf"\b(\w+)\({var}\b", op):
            used |= parameters.get(callee, 0)
        return f"F::possible_read({used})"
    if "if flagmask[" in op:
        start, width = span(names["flagmask"], fields)
        assert width == 4 and all(
            f"if flagmask[{n}] == '1' then PSTATE.{flag} =" in op
            for n, flag in enumerate("VCZN")
        )
        field = f"(inst.fields >> {start})" if start else "inst.fields"
        return f"F::masks(0,({field} & 15) as u8)"
    if "if term then" in op and "PSTATE.V = (NOT PSTATE.C)" in op:
        # If both register operands are identical, the comparison is already known.
        a, _ = span(names["n"].removeprefix("UInt(").removesuffix(")"), fields)
        b, _ = span(names["m"].removeprefix("UInt(").removesuffix(")"), fields)
        assert names["cmp_op"] in {"Cmp_EQ", "Cmp_NE"}
        return f"F::terminate(inst.fields,{a},{b},{str(names['cmp_op'] == 'Cmp_NE').lower()})"
    if "AArch64_SysRegRead(" in op or "AArch64_SysRegWrite(" in op:
        return f"F::system(inst.fields,{fields['op2'][0]},{str('AArch64_SysRegWrite(' in op).lower()})"
    read = write = 0
    for m in re.finditer(FLAGS, op):
        if re.match(r"\s*=(?!=)", op[m.end() :]):
            write |= bits(m[1])
        else:
            read |= bits(m[1])
    if "ConditionHolds(" in op:
        return f"F::condition(inst, {write})"
    return f"F::masks({read},{write})" if read or write else ""


def emit(forms: list[Form]) -> list[str]:
    rules: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for f in forms:
        if f.nzcv:
            guard = f" if !({f.unpredictable})" if f.constraint_skips else ""
            rules[f.nzcv, guard].append(f.name)
    return [
        "pub(super) fn flag_effects(inst:&Instruction)->super::FlagEffects {use super::FlagEffects as F;let bits=inst.fields;match inst.code {",
        *(
            " | ".join(f"Code::{n}" for n in ns) + f"{guard}=>{rule},"
            for (rule, guard), ns in rules.items()
        ),
        "_=>F::default(),}}",
    ]
