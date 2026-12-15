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


def branch_test(
    op: str, decode: str, fields: Spans, mask: int, value: int, slots: tuple[str, ...]
) -> str:
    if "ConditionHolds(" in op:
        return "input::condition(values,inst.condition().unwrap())"
    names = declarations(decode)
    operands = slots[1:] if "AArch64_ConditionalFault(" in op else slots
    left = f"{operands[0]}.read(inst)"
    right = f"{operands[1]}.read(inst)"
    if bit := re.search(r"if operand1?\[bit_pos\] (==|!=) '([01])' then", op):
        set_bit = (bit[1] == "==") == (bit[2] == "1")
        return f"input::test_bit(values,{left},{right},{str(set_bit).lower()})"
    width = 64
    if "cmp_op" in names:
        assert names["cmp_op"] in {"Cmp_EQ", "Cmp_NE"}
        condition = names["cmp_op"].removeprefix("Cmp_").title()
    elif zero := re.search(r"if (!?)IsZero\(operand1\) then", op):
        condition = "Ne" if zero[1] else "Eq"
        right = "Operand::Immediate(0)"
    else:
        case = re.search(r"case (\w+) of\s*when '[01]+' => (?:cmp|op) = Cmp_", decode)
        assert case
        cc = constant(case[1], names, fields, mask, value)
        cmp, unsigned = next(
            (kind, u == "TRUE")
            for key, kind, u in re.findall(
                r"when '([01]+)' => (?:cmp|op) = Cmp_(\w+); unsigned = (TRUE|FALSE);",
                decode,
            )
            if int(key, 2) == cc
        )
        condition = cmp.title()
        if unsigned:
            condition = {"GT": "Hi", "GE": "Cs", "LT": "Cc", "EQ": "Eq", "NE": "Ne"}[
                cmp
            ]
        size = re.fullmatch(r"(\d+) << UInt\((\w+)\)", names["datasize"])
        assert size
        width = int(size[1]) << constant(size[2], names, fields, mask, value)
    return f"input::compare(values,{left},{right},{width},Condition::{condition})"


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
            return "F::fault_condition(inst,taken)"
        return "F::save(taken)"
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
        return f"F::terminate({branch_test(op, decode, fields, mask, word, slots)})"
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


def execution(op: str, decode: str, fields: Spans) -> str:
    conditions = []
    if "IsGMEnabledAtEL0()" in op:
        conditions.append("gm:true")
    if match := re.search(r"MemAtomicRCW\{(\d+)\}", op):
        wide = match[1] == "128"
        assert wide == ("if !IsD128Enabled(PSTATE.EL)" in op)
        (operation,) = re.findall(r"CreateAccDescRCW\(MemAtomicOp_(\w+),", op)
        soft = declarations(decode)["soft"].lower()
        assert fields["Rt"] == (0, 5)
        assert fields["Rt2" if wide and operation != "CAS" else "Rs"] == (16, 5)
        conditions.append(
            f"rcw:Some(Rcw{{operation:Operation::{operation.title()},wide:{str(wide).lower()},soft:{soft}}})"
        )
    if re.search(
        r"if (?:!Halted\(\) \|\| )?PSTATE\.EL == EL0(?: \|\| [^;]+)? then\s+Undefined\(\);",
        op,
    ):
        conditions.append("privileged:true")
    if "FPCR()" in op:
        conditions.append("fpcr:true")
    checks = set(re.findall(r"\bCheck(\w*(?:SVE|SME)\w*)Enabled\(\)", op))
    features = re.findall(
        r"IsFeatureImplemented\(FEAT_(\w+)\)", op[: op.rfind("Enabled()")]
    )

    def require(path: str, feature: str):
        conditions.append(f"{path}_requires:Some(Feature::{feature.upper()})")

    if "AArch64_CheckFPAdvSIMDEnabled()" in op:
        if "AArch64_CheckFPEnabled()" not in op:
            conditions.append("full:true")
        else:
            names = declarations(decode)
            if "if index == 0 then" in op:
                index = re.fullmatch(r"UInt\((\w+)\[\d+:size\+1\]\)", names["index"])
                assert index and names["size"].startswith(f"LowestSetBitNZ({index[1]}[")
                pos, n = fields[index[1]]
                # The lowest one encodes size; all higher bits encode the index.
                conditions.append(
                    f"full:!((inst.fields>>{pos})&{(1 << n) - 1}).is_power_of_two()"
                )
            else:
                assert "if elements == 1" in op
                if names["elements"] != "1":
                    conditions.append("full:true")
                elif features:
                    (feature,) = features
                    require("restricted", feature)
    if checks & {"SMEAndZA", "StreamingSVEAndZA", "SMEZT0"}:
        conditions.append("za:true")
    if "SMEZT0" in checks:
        conditions.append("zt0:true")
    if "SVE" in checks or "NonStreamingSVE" in checks:
        conditions.append("sve:true")
        if "StreamingSVE" in checks:
            if "NonStreamingSVE" in checks:
                streaming, normal, alternate = features
                assert normal == alternate
                require("normal", normal)
                require("restricted", streaming)
            else:
                (normal,) = features
                require("normal", normal)
        elif "NonStreamingSVE" in checks:
            if "SVE" not in checks:
                conditions.append("full:true")
            elif (
                not re.search(r"if esize (?:<|==) 128", op)
                or declarations(decode)["esize"] == "128"
            ):
                if features:
                    (streaming,) = features
                    require("restricted", streaming)
                else:
                    conditions.append("full:true")
    elif checks & {"StreamingSVE", "StreamingSVEAndZA"}:
        conditions.append("streaming:true")
    return ",".join(conditions)


def emit(forms: list[Form]) -> list[str]:
    rules: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    paths: defaultdict[str, list[str]] = defaultdict(list)
    for f in forms:
        if f.execution:
            paths[f.execution].append(f.name)
        if f.nzcv:
            guard = f" if !({f.unpredictable})" if f.constraint_skips else ""
            action = f.nzcv
            if f.pc and f.pc.fault:
                action = f"{{let taken={f.pc.test};{action}}}"
            rules[action, guard].append(f.name)
    return [
        "pub(super) fn execution(inst:&Instruction)->super::effects::Execution {use super::{Feature,effects::{Execution,rcw::{Rcw,Operation}}};match inst.code {",
        *(
            "|".join(f"Code::{n}" for n in ns)
            + f"=>Execution{{{path},..Execution::default()}},"
            for path, ns in paths.items()
        ),
        "_=>Execution::default(),}}",
        "pub(super) fn flag_effects(inst:&Instruction,values:&impl super::RegisterValues)->super::FlagEffects {use super::{Condition,FlagEffects as F,effects::input};let bits=inst.fields;match inst.code {",
        *(
            " | ".join(f"Code::{n}" for n in ns) + f"{guard}=>{rule},"
            for (rule, guard), ns in rules.items()
        ),
        "_=>F::default(),}}",
    ]
