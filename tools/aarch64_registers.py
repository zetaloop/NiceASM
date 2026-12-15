import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from .aarch64_effects import branch_test
from .aarch64_memory import Spans, constant, declarations, decode_values
from .aarch64_system import FIELDS, System

if TYPE_CHECKING:
    from .aarch64 import Form


def choice(group: str, mnemonic: str, op: str) -> str:
    op = " ".join(op.split())
    if group in {"condsel", "floatsel"}:
        assert "ConditionHolds(condition)" in op
        assert all(re.search(rf"\b[XV]\{{datasize\}}\({var}\)", op) for var in "dnm")
        return "Flags"
    if mnemonic == "SEL" and "ActivePredicateElement{" in op:
        if "CounterToPredicate{" in op:
            assert "pred[15:0]" in op and "r * elements + e" in op
        return "Predicate"
    if group.startswith(
        ("sve_int_bin_pred_arit", "sve_intx_pred_arith_binary")
    ) or group in {
        "sve_int_bin_pred_log",
        "sve_int_bin_pred_div",
    }:
        assert (
            "operand1[e*:" in op
            and "operand2[e*:" in op
            and "Z{VL}(dn) = result;" in op
        )
        return "Accumulate"
    if group in {
        "sve_int_un_pred_arit_0",
        "sve_int_un_pred_arit_1",
        "sve_intx_pred_arith_unary",
        "sve_int_perm_rev",
        "sve_int_perm_revd",
    }:
        assert "if merging then Z{VL}(d)" in op and "operand[e*:esize]" in op
        if not re.search(r"s_esize|Unsigned\w+Estimate|FPCR\(", op):
            return "Copy"
    if (
        "ActivePredicateElement{PL}(mask, e, esize)" in op
        and "Z{VL}(d) = result;" in op
    ):
        if re.search(
            r"result\[e\*:esize\] = (?:imm(?:\[esize-1:0\])?|operand1(?:\[esize-1:0\])?);",
            op,
        ) and (
            "var result : bits(VL) = Z{}(d);" in op
            or "if merging then Z{VL}(d) else Zeros{VL}" in op
        ):
            return "Copy" if re.search(r"\b[XV]\{\w*\}\(n\)", op) else "Constant"
        if (
            "if merging then Z{VL}(d) else Zeros{VL}" in op
            and "let element : bits(esize) = operand1[e*:esize];" in op
        ):
            return "Copy"
    return ""


def emit(
    forms: list[Form], max_pl: int, output: Path, system: System, shared: ET.Element
) -> None:
    lengths = next(
        sorted(map(int, m[1].split(",")))
        for node in shared.iter("pstext")
        if (
            m := re.search(
                r"type PredLen of integer\{([\d, ]+)\}", "".join(node.itertext())
            )
        )
    )
    assert lengths[-1] == max_pl
    groups: dict[str, list[str]] = {}
    for form in forms:
        if not form.choice:
            continue
        if form.choice in {"Copy", "Constant", "Accumulate"}:
            if form.choice == "Accumulate":
                dest, control, first, source = form.operands
                assert first == dest
            else:
                dest, control, source = form.operands
            source_expr = (
                f"Some(const {{{source}}}.read(inst))"
                if form.choice != "Constant"
                else "None"
            )
            call = f"Choice::copy(const {{{dest}}}.read(inst),const {{{control}}}.read(inst),{source_expr},{str(form.choice == 'Accumulate').lower()})"
            groups.setdefault(call, []).append(form.name)
            continue
        dest, left, right, control = (
            form.operands
            if form.choice == "Flags"
            else (
                form.operands[0],
                form.operands[2],
                form.operands[3],
                form.operands[1],
            )
        )
        args = ",".join(
            f"const {{{slot}}}.read(inst)" for slot in (dest, left, right, control)
        )
        call = f"Choice::new({args})"
        groups.setdefault(call, []).append(form.name)
    lines = [
        "use super::*;",
        "use crate::aarch64::effects::select::Choice;",
        f"pub(in crate::aarch64) const LENGTHS:[u32;{len(lengths)}]={lengths};",
        "pub(in crate::aarch64) fn choice(inst:&Instruction)->Option<Choice>{Some(match inst.code(){",
    ]
    lines.extend(
        " | ".join("Code::" + c for c in codes) + "=>" + expr + ","
        for expr, codes in groups.items()
    )
    lines.append("_=>return None,})}")
    lines.append(
        "use crate::aarch64::{Condition,FlagEffects as F,RegisterValues,effects::{input,ranges::Control}};"
    )
    lines.append(
        "pub(in crate::aarch64) fn control(inst:&Instruction,values:&impl RegisterValues)->Control{match inst.code(){"
    )
    groups.clear()
    for f in forms:
        if not f.pc:
            continue
        first = "None" if f.pc.first is None else f"Some({f.pc.first})"
        flags = f.nzcv or "F::default()"
        action = f"{{let taken={f.pc.test};Control{{flags:{flags},first:{first},write:{str(f.pc.write).lower()},taken}}}}"
        groups.setdefault(action, []).append(f.name)
    lines.extend(
        " | ".join("Code::" + c for c in codes) + "=>" + expr + ","
        for expr, codes in groups.items()
    )
    lines.append("_=>Control{flags:flag_effects(inst,values),..Control::default()},}}")
    faults = "|".join(f"Code::{f.name}" for f in forms if f.pc and f.pc.fault)
    lines.append(
        f"pub(in crate::aarch64) fn fault(code:Code)->bool{{matches!(code,{faults})}}"
    )
    lines.extend(emit_general(forms))
    helpers = {
        e.attrib["name"].rsplit("/", 1)[-1]: re.sub(
            r"//[^\n]*", "", "".join(t.itertext())
        )
        for e in shared.iter("ps")
        if (t := e.find("pstext")) is not None
    }
    lines.extend(system_access(system, helpers))
    estimates = {
        match.groups()
        for name in ("UnsignedRecipEstimate", "UnsignedRSqrtEstimate")
        for match in re.finditer(r"UInt\(operand\[(\d+):(\d+)\]\)", helpers[name])
    }
    ((high, low),) = estimates
    exponent = [int(n) + 1 for n in re.findall(r"::op\[(\d+):\d+\]", helpers["FPExpA"])]
    assert len(exponent) == 3

    def variants(head: str, entries: Iterator[tuple[Form, str]]) -> None:
        cases: dict[str, list[str]] = {}
        for form, expr in entries:
            if expr:
                cases.setdefault(expr, []).append(f"Code::{form.name}")
        lines.append(f"pub(in crate::aarch64) fn {head}")
        for expr, codes in cases.items():
            lines.append(f"{'|'.join(codes)}=>{expr},")
        lines.append("_=>return None,})}")

    def by_code(name: str, ty: str, entries: Iterator[tuple[Form, str]]) -> None:
        variants(
            f"{name}(code:Code)->Option<{ty}>{{Some(match code{{",
            ((f, f"{ty}::{v}") for f, v in entries if v),
        )

    def by_word(name: str, ty: str, entries: Iterator[tuple[Form, str]]) -> None:
        variants(
            f"{name}(inst:&Instruction)->Option<{ty}>{{let word=inst.fields;Some(match inst.code(){{",
            entries,
        )

    def predicates():
        for f in forms:
            if f.predicate and not f.choice:
                action = f.predicate
                if action == "Estimate":
                    action = f"Field({low},{int(high) - int(low) + 1})"
                if action == "Exponent":
                    action = f"Exponent({exponent})"
                yield f, action


        if f.lanes:
            assert len(f.operands) in (2, 3)

    lines.append("use crate::aarch64::effects::predicate::Action;")
    by_code("predicate", "Action", predicates())
    lines.append("use crate::aarch64::effects::general::VectorTransfer;")
    by_word(
        "vector_memory",
        "VectorTransfer",
        ((f, f"VectorTransfer::{f.vector_memory}") for f in forms if f.vector_memory),
    )
    lines.append("use crate::aarch64::{RegOperand,effects::ranges::Selection};")
    variants(
        "region(code:Code,source:RegOperand)->Option<Selection>{Some(match code{",
        ((f, f.region) for f in forms if f.region),
    )
    lines.append("use crate::aarch64::effects::lanes::{Lanes,Use,AddressUse};")
    by_code(
        "address_use",
        "AddressUse",
        ((f, f.lanes) for f in forms if len(f.operands) == 2),
    )
    by_word("lanes", "Lanes", ((f, f.lanes) for f in forms if len(f.operands) == 3))
    lines.append("use crate::aarch64::effects::predicate::Ffr;")
    by_word("ffr", "Ffr", ((f, f.ffr) for f in forms))

    output.write_text("\n".join(lines) + "\n")


def ffr(op: str, decode: str, fields: Spans) -> str:
    if "FFR{}()" not in op and "FFR{PL}() =" not in op:
        return ""
    names = declarations(decode)

    def reg(variable: str) -> str:
        field = names[variable].removeprefix("UInt(").removesuffix(")")
        start, n = fields[field]
        assert n == 4
        bits = f"(word >> {start})" if start else "word"
        return f"Register{{class:RegisterClass::P,number:{bits} as u8 & 15}}"

    if "FFR{}()" in op:
        mask = f"Some({reg('g')})" if "P{}(g)" in op else "None"
        return f"Ffr::Read({reg('d')},{mask})"
    source = f"Some({reg('n')})" if "P{}(n)" in op else "None"
    return f"Ffr::Write({source})"


def lanes(op: str, decode: str, fields: Spans, mask: int, word: int) -> str:
    """The element loop, including its actual predicate width and transfer size."""
    scan = re.search(r"ActivePredicateElement\{([^}]+)\}\(mask, [^,]+, (\w+)\)", op)
    if not scan:
        transfer = re.search(
            r"(= )?(?:AArch64_MemSingle|Mem)\{(\w+)\}\(addr, accdesc", op
        )
        if not transfer:
            assert "result[e*:esize] = addr + (offset * mbytes)" in op
            return "Calculate"
        load = transfer[1] is not None
        limit = "None"
        if m := re.search(r"if VL < (\d+) then EndOfDecode\(Decode_UNDEF\)", op):
            assert transfer[2] == m[1]
            limit = f"Some({int(m[1]) // 8})"
        return f"{'Load' if load else 'Store'}({limit})"
    names, _, width = decode_values(decode, fields, mask, word)
    limit = scan[1]
    if limit in ("PL", "PL*nreg"):
        limit = "None"
    else:
        assert f"P{{PL}}(g)[{int(limit) - 1}:0]" in op
        limit = f"Some({int(limit)})"
    element = width(scan[2])
    step = element // 8 if isinstance(element, int) else f"{element}/8"
    if "Hint_Prefetch(" in op:
        role = "Prefetch"
    elif "MemOp_STORE" in op:
        role = f"Store({width('msize') if 'msize' in names else element})"
    elif "ElemFFR(" in op:
        assert "MemNF{" in op and "ElemFFR(e, esize) = '0'" in op
        assert "unknown || ElemFFR(e, esize)" in op and "orig[e*:esize]" in op
        role = "FirstFault" if "if accdesc.first then" in op else "NonFault"
    else:
        assert "MemOp_LOAD" in op
        role = "Load"
    check = "Unpredictable_CHECKSPNONEACTIVE" in op
    return f"Lanes{{step:{step},limit:{limit},usage:Use::{role},check_sp:{str(check).lower()}}}"


def predicate(group: str, op: str, decode: str) -> str:
    if group.startswith("sve_int_index_"):
        assert "e * " in op and "Z{VL}(d) = result;" in op
        return "Index"
    if group in {"sve_int_mov_p2v", "sve_int_mov_v2p"}:
        assert "(elements * imm) + e" in op
        return "Move"
    if "FPExpA{esize}" in op:
        return "Exponent"
    if "FPTrigSSel{esize}" in op:
        return "Trig"
    if group == "sve_intx_perm_bit":
        call = re.search(r"Bit(Deposit|Extract|Group)\{esize\}", op)
        assert call
        return "Bit" + call[1]
    if group == "sve_int_un_pred_arit_0" and "element[s_esize-1:0]" in op:
        return f"Field(0,{declarations(decode)['s_esize']})"
    if group == "sve_intx_pred_arith_unary" and "Estimate{esize}" in op:
        return "Estimate"
    if group == "sve_intx_arith_binary_pairs":
        assert "operand1[(e + 1)*:esize]" in op and "operand2[(e - 1)*:esize]" in op
        return "Pairs"
    if group.startswith("sve_int_reduce"):
        assert "ActivePredicateElement{" in op and "V{" in op
        return "Reduction"
    if group in {
        "sve_int_mlas_vvv_pred",
        "sve_int_mladdsub_vvv_pred",
        "sve_intx_accumulate_long_pairs",
    }:
        assert "ActivePredicateElement{" in op and re.search(r"Z\{\}\(d[an]\)", op)
        return "Accumulate"
    if group.startswith("sve_int_cmp") or group in {
        "sve_int_scmp_vi",
        "sve_int_ucmp_vi",
        "sve_intx_match",
        "sve_intx_histcnt",
    }:
        assert "operand1[e*:esize]" in op
        if "segmentbase + eltspersegment" in op:
            return "Compare(16)"
        if "DIVRM 64)*:64" in op:
            return "Compare(8)"
        return "Compare(0)"
    if group in {"sve_int_dup_imm", "sve_int_dup_mask_imm", "sve_int_dup_fpimm"}:
        assert "Z{VL}(d) = result;" in op and "imm" in op
        return "Write"
    if group in {"sve_int_perm_insrs", "sve_int_perm_insrv", "sve_int_perm_dup_r"}:
        return f"Scalar{{insert:{str('dest[(VL-esize)-1:0]' in op).lower()}}}"
    if group in {
        "sve_int_perm_extract_i",
        "sve_intx_perm_extract_i",
        "sve_int_perm_extq",
    }:
        assert "concat[" in op
        return f"Extract{{segmented:{str('segments : integer' in op).lower()}}}"
    if group in {"sve_int_perm_splice", "sve_intx_perm_splice"}:
        assert "LastActiveElement{PL}(mask, esize)" in op
        return "Splice"
    if group in {"sve_int_perm_compact", "sve_int_perm_expand"}:
        assert "x = x + 1;" in op
        return "Reduction" if "result[x*:esize]" in op else "Expand"
    if group == "sve_int_pred_log":
        assert "ActivePredicateElement{PL}(mask, e, esize)" in op
        return "Logic"
    if group == "sve_int_ptest":
        assert "PredTest{PL}(mask, result, esize)" in op
        return "Test"
    if group == "sve_int_pfirst":
        assert "result[first*:psize]" in op
        return "First"
    if group == "sve_int_pnext":
        assert "LastActiveElement{PL}(operand, esize) + 1" in op
        return "Next"
    if group.startswith(("sve_int_perm_last_", "sve_int_perm_clast_")):
        assert "LastActiveElement{PL}(mask, esize)" in op
        before = declarations(decode)["isBefore"]
        assert before in {"TRUE", "FALSE"}
        return f"Last{{after:{str(before == 'FALSE').lower()}}}"
    if group == "sve_int_brkn":
        assert "LastActive{PL}(mask, operand1, 8)" in op and "result = operand2;" in op
        return "Propagate"
    if group in {"sve_int_break", "sve_int_brkp"}:
        update = re.search(r"\b(?:break|last) = (?:break \|\||last &&)", op)
        assert update
        after = op.index("let pbit") < update.start()
        return f"Break{{after:{str(after).lower()}}}"
    if group == "sve_int_pcount_pred":
        if "sum = sum + 1" in op:
            return "Count"
        assert "index == -1 && ActivePredicateElement" in op
        return f"Search({str('downto' in op).lower()})"
    if group in {"sve_int_pcount_pn", "sve_int_ctr_to_mask"}:
        assert "CounterToPredicate{}(pred[15:0])" in op
        return "Counter"
    if group.startswith("sve_int_while"):
        assert "X{}(n)" in op and "X{}(m)" in op and "P{PL}(" in op
        return "While"
    if group in {
        "sve_int_ptrue",
        "sve_int_pfalse",
        "sve_int_pn_ptrue",
        "sve_int_count",
    }:
        assert "P{PL}(d) =" in op or "X{64}(d) =" in op
        return "Write"
    if group.startswith(("sve_int_count", "sve_int_pred_pattern")):
        assert "count" in op
        if "Z{}(dn)" in op:
            return "Update(None)"
        width = re.search(r"bits\((\w+)\)\s*=\s*X\{\}\(dn\)", op)
        assert width
        size = declarations(decode).get(width[1], width[1])
        assert size in ("32", "64")
        return f"Update(Some({size}))"
    return ""


def vector_selection(
    operation: str, decode: str, fields: Spans, mask: int, word: int
) -> str | None:
    """Geometry of a scalable vector source selected by an encoded part or element."""
    names = declarations(decode)
    if "VL DIV 8" in operation or "CurrentVL()" in operation:
        predicate = "P{PL}(d) = result;" in operation
        if (
            "operand1[(2*p+part)*:" in operation
            or "operand1[(soff + 2 * p + part)*:" in operation
        ):
            part = constant("part", names, fields, mask, word)
            return f"Selection::Alternating{{odd:{str(bool(part)).lower()},predicate:{str(predicate).lower()},element:source.arrangement()?}}"
        if (
            "operand1[(base + p)*:esize]" in operation
            and "s * elements + part * pairs" in operation
        ):
            part = constant("part", names, fields, mask, word)
            return f"Selection::Elements{{first:{part * 64},size:64,stride:128}}"
        if (
            "if hi then e + elements else e" in operation
            or "operand[(e + offset)*:hsize]" in operation
        ):
            assert names["hi"] in {"TRUE", "FALSE"}
            return f"Selection::VectorHalf{{upper:{names['hi'].lower()},predicate:{str(predicate).lower()},element:source.arrangement()?}}"
        if "Reverse{}(operand, esize" in operation:
            return (
                "Selection::PredicateBits{first:0,stride:1}"
                if predicate
                else "Selection::VectorTail{first:0}"
            )
    if (
        "let base : integer = part * pairs;" in operation
        and "operand1[(base+p)*:" in operation
        and "operand2[(base+p)*:" in operation
        and "VL DIV (esize * 2)" in operation
    ):
        part = constant("part", names, fields, mask, word)
        predicate = "P{PL}(d) = result;" in operation
        assert predicate or "Z{VL}(d) = result;" in operation
        return f"Selection::VectorHalf{{upper:{str(bool(part)).lower()},predicate:{str(predicate).lower()},element:source.arrangement()?}}"
    if (
        "operand1[index*:esize]" in operation
        and "if index < elements then Z{VL}(n)" in operation
    ):
        return (
            "Selection::VectorLane{index:source.index()?,element:source.arrangement()?}"
        )
    if (
        "operand[(s * elements + index)*:esize]" in operation
        and "128 DIV esize" in operation
    ):
        return "Selection::SegmentLane{index:source.index()?,element:source.arrangement()?}"
    return None


def arg(value: int | str) -> int | str:
    if isinstance(value, str) and value.startswith("("):
        depth = 0
        for i, ch in enumerate(value):
            depth += (ch == "(") - (ch == ")")
            if not depth:
                return value[1:-1] if i == len(value) - 1 else value
    return value


def vector_memory(op: str, decode: str, fields: Spans, mask: int, word: int) -> str:
    if not re.search(r"\bV\{", op):
        return ""
    if "MemOp_LOAD" in op:
        return "Load"
    if "MemOp_STORE" in op:
        action = "Store"
    else:
        assert "CreateAccDescFPAtomicOp(" in op and "value = V{datasize}(s);" in op
        action = "Exchange" if "V{datasize}(t) = data;" in op else "Store"
    _, _, width = decode_values(decode, fields, mask, word)
    size = width("datasize")
    return f"{action}({arg(size)})"


def governing_predicates(
    operation: str, decode: str, fields: Spans, mask: int, word: int
):
    """Full-length predicate scans whose uses all test the same element spacing."""
    if not re.search(r"for e = (?:0 to elements-1|elements-1 downto 0) do", operation):
        return
    names, field, width = decode_values(decode, fields, mask, word)
    for binding in re.finditer(
        r"let (\w+)\s*:\s*bits\(PL\)\s*=\s*P\{(?:PL)?\}\((\w+)\);", operation
    ):
        var = binding[1]
        tail = operation[binding.end() :]
        steps = set(
            re.findall(rf"ActivePredicateElement\{{PL\}}\({var}, e, (\w+)\)", tail)
        )
        if len(steps) != 1:
            continue
        step = steps.pop()
        if not re.search(
            rf"\blet elements\s*:\s*integer(?:\{{\}})?\s*=\s*VL DIV {step};", operation
        ):
            continue
        uses = rf"(?:ActivePredicateElement\{{PL\}}\({var}, e, {step}\)|AnyActiveElement\{{PL\}}\((?:{var}|NOT\({var}\)), {step}\)|PredTest\{{PL\}}\({var}, \w+, {step}\))"
        if re.search(rf"\b{var}\b", re.sub(uses, "", tail)):
            continue
        reg = re.fullmatch(r"UInt\((\w+)\)", names[binding[2]])
        assert reg
        yield field(reg[1]), width(step)


def gpr_reads(
    operation: str, decode: str, fields: Spans, mask: int, word: int
) -> Iterator[tuple[str, str, int | str, int | str]]:
    """Direct input sites: ASL operand and accessor, first bit and number of bits."""
    names, field, width = decode_values(decode, fields, mask, word)
    operation = re.sub(r"//[^\n]*", "", operation)
    for match in re.finditer(r"[^\n]+", operation):
        line = match[0]
        for use in re.finditer(
            r"\b(X|SP|ExtendReg|ShiftReg)\{([^}]*)\}\(([\w. +]*)", line
        ):
            accessor, size, reg = use.groups()
            if re.match(r"\)\s*=(?!=)", line[use.end() :]):
                continue
            if not size:
                result = re.search(r":\s*bits\(([^)]+)\)\s*=", line[: use.start()])
                assert result, line
                size = result[1]
            n = width(size)
            reg = reg.replace(" ", "")
            if accessor == "ShiftReg":
                args = line[use.end() :]
                if shift := re.match(r",\s*(\w+),\s*(\w+)\)", args):
                    op = re.fullmatch(r"DecodeShift\((\w+)\)", names[shift[1]])
                    assert op
                    kind = field(op[1], False)
                    imm = re.fullmatch(r"UInt\((\w+)\)", names[shift[2]])
                    assert imm
                    amount = field(imm[1], False)
                    # LSR and ASR consume the high end; ROR permutes every input bit.
                    lo = f"if matches!({kind},1|2) {{{amount}}}else{{0}}"
                    count = f"if {kind}==3 {{{n}}}else{{{n}-({amount})}}"
                    yield reg, accessor, lo, count
                    continue
            if accessor == "ExtendReg":
                ext = re.match(r",\s*(\w+),\s*(\w+)\)", line[use.end() :])
                assert ext
                opt = re.fullmatch(r"DecodeRegExtend\((\w+)\)", names[ext[1]])
                assert opt
                start, bits = fields[opt[1]]
                assert bits == 3
                e = (
                    8 << ((word >> start) & 3)
                    if mask >> start & 3 == 3
                    else f"8u32 << ((word >> {start}) & 3)"
                )
                amount = width(ext[2])
                room = (
                    n - amount
                    if isinstance(n, int) and isinstance(amount, int)
                    else f"{n} - {amount}"
                )
                n = (
                    min(e, room)
                    if isinstance(e, int) and isinstance(room, int)
                    else f"core::cmp::min({e},{room})"
                )
            binding = re.fullmatch(
                r"\s*let (\w+)\s*:\s*bits\([^)]+\)\s*=\s*", line[: use.start()]
            )
            if binding and re.fullmatch(r"\);\s*", line[use.end() :]):
                operand = binding[1]
                if re.search(rf"UInt\({operand}\) MOD {size}\b", operation):
                    yield (
                        reg,
                        accessor,
                        0,
                        n.bit_length() - 1 if isinstance(n, int) else f"({n}).ilog2()",
                    )
                    continue
                if extract := re.search(
                    r"let concat : bits\(2\*datasize\) = (\w+)::(\w+);", operation
                ):
                    assert "concat[(lsb+datasize)-1:lsb]" in operation
                    lsb = width("lsb")
                    if operand == extract[1]:
                        yield reg, accessor, 0, lsb
                    else:
                        assert operand == extract[2]
                        yield reg, accessor, lsb, f"{n} - {lsb}"
                    continue
                if masks := re.search(
                    r"\(wmask, tmask\) = DecodeBitMasks\{datasize\}\(N, (\w+), (\w+), FALSE\);",
                    decode,
                ):
                    s, r = (field(m) for m in masks.groups())
                    start = f"if {r}<={s} {{{field(masks[2], False)}}}else{{0}}"
                    end = f"({s}+1)"
                    if re.search(rf"ROR\({operand}, r\) AND wmask", operation):
                        yield reg, accessor, start, f"{end} - ({start})"
                    else:
                        assert f"{operand} AND NOT tmask" in operation
                        dst = f"if {r}>{s} {{{n}-{r}}}else{{0}}"
                        top = f"(({dst})+{end}-({start}))"
                        yield reg, accessor, 0, dst
                        yield reg, accessor, top, f"{n}-{top}"
                    continue
                slices = re.findall(
                    rf"\b{binding[1]}\b(?:\[([^]]+)\])?", operation[match.end() :]
                )
                if slices and all(slices):
                    if len(set(slices)) == 1 and slices[0] in names:
                        yield reg, accessor, width(slices[0]), 1
                        continue
                    if all(
                        re.fullmatch(r"(?:\d+|\w+-1|\w+)(?::\d+)?", s)
                        and all(
                            a.isdecimal() or a.removesuffix("-1") in names
                            for a in s.split(":")
                        )
                        for s in slices
                    ):
                        ranges = set()
                        for s in slices:
                            top, _, bottom = s.partition(":")
                            hi, lo = width(top), width(bottom or top)
                            if not isinstance(hi, int) or not isinstance(lo, int):
                                break
                            ranges.update(range(lo, hi + 1))
                        else:
                            while ranges:
                                lo = min(ranges)
                                hi = lo
                                while hi in ranges:
                                    ranges.remove(hi)
                                    hi += 1
                                yield reg, accessor, lo, hi - lo
                            continue
            yield reg, accessor, 0, n


def private_system_spaces(rows: list[dict]) -> dict[str, tuple[int, int]]:
    spaces = {}
    for row in rows:
        if row.get("state") != "AArch64":
            continue
        for a in row.get("accessors", ()):
            family = a.get("name", "").removeprefix("A64.")
            if family not in {
                "SYS",
                "SYSL",
                "SYSP",
                "MRS",
                "MSRregister",
                "MRRS",
                "MSRRregister",
            }:
                continue
            for entry in a["encoding"]:
                enc = entry["encodings"]
                if enc["op1"]["_type"] != "Values.EquationValue":
                    continue
                pattern = "".join(
                    "x" * width
                    if enc[key]["_type"] == "Values.EquationValue"
                    else enc[key]["value"].strip("'")
                    for key, width in zip(FIELDS, (2, 3, 4, 4, 3), strict=True)
                )
                assert len(pattern) == 16 and all(x in "01x" for x in pattern)
                spaces[family] = (
                    int("".join("0" if x == "x" else "1" for x in pattern), 2),
                    int(pattern.replace("x", "0"), 2),
                )
    return spaces


def system_gprs(
    node: object, helpers: dict[str, str], write: bool = False
) -> Iterator[tuple[str, bool]]:
    if isinstance(node, list):
        for child in node:
            yield from system_gprs(child, helpers)
    elif isinstance(node, dict):
        match node.get("_type"):
            case "AST.Assignment":
                yield from system_gprs(node["val"], helpers)
                yield from system_gprs(node["var"], helpers, True)
                return
            case "AST.Function":
                if node["name"] == "X":
                    for arg in node["arguments"]:
                        yield arg["value"], write
                elif body := helpers.get(node["name"]):
                    for part in re.finditer(r"\bX\{[^}]*\}\((\d+)\)", body):
                        yield part[1], bool(re.match(r"\s*=(?!=)", body[part.end() :]))
        for child in node.values():
            yield from system_gprs(child, helpers)


def system_terms(
    node: dict, helpers: dict[str, str], usage: str, el: int | None = None
) -> tuple[tuple[str, str], ...]:
    def truth(test: dict, level: int, host: bool | None) -> bool | None:
        kind = test["_type"]
        if kind == "AST.Bool":
            return test["value"]
        if kind == "AST.Function":
            if test["name"] == "EffectivelyAtEL0InHost":
                return host is True
            if test["name"] == "EffectivelyAtEL0NotInHost":
                return host is False
        if kind == "AST.UnaryOp" and test["op"] == "!":
            value = truth(test["expr"], level, host)
            return None if value is None else not value
        if kind == "AST.BinaryOp":
            left, right = test["left"], test["right"]
            if left.get("_type") == "AST.DotAtom" and [
                part.get("value") for part in left["values"]
            ] == ["PSTATE", "EL"]:
                if target := re.fullmatch(r"EL([0-3])", str(right.get("value", ""))):
                    return {
                        "==": level == int(target[1]),
                        "!=": level != int(target[1]),
                    }.get(test["op"])
            a, b = truth(left, level, host), truth(right, level, host)
            if test["op"] == "&&":
                return False if False in (a, b) else True if a is b is True else None
            if test["op"] == "||":
                return True if True in (a, b) else False if a is b is False else None
        return None

    def paths(
        tree: dict | list, level: int, host: bool | None
    ) -> Iterator[frozenset[tuple[str, bool]]]:
        if isinstance(tree, list):
            for arm in tree:
                active = truth(arm["condition"], level, host)
                if active is not False:
                    yield from paths(arm["access"], level, host)
                if active is True:
                    return
            yield frozenset()
        elif tree["_type"] == "Accessors.Permission.SystemAccess":
            yield from paths([tree], level, host)
        elif tree.get("name") not in {
            "Undefined",
            "AArch64_SystemAccessTrap",
            "AArch64_SystemAccessTraptoEL1orEL2",
            "AArch64_FGDTSystemAccessTrap",
            "EXLOCKException",
            "UnimplementedIDRegister",
            "Halt",
            "AArch64_nLSTGTrap",
        }:
            yield frozenset(system_gprs(tree, helpers))

    outcomes = {
        roles
        for level in (range(4) if el is None else (el,))
        for host in ((False, True), (None, False), (None, True), (None,))[level]
        for roles in paths(node, level, host)
    }
    terms = set()
    for source, write in set().union(*outcomes):
        conditional = any((source, write) not in path for path in outcomes)
        if not write and source in {"t", "t2"}:
            if usage == "Absent":
                continue
            conditional |= usage == "Optional"
        action = ("Conditional" if conditional else "") + ("Write" if write else "Read")
        terms.add((source, action))
    return tuple(sorted(terms))


def source_ranges(node: object) -> Iterator[tuple[int, int]]:
    if isinstance(node, list):
        for child in node:
            yield from source_ranges(child)
    elif isinstance(node, dict):
        if node.get("_type") == "AST.SquareOp" and node["var"].get("name") == "X":
            (arg,) = node["arguments"]
            if arg["_type"] == "AST.Integer":
                yield arg["value"], 1
            else:
                first = arg["right"]["value"]
                yield first, arg["left"]["value"] - first + 1
        for child in node.values():
            yield from source_ranges(child)


def system_access(system: System, helpers: dict[str, str]) -> list[str]:
    private = private_system_spaces(system.descriptions)
    operations = {group: key >> 14 for key, group, _, _ in system.ops}
    uses = {key: use for key, _, _, use in system.ops}
    plans: dict[tuple[str, ...], int] = {("None",) * 5: 0}
    subjects: dict[int, int] = {}
    cache = {}

    def plan(access: dict, usage: str) -> int:
        key = id(access), usage
        if key in cache:
            return cache[key]
        entries = []
        for el in [None, 0, 1, 2, 3]:
            terms = system_terms(access, helpers, usage, el)
            if not terms:
                entries.append("None")
                continue
            (action,) = {a for _, a in terms}
            source = {("t",): "Single", ("t", "t2"): "Pair", ("30",): "Link"}[
                tuple(k for k, _ in terms)
            ]
            entries.append(f"Some(({source},Access::{action}))")
        cache[key] = plans.setdefault(tuple(entries), len(plans))
        return cache[key]

    nvcr = None
    for row in system.descriptions:
        if row.get("state") != "AArch64":
            continue
        if row["name"] == "VNCR_EL2":
            (nvcr,) = (
                x["rangeset"][0]
                for f in row["fieldsets"]
                for x in f["values"]
                if x.get("name") == "BADDR"
            )
        for a in row.get("accessors", ()):
            family = a.get("name", "").removeprefix("A64.")
            if family not in operations:
                continue
            for enc in a["encoding"]:
                bits = "".join(
                    enc["encodings"][k]["value"].strip("'") for k in FIELDS[1:]
                )
                code = operations[family] << 14 | int(bits, 2)
                subjects[code] = plan(a["access"], uses[code])
    assert nvcr and set(subjects) == set(uses)
    banks = [
        [
            f"SysReg::{reg}_EL{el}"
            for reg in ("ELR", "SPSR", "ESR", "TINDEX", "STINDEX", "VBAR", "FAR")
        ]
        for el in range(1, 4)
    ]
    pending = {}
    for reg, field in [("ISR_EL1", "A"), ("HCR_EL2", "VSE"), ("SCR_EL3", "DSE")]:
        bit = aarch64_float.fields(system.descriptions, reg)[field]
        assert bit.bit_count() == 1
        pending["SERROR" if field == "A" else field] = bit.bit_length() - 1
    register_plans = {}
    slices = {}
    for name, a, _ in system.accessors:
        family = a["name"].removeprefix("A64.")
        role = plan(a["access"], "Required")
        assert register_plans.setdefault((name, family), role) == role
        if family == "MSRregister":
            ranges = set(source_ranges(a["access"]))
            if ranges:
                (slices[name],) = ranges
    lines = [
        "use crate::aarch64::effects::{ranges::Access,system::{Argument,Argument::*}};",
        "type Role=Option<(Argument,Access)>;",
        "pub(in crate::aarch64) const BANKS:[[super::super::SysReg;7];3]={use super::super::SysReg;["
        + ",".join("[" + ",".join(bank) + "]" for bank in banks)
        + "]};",
        *(
            f"pub(in crate::aarch64) const {field}:u32={bit};"
            for field, bit in pending.items()
        ),
        f"pub(in crate::aarch64) const BASE:(u32,u32)=({nvcr['start']},{nvcr['width']});",
        f"pub(in crate::aarch64) static OPERATIONS:[u8;{len(subjects)}]={[subjects[k] for k in sorted(subjects)]};",
        f"pub(in crate::aarch64) static PLANS:[[Role;5];{len(plans)}]=[",
        *("[" + ",".join(p) + "]," for p in plans),
        "];",
    ]
    for table, families in [
        ("MOVES", ("MRS", "MSRregister")),
        ("PAIRS", ("MRRS", "MSRRregister")),
    ]:
        pairs = {}
        for n in system.names:
            profile = tuple(register_plans.get((n, f), 0) for f in families)
            if table == "MOVES" or any(profile):
                pairs[n] = profile
        if table == "MOVES":
            lines.append(
                f"pub(in crate::aarch64) static MOVES:[[u8;2];{len(pairs)}]={list(map(list, pairs.values()))};"
            )
        else:
            lines.append(
                "pub(in crate::aarch64) fn pair(s:super::super::SysReg)->Option<[u8;2]>{use super::super::SysReg;match s{"
            )
            lines.extend(f"SysReg::{n}=>Some({list(v)})," for n, v in pairs.items())
            lines.append("_=>None,}}")
    lines.extend(
        [
            "pub(in crate::aarch64) fn source(s:super::super::SysReg)->Option<(u32,u32)>{use super::super::SysReg;match s{",
            *(f"SysReg::{n}=>Some({v})," for n, v in slices.items()),
            "_=>None,}}",
        ]
    )
    for group, fs in [
        ("REGISTER", ["MRS", "MSRregister", "MRRS", "MSRRregister"]),
        ("OPERATION", ["SYS", "SYSL", "SYSP"]),
    ]:
        (space,) = {private[k] for k in fs}
        lines.append(f"pub(in crate::aarch64) const PRIVATE_{group}:(u16,u16)={space};")
    return lines


@dataclass(frozen=True)
class ProgramCounter:
    first: int | None
    write: bool
    test: str
    fault: bool


def selected_case(decode: str, fields: Spans, mask: int, value: int) -> str:
    case = re.search(r"case ([\w:]+) of", decode)
    assert case
    key = "".join(
        format(constant(n, {}, fields, mask, value), f"0{fields[n][1]}b")
        for n in case[1].split("::")
    )
    return next(
        body
        for k, body in re.findall(r"when '([01 ]+)' =>(.*?)(?=when '|\Z)", decode, re.S)
        if k.replace(" ", "") == key
    )


def pc_access(
    op: str, decode: str, fields: Spans, mask: int, value: int, slots: tuple[str, ...]
) -> ProgramCounter | None:
    op = re.sub(r"//[^\n]*", "", op)
    decode = re.sub(r"//[^\n]*", "", decode)
    reads = re.findall(
        r"\bPC64\(\)(?:\[63:(\d+)\])?|\bThisInstrAddr(?:\{[^}]*\})?\(", op
    )
    low = min((int(b or 0) for b in reads), default=None)
    write = "BranchTo{" in op
    test = "Some(true)"
    if "AArch64_ExceptionReturn(" in op:
        write = True
    if re.search(
        r"\bAArch64_(?:CallSupervisor|CallHypervisor|CallSecureMonitor|SoftwareBreakpoint|TakeException)\(",
        op,
    ):
        low, write = 0, True
    if "Halt(" in op:
        low = 0
    fault = "AArch64_ConditionalFault(" in op
    if fault:
        low, write = 0, True
        test = branch_test(op, decode, fields, mask, value, slots)
    elif "BranchNotTaken(" in op:
        test = branch_test(op, decode, fields, mask, value, slots)
    elif re.search(
        r"if source_is_sp then\s+if [^\n]+ then\s+X\{64\}\(d\) = [^;]+PC64\(\)", op
    ):
        if m := re.search(
            r"if (\w+) == '([01])' then\s*if n == 31 then source_is_sp = TRUE;", decode
        ):
            names = declarations(decode)
            if constant(m[1], names, fields, mask, value) != int(m[2]):
                return None
            start, width = fields[names["n"].removeprefix("UInt(").removesuffix(")")]
            assert width == 5
            test = f"(((inst.fields >> {start}) & 31)!=31).then_some(false)"
        else:
            arm = selected_case(decode, fields, mask, value)
            if "source_is_sp = TRUE;" not in arm:
                return None
            test = "None"
    return ProgramCounter(low, write, test, fault) if low is not None or write else None


@dataclass(frozen=True)
class General:
    reads: tuple[tuple[str, str], ...]
    writes: tuple[tuple[str, bool], ...]
    path: str


def updates(shared: ET.Element) -> dict[str, dict[str, bool]]:
    """Register assignments on normal completion of the memory operation."""
    result = {}
    for section in shared.iter("pstext"):
        source = "".join(section.itertext())
        header = re.search(
            r"^func (Update\w+Registers)\((\w+) : \w+, fault : boolean,", source, re.M
        )
        if not header:
            continue
        name, var = header.groups()
        normal = source.rsplit("\n    else\n", 1)[1]
        guard = re.search(
            rf"if {var}\.stage == MOPSStage_Prologue \|\| !{var}\.implements_option_a then",
            normal,
        )
        assert guard
        result[name] = {
            m[1]: m.start() > guard.start()
            for m in re.finditer(rf"X\{{64\}}\(({var}\.\w+)\)\s*=", normal)
        }
    return result


def general(
    operation: str,
    decode: str,
    fields: Spans,
    mask: int,
    word: int,
    slots: tuple[str, ...],
    updates: dict[str, dict[str, bool]],
) -> General | None:
    op = re.sub(r"//[^\n]*", "", operation)
    decode = re.sub(r"//[^\n]*", "", decode)
    names, _, width = decode_values(decode, fields, mask, word)
    names.update(re.findall(r"(\w+\.\w+)\s*=\s*(UInt\(\w+\));", decode))
    writeback = names.get("wback", names.get("writeback", "FALSE"))
    if check := re.fullmatch(r"(\S+) == '([01])'", writeback):
        wb = constant(check[1], names, fields, mask, word) == int(check[2])
    else:
        assert writeback in {"TRUE", "FALSE"}
        wb = writeback == "TRUE"
    sp = set(
        re.findall(
            r"if (\w+) == 31 then\s*(?:CheckSPAlignment\(\);\s*)?(?:\w+ = )?SP\{", op
        )
    )

    if "when SystemHintOp_CHKFEAT" in op:
        # Allocated hints have their own Code in the instruction tree.
        return None
    if "case CRm::op2 of" in decode and "source_is_sp" in decode:
        names.update(
            re.findall(
                r"\b(\w+) = (\d+|TRUE|FALSE);",
                selected_case(decode, fields, mask, word),
            )
        )

    def location(var: str) -> str:
        var, _, delta = var.partition("+")
        expr = names.get(var, var)
        if expr.isdigit():
            return (
                f"Fixed(Register::X{expr})" if expr != "31" else "Fixed(Register::XZR)"
            )
        if var == "n" and names.get("source_is_sp") == "TRUE":
            return "Fixed(Register::SP)"
        name = re.fullmatch(r"UInt\((\w+)\)", expr)
        assert name, (var, expr, decode)
        pos, bits = fields[name[1]]
        assert bits == 5
        if delta and delta != "0":
            return f"Plus({pos},{delta})"
        stack = var in sp or any(
            re.fullmatch(rf"Slot::StackRegister\(RegisterClass::[WX], {pos}\)", s)
            for s in slots
        )
        if mask >> pos & 31 == 31:
            n = word >> pos & 31
            return "Fixed(Register::SP)" if stack and n == 31 else location(str(n))
        return f"Stack({pos})" if stack else f"X({pos})"

    def expand(var: str) -> Iterator[str]:
        if var.endswith("+i"):
            loop = re.search(r"for i = (\d+) to (\d+) do", op)
            assert loop
            for i in range(int(loop[1]), int(loop[2]) + 1):
                yield var[:-1] + str(i)
        else:
            yield var

    writes = {}
    for target in re.findall(r"\bX\{[^}]*\}\(([\w+ ]+)\)\s*=(?!=)", op):
        if target == "n" and "SP{64}() = address;" in op and not wb:
            continue
        for var in expand(target.replace(" ", "")):
            writes[location(var)] = False
    path = "Conditional" if "ConditionHolds(" in op else "Always"
    if "Constraint_NOP" in decode:
        path = "Constrained"
    if call := re.search(r"\b(Update\w+Registers)\((\w+),", op):
        stage = re.search(
            rf"case (\S+) of\s*when '([01]+)' => {call[2]}\.stage = MOPSStage_Prologue;",
            decode,
        )
        assert stage
        prologue = constant(stage[1], names, fields, mask, word) == int(stage[2], 2)
        for var, optional in updates[call[1]].items():
            writes[location(var)] = optional and not prologue
        path = "Checked"
    inputs = {}
    # A paired SP/X access is a single register field with the SP interpretation of 31.
    uses_sp = "if source_is_sp then" in op or sp
    for var, accessor, lo, n in gpr_reads(op, decode, fields, mask, word):
        if accessor == "SP" and uses_sp:
            continue
        if var == "m" and not wb and names.get(var) == "ARBITRARY : integer":
            continue
        role = f"Coverage::range({arg(lo)},{arg(n)})"
        if accessor == "ShiftReg" and "MOD datasize" in op:
            kind = re.fullmatch(r"DecodeShift\((\w+)\)", names["shift_type"])
            assert kind
            shift = constant(kind[1], names, fields, mask, word)
            if shift != 3:
                role = f"Coverage::shift({n},{str(shift == 0).lower()},values,{location('m')}.register(word))"
        elif re.search(rf"LSL\(X\{{64\}}\({var}\), shift\)", op):
            role = f"Coverage::range(0,64-{width('shift')})"
        elif "result[pos+15:pos] = imm;" in op:
            role = f"Coverage::outside({n},{arg(width('pos'))},16)"
        elif "(reg::reg)[imm+3:imm]" in op:
            role = f"Coverage::all(u128::from(u64::from({arg(width('flagmask'))}).rotate_left({arg(width('imm'))})))"
        elif f"operand{1 if var == 'n' else 2}[55:0]" in op:
            role = "Coverage::range(0,56)"
        elif "mask[UInt(tag)] = '1'" in op:
            assert "AArch64_AllocationTagFromAddress(address)" in op
            role = (
                "Coverage::range(56,4)"
                if var == "n"
                else f"Coverage::tag_mask(values,{location('n')}.register(word))"
            )
        elif "AArch64_AddressWithAllocationTag(operand, rtag)" in op and var == "n":
            role = "Coverage::outside(64,56,4)"
        elif var == "t" and "AArch64_AllocationTagFromAddress(data)" in op:
            role = "Coverage::range(56,4)"
        elif var == "t" and "AArch64_AddressWithAllocationTag(X{64}(t), tag)" in op:
            role = "Coverage::outside(64,56,4)"
        elif var == "15" and "PSTATE.PACM" in op:
            if not any(k.endswith("1716") and v == "TRUE" for k, v in names.items()):
                continue
            role = "Coverage::optional(64)"
        elif var == "16" and "PSTATE.PACM" in op:
            if "if source_is_sp then" in op:
                base = location("n")
                if base == "Fixed(Register::SP)":
                    role = "Coverage::optional(64)"
                elif base.startswith("Stack("):
                    role = f"if {base}.register(word)==Register::SP {{Coverage::optional(64)}}else{{Coverage::default()}}"
                else:
                    continue
            else:
                role = "Coverage::optional(64)"
        for part in expand(var):
            reg = location(part) if part else "Fixed(Register::SP)"
            if reg != "Fixed(Register::XZR)":
                inputs[reg, role] = None
    if not inputs and not writes:
        return None
    return General(tuple(inputs), tuple(writes.items()), path)


def emit_general(forms: list[Form]) -> list[str]:
    roles: dict[str, int] = {}
    plans: dict[General, list[str]] = {}
    for f in forms:
        if f.general:
            plans.setdefault(f.general, []).append(f.name)
    lines = [
        "use crate::aarch64::effects::{general::{Field::*,General,Path},ranges::Coverage};",
        "pub(in crate::aarch64) fn general(code:Code)->General{match code{",
    ]
    for plan, codes in plans.items():
        terms = ",".join(
            f"({place},{roles.setdefault(role, len(roles))})"
            for place, role in plan.reads
        )
        writes = ",".join(
            f"({place},{str(optional).lower()})" for place, optional in plan.writes
        )
        arm = "|".join(f"Code::{name}" for name in codes)
        lines.append(
            f"{arm}=>General{{reads:&[{terms}],writes:&[{writes}],path:Path::{plan.path}}},"
        )
    lines.extend(
        [
            "_=>General::default(),}}",
            "pub(in crate::aarch64) fn coverage(id:u8, word:u32,values:&impl RegisterValues)->Coverage{match id{",
        ]
    )
    lines.extend(f"{k}=>{expr}," for expr, k in roles.items())
    lines.append("_=>unreachable!(),}}")
    return lines
