import re
from collections import defaultdict
from itertools import product
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from .aarch64_decode import pattern, remaining

if TYPE_CHECKING:
    from .aarch64 import Form
    from .aarch64_system import System

CLASSES = {
    "asisdlse",
    "asisdlsep",
    "asisdlso",
    "asisdlsop",
    "memop",
    "memop_unpriv",
    "memop_128",
    "comswap",
    "comswap_unpriv",
    "comswappr",
    "comswappr_unpriv",
    "rcwcomswap",
    "rcwcomswappr",
    "ldstexclr",
    "ldstexclr_unpriv",
    "ldstexclp",
    "ldstord",
    "ldst_gcs",
    "ldapstl_unscaled",
    "ldapstl_simd",
    "ldapstl_writeback",
    "ldiappstilp",
    "ldst_pac",
    "ldsttags",
    "ldst_pos",
    "ldst_unscaled",
    "ldst_unpriv",
    "ldst_immpre",
    "ldst_immpost",
    "ldstpair_off",
    "ldstpair_pre",
    "ldstpair_post",
    "ldstnapair_offs",
    "ldst_regoff",
}

type Spans = dict[str, tuple[int, int]]


def declarations(source: str) -> dict[str, str]:
    return dict(
        re.findall(r"\b(?:let|var|constant)\s+(\w+)\s*:[^;=]+=\s*([^;]+);", source)
    )


def span(expr: str, fields: Spans) -> tuple[int, int]:
    if expr in fields:
        return fields[expr]
    match = re.fullmatch(r"(\w+)\[(\d+)(?::(\d+))?\]", expr)
    if match is None:
        raise ValueError(expr)
    name, top, bottom = match.groups()
    hi, lo = int(top), int(bottom or top)
    start, width = fields[name]
    assert 0 <= lo <= hi < width
    return start + lo, hi - lo + 1


def decode_values(decode: str, fields: Spans, mask: int, word: int):
    names = declarations(decode)

    def field(name: str, grouped: bool = True) -> int | str:
        start, count = span(name, fields)
        limit = (1 << count) - 1
        if (mask >> start) & limit == limit:
            return (word >> start) & limit
        expr = f"(word >> {start}) & {limit}" if start else f"word & {limit}"
        return f"({expr})" if grouped else expr

    def width(expr: str) -> int | str:
        if expr.isdecimal():
            return int(expr)
        if expr in names:
            return width(names[expr])
        if expr in fields:
            return field(expr)
        if cast := re.fullmatch(r"\((.+) as integer\{[\d.]+\}\)", expr):
            return width(cast[1])
        if cast := re.fullmatch(r"(.+) as integer\{[\d.]+\}", expr):
            return width(cast[1])
        if choice := re.fullmatch(
            r"if (\w+(?:\[\d+\])?) == '1' then (.+?) else (.+)", expr
        ):
            cond = field(choice[1])
            if isinstance(cond, int):
                return width(choice[2] if cond else choice[3])
            yes, no = width(choice[2]), width(choice[3])
            if yes == no:
                return yes
            return f"(if {cond}!=0 {{{yes}}}else{{{no}}})"
        if expr.endswith("-1"):
            n = width(expr[:-2])
            return n - 1 if isinstance(n, int) else f"({n} - 1)"
        if m := re.fullmatch(
            r"(UInt|LowestSetBitNZ|HighestSetBitNZ)\(([^()]+)\)", expr
        ):
            source = names.get(m[2], m[2])
            if "::" in source:
                value: int | str = 0
                for part in source.split("::"):
                    v = field(part)
                    _, count = span(part, fields)
                    if value == 0:
                        value = v
                    elif isinstance(value, int) and isinstance(v, int):
                        value = value << count | v
                    else:
                        value = f"(({value} << {count}) | {v})"
                v = value
            else:
                v = field(m[2])
            if m[1] == "UInt":
                return v
            if m[1] == "HighestSetBitNZ":
                return v.bit_length() - 1 if isinstance(v, int) else f"{v}.ilog2()"
            if isinstance(v, int):
                assert v != 0
                return (v & -v).bit_length() - 1
            return f"{v}.trailing_zeros()"
        if m := re.fullmatch(r"(.+?)\s*(<<|\+|\*|\bDIV\b)\s*(.+)", expr):
            a, b = width(m[1]), width(m[3])
            if isinstance(a, int) and isinstance(b, int):
                match m[2]:
                    case "<<":
                        return a << b
                    case "+":
                        return a + b
                    case "*":
                        return a * b
                    case _:
                        return a // b
            operator = "/" if m[2] == "DIV" else m[2]
            return f"({a} {operator} {b})"
        raise ValueError(f"unresolved A64 width: {expr}")

    return names, field, width


def constant(
    expr: str, names: dict[str, str], fields: Spans, mask: int, value: int
) -> int:
    expr = re.sub(r"\(([^()]*\([^()]*\)) as integer\{[\d.]+\}\)", r"\1", expr.strip())
    if expr.isdecimal():
        return int(expr)
    if expr in names:
        return constant(names[expr], names, fields, mask, value)
    if m := re.fullmatch(r"if (.+?) == '([01]+)' then (.+?) else (.+)", expr):
        choice = constant(m[1], names, fields, mask, value) == int(m[2], 2)
        return constant(m[3] if choice else m[4], names, fields, mask, value)
    if "+" in expr:
        return sum(constant(p, names, fields, mask, value) for p in expr.split("+"))
    if m := re.fullmatch(r"UInt\((.+)\)", expr):
        expr = m[1]
    start, width = span(expr, fields)
    bits = ((1 << width) - 1) << start
    if mask & bits != bits:
        raise ValueError(f"variable address scale: {expr}")
    return (value & bits) >> start


def read_address(slot: str, word: str) -> str:
    assert slot.startswith("Slot::Memory(&")
    form = slot.removeprefix("Slot::Memory(&").removesuffix(")")
    return f"{form}.read({word})"


def transfer(
    group: str,
    op: str,
    decode: str,
    fields: Spans,
    mask: int,
    value: int,
    slots: tuple[str, ...],
) -> tuple[str, str] | None:
    if group not in CLASSES and group != "loadlit":
        return None
    names, _, width_of = decode_values(decode, fields, mask, value)

    def size(expr: str) -> int:
        bits = width_of(expr)
        assert isinstance(bits, int), expr
        return bits

    def address(alignment: str | None = None) -> str:
        slot = slots[-1]
        if slot == "Slot::Address":
            return "MemoryAddress::Literal(inst.target)"
        base = read_address(slot, "inst.fields")
        if alignment:
            return f"MemoryAddress::Aligned{{base:{base},size:BlockSize::{alignment}}}"
        kind = "Authenticated" if group == "ldst_pac" else "Base"
        return f"MemoryAddress::{kind}({base})"

    memory = re.search(r"\bMemAtomic(?:RCW)?\{([^}]*)\}", op)
    if not memory:
        descriptor = re.search(r"CreateAccDesc(\w+)\(([^;]+)\);", op)
        if not descriptor or "MemOp_PREFETCH" in op:
            return None
        kind, params = descriptor.groups()
        load = "MemOp_LOAD" in params or kind == "LDAcqPC"
        assert load or "MemOp_STORE" in params
        order = "Relaxed"
        operation = "Transfer"
        if kind in ("ExLDST", "LS64"):
            operation = "Exclusive" if kind == "ExLDST" else "Block"
            if names["acqrel"] == "TRUE":
                order = "Acquire" if load else "Release"
        elif kind == "LOR":
            order = "LimitedAcquire" if load else "LimitedRelease"
        elif kind in ("LDAcqPC", "ASIMDAcqRel", "AcqRel"):
            order = (
                ("Acquire" if kind == "AcqRel" else "AcquireRcpc")
                if load
                else "Release"
            )
        elif kind == "GCS":
            operation = "Gcs"
        else:
            assert kind in ("GPR", "ASIMD", "LDGSTG", "LDGMSTGM")
        alignment = None
        tags = op.count("AArch64_MemTag(")
        if kind == "LS64":
            span = "MemoryRange::single(64)"
        elif kind == "LDGMSTGM":
            (reg,) = re.findall(r"UInt\((\w+)\(\).BS\)", op)
            alignment = {"GMID_EL1": "GmidBs", "DCZID_EL0": "DczidBs"}[reg]
            span = (
                "MemoryRange::DataBlock{element_bytes:16}"
                if "Mem{" in op
                else "MemoryRange::TagBlock"
            )
        elif tags and "Mem{" not in op:
            if "AlignDownSize(address, TAG_GRANULE)" in op:
                alignment = "Bytes(16)"
            span = f"MemoryRange::Tags({tags})"
        elif tags and "TAG_GRANULE}" in op:
            span = f"MemoryRange::contiguous(16,{tags},1)"
        elif "selem" in names:
            item = slots[0]
            assert item.startswith("Slot::List("), item
            if "rpt" in op:
                q, n = fields["Q"]
                assert n == 1
                layout = f"Some(({int(names['selem'])},8<<((inst.fields>>{q})&1)))"
            else:
                layout = "None"
            span = f"MemoryRange::list(const{{{item}}}.read(inst),{layout})"
        else:
            (width,) = re.findall(r"\bMem\{([^}]+)\}", op)
            width_bytes = size(width) // 8
            span = f"MemoryRange::single({width_bytes})"
            if "ispair" in params:
                span = f"MemoryRange::contiguous({width_bytes // 2},2,1)"
        extra = ".tagged()" if tags and "Mem{" in op else ""
        return (
            address(alignment),
            f"Transfer::direct({span},MemoryOperation::{operation},MemoryOrder::{order},{str(load).lower()}){extra}",
        )
    width = memory[1]
    if not width:
        (width,) = re.findall(r"bits\(([^)]+)\)\s*=\s*MemAtomic\{", op)
    bits = size(width)
    acquire = "false"
    if names["acquire"] != "FALSE" and constant("A", names, fields, mask, value):
        test, _, dest = names["acquire"].partition(" && ")
        assert test == "A == '1'"
        acquire = "true"
        if dest:
            reg = dest.split()[0]
            if reg in names:
                reg = names[reg].removeprefix("UInt(").removesuffix(")")
            assert dest.endswith(("!= 31", "!= '11111'"))
            start, n = fields[reg]
            assert n == 5
            acquire = (
                f"(inst.fields>>{start})&31!=31" if start else "inst.fields&31!=31"
            )
    assert names["release"] == "R == '1'"
    release = str(bool(constant("R", names, fields, mask, value))).lower()
    compare = "MemAtomicOp_CAS" in op
    checked = "MemAtomicRCW" in op
    relation = ("Checked" if checked else "") + (
        "CompareExchange" if compare else "Update"
    )
    return (
        address(),
        f"Transfer::atomic({bits // 8},MemoryOperation::{relation},{acquire},{release})",
    )


def zero_blocks(system: System) -> list[str]:
    def types(node: object):
        if isinstance(node, list):
            for arm in node:
                yield from types(arm)
        elif isinstance(node, dict):
            if node.get("name") == "AArch64_MemZero":
                yield node["arguments"][1]["value"]
            elif "access" in node:
                yield from types(node["access"])

    cases = []
    for key, group, name, _ in system.ops:
        calls = set(types(system.operations[key]))
        if not calls:
            continue
        (kind,) = calls
        assert group == "DC"
        size = (
            "DczidTbs"
            if kind in {"CacheType_TagWrite", "CacheType_TagZero"}
            else "DczidBs"
        )
        data = kind in {"CacheType_Data", "CacheType_Data_Tag"}
        payload = "DataBlock{element_bytes:1}" if data else "TagBlock"
        extra = ".tagged()" if kind == "CacheType_Data_Tag" else ""
        cases.append(
            f"super::SysOp::{group}_{name}=>(BlockSize::{size},Transfer::direct(MemoryRange::{payload},MemoryOperation::Transfer,MemoryOrder::Relaxed,false){extra}),"
        )
    assert cases
    return cases


def transfers(forms: list[Form], system: System) -> list[str]:
    groups: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for f in forms:
        if f.transfer:
            groups[f.transfer].append(f.name)
    return [
        "use super::effects::memory::{BlockSize,Plan,Transfer,MemoryAddress,MemoryOperation,MemoryOrder,MemoryRange};",
        "pub(super) fn transfer(inst:&Instruction)->Option<Plan>{Some(match inst.code(){",
        "|".join(f"Code::{f.name}" for f in forms if f.mops) + "=>Plan::Mops,",
        "|".join(f"Code::{f.name}" for f in forms if f.transition)
        + "=>Plan::Transition,",
        "|".join(f"Code::{f.name}" for f in forms if f.pc and f.pc.gcs)
        + "=>Plan::Guarded,",
        "Code::MRS_RS_SYSTEMMOVE|Code::MSR_SR_SYSTEMMOVE|Code::MRRS_RS_SYSTEMMOVEPR|Code::MSRR_SR_SYSTEMMOVEPR=>Plan::System,",
        "Code::SYS_CR_SYSTEMINSTRS|Code::SYSL_RC_SYSTEMINSTRS=>{let(size,transfer)=match super::SysOp::read(inst.fields){",
        *zero_blocks(system),
        "op=>return super::effects::gcs::Gcs::system(op).map(Plan::GuardedSystem),};let base=super::effects::general::Field::X(0).register(inst.fields).into();Plan::Fixed(MemoryAddress::Aligned{base,size},transfer)},",
        *(
            "|".join(f"Code::{n}" for n in codes) + f"=>Plan::Fixed({slot},{action}),"
            for (slot, action), codes in groups.items()
        ),
        *(
            "|".join(
                f"Code::{f.name}"
                for f in forms
                if f.lanes and len(f.operands) == count and f.lanes != "Calculate"
            )
            + f"=>Plan::{kind},"
            for count, kind in ((2, "Whole"), (3, "Predicated"))
        ),
        "_=>return None,})}",
    ]


def constraint_tests(source: str) -> list[str]:
    # ConstrainUnpredictable is an execution choice. Only its triggering predicate is needed.
    predicates = re.findall(
        r"\bif\s+([^;]+?)\s+then\s+(?:(?:var|let)\s+\w+\s*:[^;=]+?=\s*|\w+\s*=\s*)ConstrainUnpredictable\(",
        source,
    )
    if len(predicates) != source.count("ConstrainUnpredictable("):
        raise ValueError("unsupported unpredictable constraint")
    return [" ".join(expr.split()) for expr in predicates]


def constraints(
    source: str, names: dict[str, str], fields: Spans, writeback: str
) -> str:
    parts: list[str] = []
    for expr in constraint_tests(source):
        if expr.startswith("wback && "):
            if writeback == "None":
                continue
            expr = expr.removeprefix("wback && ")

        def register(m: re.Match[str]) -> str:
            field = re.fullmatch(r"UInt\((\w+)\)", names[m[0]])
            assert field is not None
            start, width = fields[field[1]]
            return (
                f"((bits >> {start}) & {(1 << width) - 1})"
                if start
                else f"(bits & {(1 << width) - 1})"
            )

        parts.append(re.sub(r"\b[A-Za-z_]\w*\b", register, expr))
    return " || ".join(parts)


def mops(decode: str, execute: str, fields: Spans, mask: int, word: int) -> str:
    (family,) = re.findall(r"\.implements_option_a = (\w+)OptionA\(\);", execute)
    (selector,) = re.findall(r"case (\S+) of\s*when '[01]+' => \w+\.stage =", decode)
    value = constant(selector, declarations(decode), fields, mask, word)
    (stage,) = [
        name
        for bits, name in re.findall(
            r"when '([01]+)' => \w+\.stage = MOPSStage_(\w+);", decode
        )
        if int(bits, 2) == value
    ]
    assert fields["Rd"] == (0, 5) and fields["Rn"] == (5, 5)
    assert family == "SETGO" or fields["Rs"] == (16, 5)
    return f"Mops{{kind:Kind::{family.title()},stage:Stage::{stage}}}"


def mops_constraints(shared: dict[str, str], decode: str, execute: str) -> str:
    (call,) = re.finditer(r"\b(Check\w+ConstrainedUnpredictable)\(([^)]+)\);", execute)
    source = shared[call[1]]
    formals = re.search(r"^func \w+\(([^)]+)\)", source, re.M)
    assert formals
    params = dict(
        zip(
            (s.partition(":")[0].strip() for s in formals[1].split(",")),
            (s.strip() for s in call[2].split(",")),
            strict=True,
        )
    )
    regs = dict(re.findall(r"(\w+\.\w+)\s*=\s*UInt\((\w+)\);", decode))
    flags = dict(re.findall(r"(\w+\.\w+)\s*=\s*(TRUE|FALSE);", execute))

    def actual(m: re.Match[str]) -> str:
        first, sep, member = m[0].partition(".")
        var = params[first] + sep + member
        return flags[var] if var in flags else regs.get(var, var)

    cases = []
    for test in constraint_tests(source):
        for group in alternatives(re.sub(r"\b[a-zA-Z_]\w*(?:\.\w+)?", actual, test)):
            if any(t in {"FALSE", "!TRUE"} for t in group):
                continue
            cases.append(" && ".join(t for t in group if t not in {"TRUE", "!FALSE"}))
    outcomes = re.findall(r"when Constraint_\w+\s*=>\s*([^;]+);", source)
    assert outcomes
    assert all(
        action.strip() in {"Undefined()", "ExecuteAsNOP()"} for action in outcomes
    )
    return " || ".join(cases)


def addressing(
    fields: Spans,
    names: dict[str, str],
    mask: int,
    value: int,
    template: str,
    writeback: str,
    definitions: dict[str, ET.Element],
    vectors: dict[str, str],
) -> tuple[str, tuple[int, int] | None]:
    vector_base = re.match(r"\[(<Zn>\.(?:[SD]|<T>))", template)
    if vector_base:
        base = f"Vector({vectors[vector_base[1]]})"
    else:
        start, width = fields["Rn"]
        assert width == 5
        base = f"Stack({start})"

    def form(offset: str) -> str:
        return f"AddressForm {{ base:memory::BaseForm::{base}, offset:memory::OffsetForm::{offset}, writeback:Writeback::{writeback} }}"

    expr = names.get("offset")
    if index := re.search(r", (<Zm>\.(?:[SD]|<T>))", template):
        signed = 0
        kind = "Lsl"
        if "<mod>" in template:
            desc = definitions["<mod>"]
            rows = {
                row.findtext("entry[@class='bitfield']"): row.findtext(
                    "entry[@class='symbol']"
                )
                for row in desc.findall(".//tbody/row")
            }
            if "SXTW" in rows.values():
                assert rows == {"0": "UXTW", "1": "SXTW"}
                bit, n = fields[desc.attrib["encodedin"]]
                assert n == 1
                signed = 1 << bit
                kind = "Uxtw"
            else:
                assert set(rows.values()) == {"[absent]", "LSL"}
        elif ext := re.search(r"\b([US]XTW)\b", template):
            kind = ext[1].title()
        shift = amount = mask_bits = 0
        if "<amount>" in template:
            desc = definitions["<amount>"]
            shift, n = fields[desc.attrib["encodedin"]]
            mask_bits = (1 << n) - 1
            amounts = [
                r.findtext("entry[@class='symbol']")
                for r in desc.findall(".//tbody/row")
            ]
            assert amounts == ["[absent]", *(f"#{i}" for i in range(1, 1 << n))]
        elif literal := re.search(r"#(\d+)", template):
            amount = int(literal[1])
        index_form = vectors[index[1]]
        return form(
            f"Vector(&memory::VectorIndex {{register:{index_form},kind:ModifierKind::{kind},signed:{signed},amount:{amount},shift:{shift},mask:{mask_bits}}})"
        ), None
    if writeback == "None" and "<Xm>" in template and "extend_type" not in names:
        start, width = fields[definitions["<Xm>"].attrib["encodedin"]]
        assert width == 5
        amount = re.search(r"LSL #(\d+)", template)
        implicit = "defaulting to XZR" in "".join(definitions["<Xm>"].itertext())
        return form(
            f"Register {{field:{start},shift:{amount[1] if amount else 0},optional:{str(implicit).lower()}}}"
        ), None
    if immediate := re.search(r"#(<(?:imm|offs)>)", template):
        definition = definitions[immediate[1]]
        desc = " ".join("".join(definition.itertext()).split())
        if "MUL VL" in template or "immediate byte offset" in desc:
            parts = [
                span(k.strip(), fields)
                for k in definition.attrib["encodedin"].strip("() ").split("::")
            ]
            bounds = re.search(r"in the range (-?\d+) to (\d+)", desc)
            assert bounds
            width = sum(w for _, w in parts)
            low, high = map(int, bounds.groups())
            scale = (high - low) // ((1 << width) - 1)
            signed = low < 0
            magnitude = width - int(signed)
            limit = scale << magnitude
            assert (
                scale > 0 and low == (-limit if signed else 0) and high == limit - scale
            )
            if "MUL VL" in template:
                return form(
                    f"VectorLength {{wire:&{parts},width:{width},scale:{scale},signed:{str(signed).lower()}}}"
                ), None
            assert scale.bit_count() == 1
            shift = scale.bit_length() - 1
            if len(parts) == 1:
                start, _ = parts[0]
                sign = f"Some({start + width - 1})" if signed else "None"
                return form(
                    f"Immediate {{start:{start},width:{magnitude},shift:{shift},sign:{sign}}}"
                ), None
            assert not signed
            return form(f"Unsigned {{wire:&{parts},shift:{shift}}}"), None
    post = re.search(r"\]\s*,\s*(<\w+>)$", template)
    if post:
        definition = definitions[post[1]]
        start, width = fields[definition.attrib["encodedin"]]
        if post[1] == "<Xm>":
            assert width == 5
            return form(f"Register {{field:{start},shift:0,optional:false}}"), None
        amounts = {
            int(row.findtext("entry[@class='bitfield']", ""), 2): int(
                row.findtext("entry[@class='symbol']", "").removeprefix("#")
            )
            for row in definition.findall(".//tbody/row")
        }
        unit = amounts[0]
        assert amounts == {i: unit << i for i in range(1 << width)}
        return (
            form(f"Multiple {{start:{start},mask:{(1 << width) - 1},unit:{unit}}}"),
            None,
        )
    if (
        not re.search(r"#<\w+>", template.partition("[")[2])
        and "extend_type" not in names
    ):
        offset = re.search(r"#(-?\d+)", template.partition("[")[2])
        size = int(offset[1]) if offset else 0
        return (
            form(f"Fixed({size})"),
            None,
        )
    if expr and expr != "0":
        shift = 0
        if scaled := re.fullmatch(r"LSL\((.+),\s*([^,]+)\)", expr):
            expr, times = scaled.groups()
            shift = constant(times, names, fields, mask, value)
        field = re.fullmatch(r"(Sign|Zero)Extend\{\d*\}\((\w+)\)", expr)
        if field is None:
            raise ValueError(f"unsupported memory offset: {expr}")
        parts = [fields[k.strip()] for k in names.get(field[2], field[2]).split("::")]
        start, size = parts[-1]
        sign = "None"
        if field[1] == "Sign":
            if len(parts) == 1:
                size -= 1
                high = start + size
            else:
                (high, one), _ = parts
                assert one == 1
            sign = f"Some({high})"
        else:
            assert len(parts) == 1
        return (
            form(f"Immediate {{start:{start},width:{size},shift:{shift},sign:{sign}}}"),
            None,
        )
    if "shift" in names and "extend_type" in names:
        assert names["extend_type"] == "DecodeRegExtend(option)"
        scale = names["shift"]
        if scaled := re.fullmatch(r"if S == '1' then (.+) else 0", scale):
            scale = scaled[1]
        shift = constant(scale, names, fields, mask, value)
        index, option, scaled_bit = (fields[k][0] for k in ("Rm", "option", "S"))
        ignored = (scaled_bit, 1) if shift == 0 else None
        return (
            form(
                f"Indexed {{index:{index},option:{option},scaled:{scaled_bit},shift:{shift}}}"
            ),
            ignored,
        )
    raise ValueError(f"unknown addressing form: {template}")


def alternatives(expr: str) -> list[list[str]]:
    """Expand ASL boolean guards into alternatives of simultaneous field tests."""
    depth = 0
    operators: dict[str, list[int]] = {"||": [], "&&": []}
    for m in re.finditer(r"\(|\)|\|\||&&", expr):
        if m[0] == "(":
            depth += 1
        elif m[0] == ")":
            depth -= 1
        elif depth == 0:
            operators[m[0]].append(m.start())
    for op, positions in operators.items():
        if positions:
            terms = [
                alternatives(expr[start + 2 : end].strip())
                for start, end in zip(
                    [-2, *positions], [*positions, len(expr)], strict=True
                )
            ]
            if op == "||":
                return [case for term in terms for case in term]
            return [
                [test for group in case for test in group] for case in product(*terms)
            ]
    if expr.startswith("(") and expr.endswith(")"):
        return alternatives(expr[1:-1].strip())
    return [[expr]]


def selection(
    row: ET.Element,
    columns: list[tuple[int, int]],
    fields: Spans,
    decode: str,
    mask: int,
    value: int,
    bitdiffs: str = "",
) -> tuple[int, int, tuple[tuple[int, int], ...]]:
    exclusions = []
    for (start, width), cell in zip(
        columns, row.findall("td[@class='bitfield']"), strict=True
    ):
        text = (cell.text or "").strip()
        if not text:
            continue
        exclude = text.startswith("!= ")
        text = text.removeprefix("!= ")
        assert len(text) == width
        bits, ones = pattern(text, start)
        if exclude:
            exclusions.append((bits, ones))
        else:
            assert not (value ^ ones) & mask & bits
            mask |= bits
            value |= ones

    def field(expr: str, bits: str) -> tuple[int, int]:
        tested = expected = 0
        for name in expr.split("::"):
            start, width = span(name, fields)
            assert len(bits) >= width
            part, ones = pattern(bits[:width], start)
            tested |= part
            expected |= ones
            bits = bits[width:]
        assert not bits
        return tested, expected

    # Conditions inside an ASL case apply only after its enclosing case has matched.
    predicates = re.findall(
        r"^if ([^;]+?) then\s+EndOfDecode\(Decode_UNDEF\);", decode, re.MULTILINE
    )
    forbidden = re.fullmatch(r"!\(([^()]+)\)", bitdiffs)
    if forbidden:
        predicates.append(forbidden[1])
    for expr, terms in (
        (p, case) for p in predicates for case in alternatives(" ".join(p.split()))
    ):
        comparisons = []
        for term in terms:
            if match := re.fullmatch(r"([\w\[\]:]+) (==|!=) '?([01x]+)'?", term):
                if not all(s.partition("[")[0] in fields for s in match[1].split("::")):
                    break
                test = [field(match[1], match[3])]
                comparisons.append(test if match[2] == "==" else remaining(0, 0, test))
            elif member := re.fullmatch(r"([\w\[\]:]+) IN \{([01x',\s]+)\}", term):
                comparisons.append(
                    [
                        field(member[1], bits)
                        for bits in re.findall(r"[01x]+", member[2])
                    ]
                )
            elif forbidden and expr == forbidden[1]:
                raise ValueError(f"unsupported encoding constraint {bitdiffs}")
            else:
                break
        else:
            for terms in product(*comparisons):
                tested, ones = mask, value
                for part, expected in terms:
                    if (ones ^ expected) & tested & part:
                        break
                    tested |= part
                    ones |= expected
                else:
                    free = tested & ~mask
                    if free.bit_count() == 1:
                        mask |= free
                        value |= free & ~ones
                    else:
                        exclusions.append((free, ones & free))
    return mask, value, tuple(exclusions)
