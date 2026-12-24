import re
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree as ET

from ..arm.decode import diagram, pattern, remaining
from ..arm.fields import declarations, span
from ..arm.slot import Slot
from ..arm.system import register_fields, sync_fields
from ..names import lookup as lookup_names
from . import (
    alias,
    effects,
    memory,
    registers,
    requirements,
    selector,
    sysop,
    system,
    vector,
)
from . import float as fp
from . import format as formatter
from .branch import expansion
from .decode import Patterns, identify
from .requirements import Encoding
from .selector import Selector
from .vector import wire

type Span = tuple[int, int]
type Wire = tuple[Span, ...]


@dataclass(frozen=True)
class Relative:
    wire: Wire
    shift: int
    signed: bool
    subtract: bool
    align: int


@dataclass(frozen=True)
class Form:
    name: str
    mnemonic: str
    mask: int
    value: int
    relative: Relative | None
    operands: tuple[Slot, ...]
    branch: bool
    group: str
    readers: tuple[str, ...]
    excluded: tuple[tuple[int, int], ...] = ()
    ignored: int = 0
    unpredictable: str = ""
    aliases: tuple[alias.Alias, ...] = ()
    should: tuple[int, int] = (0, 0)
    logical: int | None = None
    selector: Selector | None = None
    catch_all: bool = False
    upper: bool = False
    unused_index: tuple[str, bool] | None = None
    first: int = 0
    template: str = ""
    expansion: str = ""
    nzcv: str = ""
    mops: str = ""
    transition: str = ""
    execution: str = ""
    requirements: Encoding = (((),), ())
    choice: str = ""
    pc: registers.ProgramCounter | None = None
    general: registers.General | None = None
    lanes: str = ""
    ffr: str = ""
    region: str | None = None
    vector_memory: str = ""
    floating: fp.Operation | None = None
    merge: tuple[int, bool] | None = None
    element_copy: bool = False
    shift: str = ""
    product: str = ""
    lookup: str = ""
    simd: str = ""
    predicate: str = ""
    matrix: str = ""
    transfer: tuple[str, str] | None = None
    barrier: str = ""
    state: str = ""
    tied: int | None = None


def text(element: ET.Element) -> str:
    return "".join(element.itertext())


def relative(
    decode: str, execute: str, names: tuple[str, ...], fields: dict[str, Span]
) -> tuple[Relative, bool]:
    declaration = re.compile(r"\blet\s+(\w+)\s*:[^=;]+=\s*([^;]+);")
    bases = {"PC64()": 0}
    for var, expr in declaration.findall(execute):
        if page := re.fullmatch(
            r"PC64\(\)\[(\d+):(\d+)\]::Zeros\{(\d+)\}", "".join(expr.split())
        ):
            top, start, zeros = map(int, page.groups())
            if top == 63 and start == zeros:
                bases[var] = zeros
    for var, expr in declaration.findall(decode):
        extended = re.fullmatch(
            r"(SignExtend|ZeroExtend)\{(?:\d+)?\}\((.+)\)", "".join(expr.split())
        )
        if extended is None:
            continue
        parts = extended[2].split("::")
        shift = 0
        if zero := re.fullmatch(r"Zeros\{(\d+)\}|'(0+)'", parts[-1]):
            shift = int(zero[1]) if zero[1] else len(zero[2])
            parts.pop()
        if tuple(parts) != names:
            continue
        for base, align in bases.items():
            address = rf"{re.escape(base)}\s*([+-])\s*{var}\b"
            if use := re.search(address, execute):
                branch = re.search(r"\bBranchTo\{\d+\}\(\s*" + address, execute)
                return Relative(
                    tuple(fields[n] for n in names),
                    shift,
                    extended[1] == "SignExtend",
                    use[1] == "-",
                    align,
                ), branch is not None
    raise ValueError(f"no PC-relative transform for {names}")


def operand_slots(
    tables: vector.Tables,
    symbols: list[tuple[str, Wire]],
    scales: dict[Wire, int] | None = None,
    selection: selector.Selector | None = None,
) -> tuple[Slot, ...]:
    result = []
    tokens = iter(symbols)
    for name, parts in tokens:
        match name:
            case "<label>":
                slot = Slot("Address")
            case "<cond>":
                slot = Slot("Condition", f"({wire(parts)})")
            case (
                "<imm>"
                | "<immr>"
                | "<imms>"
                | "<lsb>"
                | "<uimm6>"
                | "<uimm4>"
                | "<shift>"
                | "<mask>"
                | "<nzcv>"
                | "<imm6>"
                | "<imm16>"
                | "<index>"
                | "<reason>"
            ):
                if scales and parts in scales:
                    slot = Slot("Scaled", f"({wire(parts)}, {scales[parts]})")
                else:
                    slot = Slot("Immediate", f"({wire(parts)})")
            case "<R>":
                number, field = next(tokens)
                assert number == "<t>"
                slot = Slot("BitRegister", f"({field[0][0]}, {parts[0][0]})")
            case _ if selection is not None and name == selection.symbol:
                slot = Slot(
                    "Selector",
                    f"(super::Selector::{selection.variant()}, {wire(parts)})",
                )
            case _ if re.fullmatch(r"<[WX][a-z]\|W?SP>", name):
                ((start, width),) = parts
                assert width == 5
                result.append(tables.register(name[1], start, stack=True))
                continue
            case _ if re.fullmatch(r"<[WX]\([st]\+1\)>", name):
                ((start, width),) = parts
                assert width == 5
                slot = Slot("Next", f"(RegisterClass::{name[1]}, {start})")
            case _ if re.fullmatch(r"<[WXBHSDQ][a-z]+\d?>", name):
                ((start, width),) = parts
                assert width == 5
                result.append(tables.register(name[1], start))
                continue
            case _:
                raise ValueError(f"unknown operand {name}")
        result.append(slot)
    return tuple(result)


def omissions(
    mnemonic: str,
    code: str,
    slots: tuple[Slot, ...],
    defaults: list[tuple[Wire, int, str]],
) -> tuple[alias.Alias, ...]:
    result = []
    for j in range(len(defaults)):
        count = len(slots) - len(defaults) + j
        tests = []
        for ((start, width),), raw, _ in defaults[j:]:
            tests.append(
                f"bits & {((1 << width) - 1) << start:#x} == {raw << start:#x}"
            )
        result.append(
            alias.Alias(
                mnemonic,
                code.upper(),
                " && ".join(tests),
                tuple(f"{s}.read(inst)" for s in slots[:count]),
                (
                    *(f"ops[{i}]" for i in range(count)),
                    *(op for _, _, op in defaults[j:]),
                ),
                (),
            )
        )
    return tuple(result)


def direct(
    tables: vector.Tables,
    enc: ET.Element,
    mnemonic: str,
    symbols: list[tuple[str, Wire]],
    definitions: dict[str, ET.Element],
    selection: selector.Selector | None,
) -> tuple[tuple[Slot, ...], tuple[alias.Alias, ...]]:
    slots = []
    default = None
    template = enc.find("asmtemplate")
    assert template is not None
    optional = re.search(r"\{(?:,\s*)?#?(<\w+>|\w+)(?:\|#<\w+>)?\}$", text(template))
    if symbols and not optional and all(s not in selector.HINTS for s, _ in symbols):
        return operand_slots(tables, symbols, selection=selection), ()
    for name, parts in symbols:
        definition = definitions[name]
        if choices := selector.HINTS.get(name):
            ((start, width),) = parts
            hints = [""] * (1 << width)
            for row in definition.findall(".//tbody/row"):
                raw = int(row.findtext("entry[@class='bitfield']", ""), 2)
                label = row.findtext("entry[@class='symbol']")
                value = choices[label or ""]
                assert hints[raw] in ("", f"super::Hint::{value}")
                hints[raw] = f"super::Hint::{value}"
                if label == "[absent]":
                    default = raw, f"Operand::Hint({hints[raw]})"
            assert all(hints)
            slots.append(Slot("Hint", f"({start}, &[{', '.join(hints)}])"))
        else:
            slots.extend(operand_slots(tables, [(name, parts)], selection=selection))
            if optional and optional[1] == name:
                if selection and selection.symbol == name and selection.numeric:
                    definition = definitions[selection.numeric]
                if m := re.search(
                    r"Defaults to ([WX])(\d+|ZR) if absent", text(definition)
                ):
                    raw = 31 if m[2] == "ZR" else int(m[2])
                    default = raw, f"Operand::reg(Register::{m[1]}{m[2]})"
                else:
                    m = re.search(r"defaulting to (\d+)", text(definition))
                    assert m, name
                    default = int(m[1]), f"Operand::Immediate({m[1]})"
    if not symbols and (
        literal := text(template).strip().removeprefix(mnemonic).strip()
    ):
        if reg := re.fullmatch(r"([WX])(\d+)", literal):
            operand = f"Operand::reg(Register::{reg[0]})"
        else:
            assert literal in {"CSYNC", "DSYNC"}
            operand = f"Operand::Hint(super::Hint::{literal.title()})"
        slots.append(Slot("Fixed", f"({operand})"))
    if optional:
        assert default is not None and symbols[-1][0] == optional[1]
        return tuple(slots), omissions(
            mnemonic, enc.attrib["name"], tuple(slots), [(symbols[-1][1], *default)]
        )
    return tuple(slots), ()


def forms(
    source: Path,
    index: ET.Element,
    tables: vector.Tables,
    shared: ET.Element,
    constants: dict[str, str],
) -> list[Form]:
    operands = partial(operand_slots, tables)
    result = []
    selected = {}
    classes = {
        row.attrib["encname"]: group.attrib["id"]
        for group in index.iterfind("iclass_sect")
        for row in group.iterfind(".//tr[@iformfile]")
    }
    scalable = {
        node.attrib["iclass"]
        for group in ("sve", "sme")
        for node in index.iterfind(
            f"hierarchy/node[@groupname='{group}']//node[@iclass]"
        )
    }
    integer = {
        node.attrib["iclass"]
        for group in ("dpimm", "dpreg", "control", "ldst")
        for node in index.iterfind(
            f"hierarchy/node[@groupname='{group}']//node[@iclass]"
        )
    }
    for group in index.iterfind("iclass_sect"):
        kind = group.attrib["id"]
        if not group.findall(".//tr[@iformfile]"):
            continue
        _, _, index_fields, _ = diagram(group.findall("regdiagram/box"))
        columns = [
            index_fields[text(x)]
            for x in group.findall("instructiontable/thead/tr/th[@class='bitfields']")
        ]
        entries = group.findall(".//tr[@iformfile]")
        for row in entries:
            catch_all = len(entries) > 1 and all(
                not (c.text or "").strip() for c in row.findall("td[@class='bitfield']")
            )
            selected.setdefault(row.attrib["encname"], (kind, [], columns, catch_all))[
                1
            ].append(row)
    checks = {
        m[1]: text(section)
        for section in shared.iter("pstext")
        if (
            m := re.search(
                r"^func (Check\w+ConstrainedUnpredictable)\(", text(section), re.M
            )
        )
    }
    for filename in sorted(
        {r.attrib["iformfile"] for r in index.iterfind(".//tr[@iformfile]")}
    ):
        root = ET.parse(source / filename).getroot()
        operation_asl = "\n".join(
            text(s) for s in root.findall("ps_section/ps[@secttype='Operation']/pstext")
        )
        execute = "\n".join(text(s) for s in root.findall("ps_section/ps/pstext"))
        post = "\n".join(
            text(s) for s in root.findall("ps_section/ps/pstext[@section='Postdecode']")
        )
        for cls in root.findall("classes/iclass"):
            decode = "\n".join(text(s) for s in cls.findall("ps_section/ps/pstext"))
            for enc in cls.findall("encoding"):
                syntax = enc.findall("asmtemplate/a")
                name = enc.attrib["name"]
                entry = selected.get(name)
                if entry is None:
                    continue
                template = enc.find("asmtemplate")
                assert template is not None
                addressed = (
                    entry[0] in memory.CLASSES
                    or entry[0].startswith("sve_mem_")
                    or (
                        (
                            "<PNg>" in text(template)
                            or "<HV>" in text(template)
                            or "ZA[<Wv>" in text(template)
                            or "ZT0" in text(template)
                        )
                        and "[<Xn|SP>" in text(template)
                    )
                    or (
                        entry[0].startswith("sve_")
                        and re.search(
                            r"\[<(?:Zn>\.|Xn\|SP>, <(?:Zm>\.|Xm>))", text(template)
                        )
                        is not None
                    )
                )
                if (
                    entry[0] in scalable
                    and not addressed
                    and entry[0] != "mortlach_zero"
                    and "<HV>" not in text(template)
                    and not re.search(r"ZA(?:\.(?:[BHSDQ]|<T>))?\[<Wv>", text(template))
                    and "ZT0" not in text(template)
                    and not vector.register_operands(text(template))
                ):
                    continue
                definitions = {
                    e.findtext("symbol", ""): node
                    for e in root.findall("explanations/explanation")
                    if name in e.get("enclist", "").split(", ")
                    for node in e
                    if "encodedin" in node.attrib
                }
                mask, value, fields, should = diagram(
                    cls.findall("regdiagram/box") + enc.findall("box")
                )
                mnemonic = enc.find("docvars/docvar[@key='mnemonic']")
                assert mnemonic is not None
                references = {
                    s: tuple(
                        f.strip()
                        for f in node.attrib["encodedin"].strip("() ").split("::")
                        if f.strip()
                    )
                    for s, node in definitions.items()
                }
                symbols = [
                    (
                        text(a),
                        tuple(span(f, fields) for f in references[text(a)]),
                    )
                    for a in syntax
                ]
                upper = text(template).split()[0].endswith("{2}")
                if upper:
                    suffix = definitions["2"]
                    assert fields[suffix.attrib["encodedin"]] == (30, 1)
                    assert [
                        (
                            r.findtext("entry[@class='bitfield']"),
                            r.findtext("entry[@class='symbol']"),
                        )
                        for r in suffix.findall(".//tbody/row")
                    ] == [("0", "[absent]"), ("1", "[present]")]
                    symbols = [(s, w) for s, w in symbols if s != "2"]
                selection = selector.selector(
                    classes[name], text(template), definitions, fields, decode
                )
                if selection:
                    symbols = [
                        (s, selection.wire if s == selection.symbol else parts)
                        for s, parts in symbols
                        if s != selection.numeric
                    ]
                excluded = ()
                ignored = 0
                unused_index = vector.unused_index(decode, fields)
                logical = None
                constraint = ""
                mops = ""
                preferred_register = None
                first = 0
                omitted = ()
                _, index_rows, columns, _ = entry
                selections = [
                    memory.selection(
                        row,
                        columns,
                        fields,
                        decode,
                        mask,
                        value,
                        enc.get("bitdiffs", ""),
                    )
                    for row in index_rows
                ]
                if len(selections) == 1:
                    ((mask, value, excluded),) = selections
                else:
                    allocated = [
                        p for m, v, ex in selections for p in remaining(m, v, ex)
                    ]
                    excluded = tuple(
                        (m & ~mask, v & ~mask)
                        for m, v in remaining(mask, value, allocated)
                    )
                if entry[0] == "mortlach_zero":
                    ((symbol, ((start, width),)),) = symbols
                    assert symbol == "<mask>" and width == 8
                    slots = (Slot("TileMask", f"({start})"),)
                    target, branch = None, False
                elif addressed:
                    body = decode + "\n" + post
                    names = constants | declarations(body)
                    before, _, address = (
                        text(template).split(maxsplit=1)[1].rpartition("[")
                    )
                    syntax = "[" + address
                    writeback = (
                        "Post"
                        if re.search(r"\]\s*,", syntax)
                        else "Pre"
                        if "]!" in syntax
                        else "None"
                    )
                    vectors = {}
                    for term in re.findall(r"<Z[nm]>\.(?:[SD]|<T>)", syntax):
                        layout, reserved = vector.vector_form(
                            term, fields, definitions, body, mask, value, tables
                        )
                        vectors[term] = f"&{layout}"
                        excluded = tuple(dict.fromkeys((*excluded, *reserved)))
                    form, redundant = memory.addressing(
                        fields,
                        names,
                        mask,
                        value,
                        syntax,
                        writeback,
                        definitions,
                        vectors,
                    )
                    if redundant:
                        ignored = 1 << redundant[0]
                    constraint = memory.constraints(body, names, fields, writeback)
                    base = next(
                        i
                        for i, (symbol, _) in enumerate(symbols)
                        if symbol in {"<Xn|SP>", "<Zn>"}
                    )
                    if re.search(r"<[ZP]\w+>|ZA\[<Wv>|ZT0", before):
                        separate_list = []
                        for part in re.findall(
                            r"\{[^}]+\}|(?:\[[^]]*\]|[^,{}\[])+", before
                        ):
                            part = part.strip()
                            if selection and part == selection.symbol:
                                separate_list.extend(
                                    operands(
                                        [(part, selection.wire)], selection=selection
                                    )
                                )
                            elif part:
                                slot, reserved = vector.operand(
                                    part,
                                    fields,
                                    definitions,
                                    body,
                                    mask,
                                    value,
                                    tables,
                                )
                                separate_list.append(slot)
                                excluded = tuple(dict.fromkeys((*excluded, *reserved)))
                        separate = tuple(separate_list)
                    elif before.startswith("{"):
                        slot, reserved = vector.operand(
                            before.rstrip(", "),
                            fields,
                            definitions,
                            body,
                            mask,
                            value,
                            tables,
                        )
                        separate = (slot,)
                        excluded = tuple(dict.fromkeys((*excluded, *reserved)))
                    else:
                        separate = operands(symbols[:base], selection=selection)
                    slots = (
                        *separate,
                        Slot("Memory", reference=form),
                    )
                    target, branch = None, False
                elif entry[0] in {
                    "systeminstrs",
                    "syspairinstrs",
                }:
                    slots = tuple(
                        Slot("SysOp")
                        if s == "<op1>"
                        else Slot("Next", f"(RegisterClass::X, {parts[0][0]})")
                        if s == "<Xt2>"
                        else operands([(s, parts)])[0]
                        for s, parts in symbols
                        if s not in {"<Cn>", "<Cm>", "<op2>"}
                    )
                    constraint = "super::SysOp::unpredictable(bits)"
                    target, branch = None, False
                elif "<pstatefield>" in definitions:
                    slots = (Slot("Pstate"), Slot("PstateImmediate"))
                    omitted = system.pstate_aliases(
                        source, root, name, fields, mask, value
                    )
                    target, branch = None, False
                elif "<systemreg>" in definitions:
                    parts = tuple(fields[s] for s in references["<systemreg>"])
                    assert sum(w for _, w in parts) == 15
                    assert all(
                        lo == start + w for (lo, _), (start, w) in pairwise(parts)
                    )
                    assert re.search(
                        r"sys_op0\s*:[^=;]+=\s*'1'\s*::\s*"
                        + references["<systemreg>"][0]
                        + r";",
                        decode,
                    )
                    transfer = re.search(
                        r"\bAArch64_SysReg(Read|Write)(?:128)?\(", execute
                    )
                    assert transfer is not None
                    slots = tuple(
                        Slot(
                            "System",
                            f" {{ start: {parts[-1][0]}, write: {str(transfer[1] == 'Write').lower()} }}",
                        )
                        if symbol == "<systemreg>"
                        else Slot("Next", f"(RegisterClass::X, {wire_parts[0][0]})")
                        if symbol == "<Xt+1>"
                        else operands([(symbol, wire_parts)])[0]
                        for symbol, wire_parts in symbols
                        if symbol not in {"<op0>", "<op1>", "<Cn>", "<Cm>", "<op2>"}
                    )
                    target, branch = None, False
                elif entry[0] in {"memcms", "memset_go"}:
                    slots = operands(symbols)
                    condition = memory.mops_constraints(checks, decode, execute)
                    mops = memory.mops(decode, execute, fields, mask, value)
                    constraint = alias.condition(condition, fields, mask, value)
                    target, branch = None, False
                elif entry[0] == "addsub_immtags":
                    field, scale = re.findall(
                        r"\bLSL\(ZeroExtend\{\d+\}\((\w+)\),\s*(\w+)\)", decode
                    )[0]
                    slots = operands(symbols, {(fields[field],): int(constants[scale])})
                    target, branch = None, False
                elif entry[0] in {"addsub_imm", "movewide"}:
                    assert tuple(s for s, _ in symbols[-2:]) == ("<imm>", "<shift>")
                    ((_, width),) = symbols[-2][1]
                    ((select, count),) = symbols[-1][1]
                    names = declarations(decode)
                    if match := re.fullmatch(
                        r"if (\w+) == '0' then Zeros\{(\d+)\}::(\w+) else \3::Zeros\{\2\}",
                        names["imm"],
                    ):
                        step, infer = int(match[2]), True
                        assert fields[match[1]] == (select, count)
                    else:
                        pos = re.fullmatch(r"UInt\((\w+)\) << (\d+)", names["pos"])
                        assert pos and fields[pos[1]] == (select, count)
                        step, infer = 1 << int(pos[2]), False
                    slot = Slot(
                        "Shifted",
                        f" {{ wire:{wire(symbols[-2][1])}, width: {width}, select: {select}, count: {count}, step: {step}, kind:super::ImmShift::Lsl, infer: {str(infer).lower()},signed:false }}",
                    )
                    slots = (*operands(symbols[:-2]), slot)
                    target, branch = None, False
                elif entry[0] == "log_imm":
                    (n,) = re.findall(
                        r"DecodeBitMasks\{\w+\}\((\w+),\s*\w+,\s*\w+,\s*TRUE\)", decode
                    )
                    logical, size = fields["imms"]
                    assert (
                        size == 6
                        and fields["immr"] == (logical + 6, 6)
                        and fields[n] == (logical + 12, 1)
                    )
                    symbols[-1] = (symbols[-1][0], (fields[n], *symbols[-1][1]))
                    width = 32 << ((value >> fields["sf"][0]) & 1)
                    slots = (
                        *operands(symbols[:-1]),
                        Slot("Logical", f"({logical}, {width})"),
                    )
                    target, branch = None, False
                elif entry[0] in {"minmax_imm", "compfault_imm"}:
                    symbol, parts = symbols[-1]
                    sign = re.search(
                        r"\bis an? (signed|unsigned) immediate\b",
                        text(definitions[symbol]),
                        re.IGNORECASE,
                    )
                    assert sign is not None, name
                    slot = (
                        Slot("Signed", f"({wire(parts)}, {sum(w for _, w in parts)})")
                        if sign[1].lower() == "signed"
                        else Slot("Immediate", f"({wire(parts)})")
                    )
                    slots = (*operands(symbols[:-1]), slot)
                    target, branch = None, False
                elif entry[0] in {
                    "log_shift",
                    "addsub_shift",
                    "addsub_ext",
                    "addsub_pt",
                }:
                    extended = entry[0] == "addsub_ext"
                    if len(symbols) == 4:
                        assert "LSL #<amount>" in text(template)
                        (number,) = symbols[-2][1]
                        modifier = (0, 0)
                    else:
                        (number,) = symbols[-3][1]
                        (modifier,) = symbols[-2][1]
                    (amount,) = symbols[-1][1]
                    assert number[1] == 5
                    reg_class = symbols[0][0][1]
                    reg = f"RegisterForm {{ class: RegisterClass::{reg_class}, register: {number[0]}, modifier: ({modifier[0]}, {(1 << modifier[1]) - 1}), amount: ({amount[0]}, {(1 << amount[1]) - 1}), extended: {str(extended).lower()} }}"
                    slots = (*operands(symbols[:2]), Slot("Modified", f"({reg})"))
                    if extended:
                        sp = " || ".join(
                            f"inst.fields & {31 << start:#x} == {31 << start:#x}"
                            for symbol, ((start, _),) in symbols[:2]
                            if symbol.endswith("SP>")
                        )
                        assert sp
                        preferred_register = (
                            f"{reg}.preferred(inst.fields, {sp}).into()"
                        )
                    target, branch = None, False
                elif entry[0] in {"bitfield", "extract"}:
                    size = 32 << ((value >> fields["sf"][0]) & 1)
                    for key in ("immr", "imms"):
                        if key in fields:
                            start, width = fields[key]
                            mask |= (((1 << width) - 1) & ~(size - 1)) << start
                    slots = operands(symbols)
                    target, branch = None, False
                elif selection and selection.kind == "Pattern":
                    prefix = text(template).split(maxsplit=1)[1].partition("{")[0]
                    roles = dict(symbols)
                    pattern_slots = []
                    for term in prefix.split(","):
                        term = term.strip()
                        if term.startswith(("<Z", "<P")):
                            slot, exclusions = vector.operand(
                                term, fields, definitions, decode, mask, value, tables
                            )
                            excluded = tuple(dict.fromkeys((*excluded, *exclusions)))
                        else:
                            (slot,) = operands([(term, roles[term])])
                        pattern_slots.append(slot)
                    assert "defaulting to ALL" in text(definitions[selection.symbol])
                    defaults = [
                        (
                            roles[selection.symbol],
                            dict(selection.names)["ALL"],
                            "Operand::Pattern(super::PredicatePattern::ALL)",
                        )
                    ]
                    pattern_slots.append(
                        Slot(
                            "Selector",
                            f"(super::Selector::Pattern,{wire(roles[selection.symbol])})",
                        )
                    )
                    if "<imm>" in roles:
                        imm = definitions["<imm>"].attrib["encodedin"]
                        assert declarations(decode)["imm"] == f"UInt({imm}) + 1"
                        defaults.append((roles["<imm>"], 0, "Operand::Immediate(1)"))
                        pattern_slots.append(
                            Slot("Biased", f"({wire(roles['<imm>'])},1)")
                        )
                    slots = tuple(pattern_slots)
                    omitted = omissions(mnemonic.attrib["value"], name, slots, defaults)
                    target, branch = None, False
                elif entry[0] == "asimdimm":
                    syntax = text(template)
                    destination = syntax.split(maxsplit=1)[1].split(",")[0].strip()
                    if destination.startswith("<V"):
                        dest, reserved = vector.operand(
                            destination,
                            fields,
                            definitions,
                            decode,
                            mask,
                            value,
                            tables,
                        )
                        excluded = tuple(dict.fromkeys((*excluded, *reserved)))
                    else:
                        (dest,) = operands(symbols[:1])
                    slots = (
                        dest,
                        vector.modified_immediate(syntax, definitions, fields),
                    )
                    target, branch = None, False
                elif (
                    entry[0] in scalable
                    or "<Wv>" in definitions
                    or "ZT0" in text(template)
                    or any(
                        s.startswith(("<V", "<Z", "<P")) or s == "<d>"
                        for s, _ in symbols
                    )
                ):
                    vector_slots = []
                    field_names = dict(symbols)
                    reserved = list(excluded)
                    terms = re.findall(
                        r"ZT0\{\[[^]]*\]\}|\{[^}]+\}(?:\[[^]]*\])?|(?:\[[^]]*\]|[^,{}\[])+",
                        re.sub(
                            r"\{\[(<imm>)\]\}",
                            r"[\1]",
                            re.sub(
                                r"\{,\s*<shift>\}$",
                                "",
                                text(template).partition(" ")[2].lstrip(),
                            ),
                        ),
                    )
                    if entry[0] in scalable:
                        first = vector.size_operand(terms, definitions)
                    for term in terms:
                        term = term.strip().removeprefix("#")
                        if not term:
                            continue
                        if scalar := re.fullmatch(
                            r"([BHSDQ]|<V[ab]?>|<R>)(<(?:dn|[dnm])>)", term
                        ):
                            slot, exclusions = vector.scalar(
                                scalar[1], scalar[2], definitions, fields, tables
                            )
                            vector_slots.append(slot)
                            reserved.extend(exclusions)
                        elif term.startswith(
                            (
                                "<V",
                                "V<",
                                "<Z",
                                "<P",
                                "{",
                                "ZA0<HV>",
                                "ZA.",
                                "ZA[",
                                "ZT0",
                            )
                        ):
                            slot, exclusions = vector.operand(
                                term, fields, definitions, decode, mask, value, tables
                            )
                            vector_slots.append(slot)
                            reserved.extend(exclusions)
                        elif term == "<index>":
                            parts = vector.index(definitions[term], fields)
                            vector_slots.extend(operands([(term, parts)]))
                        elif re.fullmatch(r"<(?:imm\d?|const)>", term):
                            if term == "<imm>" and "<shift>" in definitions:
                                slot, exclusions = (
                                    vector.shifted(definitions, fields),
                                    [],
                                )
                            else:
                                slot, exclusions = vector.numeric(
                                    definitions[term], fields, decode
                                )
                            vector_slots.append(slot)
                            reserved.extend(exclusions)
                            if slot.kind == "VectorLogical":
                                assert slot.position is not None
                                logical = slot.position
                        elif term in {"<shift>", "<fbits>"} and entry[0] in {
                            "asimdshf",
                            "asisdshf",
                        }:
                            vector_slots.append(
                                vector.shift(definitions[term], fields, decode)
                            )
                        elif term == "0.0":
                            vector_slots.append(
                                Slot(
                                    "Fixed",
                                    "(Operand::Float(super::FloatImm::new(0.0)))",
                                )
                            )
                        elif term.isdecimal():
                            vector_slots.append(
                                Slot("Fixed", f"(Operand::Immediate({int(term)}))")
                            )
                        elif term in {"<shift>", "<rotate>"}:
                            slot, exclusions = vector.numbers(definitions[term], fields)
                            vector_slots.append(slot)
                            reserved.extend(exclusions)
                        else:
                            vector_slots.extend(
                                operands(
                                    [(term, field_names[term])], selection=selection
                                )
                            )
                    slots = tuple(vector_slots)
                    excluded = tuple(dict.fromkeys(reserved))
                    target, branch = None, False
                elif entry[0] in {"floatimm", "float2fix"}:
                    names = declarations(decode)
                    symbol, parts = symbols[-1]
                    if symbol == "<fbits>":
                        relation = re.fullmatch(
                            r"(\d+) - UInt\((\w+)\)", names["fracbits"]
                        )
                        assert relation and parts == (fields[relation[2]],)
                        slot = Slot("Fraction", f"({wire(parts)}, {relation[1]})")
                    else:
                        expanded = re.fullmatch(
                            r"VFPExpandImm\{\}\((\w+)\)", names["imm"]
                        )
                        assert expanded and parts == (fields[expanded[1]],)
                        ((_, width),) = parts
                        assert width == 8
                        slot = Slot("Float", f"({wire(parts)})")
                    slots = (*operands(symbols[:-1]), slot)
                    target, branch = None, False
                elif "<label>" in references:
                    slots = operands(symbols, selection=selection)
                    target, branch = relative(
                        decode, execute, references["<label>"], fields
                    )
                else:
                    slots, omitted = direct(
                        tables,
                        enc,
                        mnemonic.attrib["value"],
                        symbols,
                        definitions,
                        selection,
                    )
                    if text(template).rstrip().endswith(", #0.0"):
                        slots += (
                            Slot(
                                "Fixed", "(Operand::Float(super::FloatImm::new(0.0)))"
                            ),
                        )
                    target, branch = None, False
                variable = 0
                for _, parts in symbols:
                    for start, width in parts:
                        variable |= ((1 << width) - 1) << start
                if variable | mask | should[0] != 0xFFFF_FFFF:
                    missing = 0xFFFF_FFFF & ~(variable | mask | should[0])
                    allocated = remaining(mask, value, excluded)
                    (fixed,) = {
                        v & missing for m, v in allocated if m & missing == missing
                    }
                    assert all(m & missing == missing for m, _ in allocated), name
                    mask |= missing
                    value |= fixed
                readers = tuple(f"{slot}.preferred(inst)" for slot in slots)
                if preferred_register is not None:
                    readers = (*readers[:-1], preferred_register)
                if Slot("SysOp") in slots:
                    spellings = sysop.aliases(source, name.upper(), readers)
                elif Slot("Pstate") in slots:
                    spellings = ()
                else:
                    spellings = alias.aliases(
                        source,
                        root,
                        enc,
                        fields,
                        mask,
                        value,
                        execute,
                        readers,
                        definitions,
                        tables,
                    )
                operation = mnemonic.attrib["value"]
                # Readers follow the spelling. A repeated register field has one editable value.
                tied = None
                if (
                    slots
                    and slots[0].kind in {"Vector", "List", "Scalar"}
                    and slots[0] in slots[1:]
                ):
                    tied = slots.index(slots[0], 1)
                    slots = slots[:tied] + slots[tied + 1 :]
                    first = 0 if first == tied else first - (first > tied)
                    assert len(set(slots)) == len(slots)
                identities = [(name.upper(), operation, mask, value)]
                if text(template).split()[0] == operation + "<bt>":
                    suffix = definitions["<bt>"]
                    start, width = fields[suffix.attrib["encodedin"]]
                    assert (
                        name.startswith(operation + "_")
                        and not spellings
                        and not omitted
                    )
                    identities = []
                    for row in suffix.findall(".//tbody/row"):
                        key = row.findtext("entry[@class='bitfield']", "")
                        assert len(key) == width
                        spelling = operation + row.findtext(
                            "entry[@class='symbol']", ""
                        )
                        fixed, bits = pattern(key, start)
                        identities.append(
                            (
                                spelling + name[len(operation) :].upper(),
                                spelling,
                                mask | fixed,
                                value | bits,
                            )
                        )
                result.extend(
                    Form(
                        ident,
                        spelling,
                        fixed,
                        bits,
                        target,
                        slots,
                        branch,
                        classes[name],
                        readers,
                        excluded,
                        ignored,
                        constraint,
                        spellings + omitted,
                        should,
                        logical,
                        selection,
                        entry[3],
                        upper,
                        unused_index,
                        first,
                        text(template),
                        expansion(entry[0], decode, fields, bits) if branch else "",
                        ""
                        if mops
                        else effects.nzcv(
                            operation_asl,
                            decode,
                            fields,
                            fixed,
                            bits,
                            slots,
                        ),
                        mops,
                        effects.transition(operation_asl, fields),
                        effects.execution(operation_asl, decode, fields),
                        requirements.encoding(
                            cls, enc, decode, operation_asl, fields, fixed, bits
                        ),
                        registers.choice(entry[0], spelling, operation_asl),
                        registers.pc_access(
                            operation_asl, decode, fields, fixed, bits, slots
                        ),
                        registers.general(
                            operation_asl,
                            decode + "\n" + post,
                            fields,
                            fixed,
                            bits,
                            slots,
                        )
                        if (entry[0] in integer and entry[0] != "condsel")
                        or entry[0] == "sve_int_cterm"
                        or entry[0].startswith(
                            (
                                "sve_int_arith_vl",
                                "sve_int_arith_svl",
                                "sve_int_read_vl",
                                "sve_int_read_svl",
                            )
                        )
                        else None,
                        registers.lanes(operation_asl, decode, fields, fixed, bits)
                        if addressed and entry[0] in scalable
                        else "",
                        registers.ffr(operation_asl, decode, fields),
                        registers.vector_selection(
                            operation_asl, decode, fields, fixed, bits
                        ),
                        registers.vector_memory(
                            operation_asl, decode + "\n" + post, fields, fixed, bits
                        )
                        if entry[0] in integer
                        else "",
                        fp.operation(
                            operation_asl, decode + "\n" + post, fields, fixed, bits
                        ),
                        fp.merge(operation_asl, decode + "\n" + post, fields),
                        entry[0] in {"asimdins", "asisdone", "floatimm"}
                        or "FPConvOp_MOV_FtoI" in operation_asl
                        or (
                            entry[0] == "floatdp1"
                            and "result[0+:esize] = operand;" in operation_asl
                        ),
                        registers.vector_shift(operation_asl, decode, fields),
                        fp.product(operation_asl, decode),
                        registers.lookup(operation_asl, decode, fields, fixed, bits),
                        registers.simd(
                            entry[0], operation_asl, decode, fields, fixed, bits
                        ),
                        registers.predicate(entry[0], operation_asl, decode),
                        registers.matrix(entry[0], operation_asl),
                        memory.transfer(
                            entry[0],
                            operation_asl,
                            decode + "\n" + post,
                            fields,
                            fixed,
                            bits,
                            slots,
                        ),
                        effects.barrier(operation_asl, fields),
                        effects.state(operation_asl),
                        tied,
                    )
                    for ident, spelling, fixed, bits in identities
                )
    return sorted(result, key=lambda f: f.name)


def generate(source: Path, register_source: Path, output: Path) -> None:
    index = ET.parse(source / "encodingindex.xml").getroot()
    vectors = vector.Tables()
    shared = ET.parse(source / "shared_pseudocode.xml").getroot()
    constants = {
        name: val
        for section in shared.iter("pstext")
        for name, val in re.findall(
            r"\bconstant\s+(\w+)\s*:[^=;]+=\s*(\d+);", text(section)
        )
    }
    rows = forms(source, index, vectors, shared, constants)
    targets = list(dict.fromkeys(f.relative for f in rows if f.relative is not None))
    # Bare registers use shifted-register forms; MOV constants try a halfword before a mask.
    ordered = sorted(
        rows,
        key=lambda f: (
            f.group not in {"log_shift", "addsub_shift"},
            f.logical is not None,
            f.mnemonic == "MOVN",
        ),
    )
    aliases = [a for f in ordered for a in f.aliases]
    upper_names = {
        n
        for f in rows
        if f.upper
        for n in (f.mnemonic, *(a.mnemonic for a in f.aliases))
    }
    names = sorted(
        {f.mnemonic for f in rows}
        | {a.mnemonic for a in aliases}
        | {n + "2" for n in upper_names}
    )
    assert all(names[names.index(n) + 1] == n + "2" for n in upper_names)
    masks: defaultdict[int, list[tuple[int, Form]]] = defaultdict(list)
    classes: Patterns = defaultdict(list)
    for form in rows:
        if form.catch_all:
            classes[form.group].append((form.mask, form.value, form.name))
            continue
        patterns = remaining(form.mask, form.value, form.excluded)
        assert patterns, form.name
        for mask, value in patterns:
            for held, group in masks.items():
                if any(not (v ^ value) & mask & held for v, _ in group):
                    raise ValueError(f"overlapping encoding {form.name}")
            masks[mask].append((value, form))
    assert rows
    lines = [
        "pub(super) mod registers;",
        "pub(super) mod requirements;",
        "pub(super) mod system;",
        "use super::{AddressForm, Code, Form, Mnemonic, ModifierKind, Register, RegisterClass, RegisterForm, Relative, Slot, Writeback, memory};",
    ]
    lines.extend(selector.constants([f.selector for f in rows if f.selector]))
    lines.extend(vectors.emit())
    for kind, items in (("Code", [f.name for f in rows]), ("Mnemonic", names)):
        lines.append(f"impl {kind} {{")
        for i, name in enumerate(items):
            lines.append(f"pub const {name}: Self = Self({i});")
        lines.append(
            f"pub fn all() -> impl ExactSizeIterator<Item=Self> {{ (0..{len(items)}).map(Self) }}"
        )
        lines.append(lookup_names(items, "Self(i)", uppercase=kind == "Code"))
        lines.append(
            "pub const fn name(self)->&'static str { Self::spelling_at(self.0 as usize) } }"
        )
    addressed = {f.mnemonic for f in rows if f.relative is not None}
    addressed.update(a.mnemonic for f in rows if f.relative for a in f.aliases)
    assert all(f.operands[-1] == Slot("Address") for f in rows if f.relative)
    lines.append(
        "impl Mnemonic {#[doc(hidden)] pub const fn takes_target(self)->bool {matches!(self,"
        + "|".join(f"Self::{n}" for n in sorted(addressed))
        + ")}}"
    )
    lines.append("impl Register {")
    register_names = {}
    for cls in (*"WXBHSDQVZP", "PN"):
        group = []
        for i in range(16 if cls in {"P", "PN"} else 32):
            name = f"{cls}ZR" if i == 31 and cls in "WX" else f"{cls}{i}"
            group.append(name)
            lines.append(
                f"pub const {name}: Self = Self {{ class: RegisterClass::{cls}, number: {i} }};"
            )
        if cls in "WX":
            group.append("WSP" if cls == "W" else "SP")
        register_names[cls] = group
    lines.append("}")
    lines.extend(formatter.spellings(register_names))
    layouts = {
        slots: i for i, slots in enumerate(dict.fromkeys(f.operands for f in rows))
    }
    width = 8 if len(layouts) <= 256 else 16
    lines.append("impl Code { pub(super) const fn slots(self) -> &'static [Slot] {")
    lines.append(
        f"const INDEX: [u{width}; {len(rows)}] = {[layouts[f.operands] for f in rows]};"
    )
    lines.append(f"static SLOTS: [&[Slot]; {len(layouts)}] = [")
    for slots in layouts:
        lines.append(f"&[{', '.join(map(str, slots))}],")
    lines.append("]; SLOTS[INDEX[self.0 as usize] as usize] } }")
    lines.append(f"pub(super) static FORMS: [Form; {len(rows)}] = [")
    for f in rows:
        lines.append(
            f"Form {{ value: {f.value | f.should[1]:#010x}, mask: {f.mask | f.should[0]:#010x}, "
            f"branch: {str(f.branch).lower()}, upper: {str(f.upper).lower()}, first: {f.first} }},"
        )
    lines.append("];")
    lines.append(f"pub(super) static RELATIVE: [Relative; {len(targets)}] = [")
    for r in targets:
        lines.append(
            f"Relative {{ wire: {wire(r.wire)}, width: {sum(w for _, w in r.wire)}, shift: {r.shift}, "
            f"signed: {str(r.signed).lower()}, subtract: {str(r.subtract).lower()}, base_mask: {(1 << r.align) - 1} }},"
        )
    lines.append("];")
    lines.append(
        "impl Code { pub(super) fn relative(self) -> Option<&'static Relative> {"
    )
    indices = [
        targets.index(f.relative) if f.relative is not None else len(targets)
        for f in rows
    ]
    lines.append(f"const INDEX: [u8; {len(rows)}] = {indices};")
    lines.append("RELATIVE.get(INDEX[self.0 as usize] as usize) } }")
    conditions: defaultdict[Slot, list[str]] = defaultdict(list)
    for f in rows:
        for slot in f.operands:
            if slot.kind == "Condition":
                conditions[slot].append(f.name)
    lines.append(
        "impl Code {pub(super) fn condition(self, inst:&Instruction)->Option<super::Condition>{let operand=match self {"
    )
    lines.extend(
        " | ".join(f"Self::{name}" for name in codes) + f"=>{slot}.read(inst),"
        for slot, codes in conditions.items()
    )
    lines.append(
        "_=>return None,};let Operand::Condition(c)=operand else {unreachable!()};Some(c)}}"
    )
    page_fields: defaultdict[Slot, list[str]] = defaultdict(list)
    for f in rows:
        if f.group == "ldst_pos" or (f.group == "addsub_imm" and f.mnemonic == "ADD"):
            page_fields[f.operands[-1]].append(f.name)
    lines.append(
        "impl Code { pub(super) fn page_field(self)->Option<(u8,u8,u32)>{ match self {"
    )
    lines.extend(
        " | ".join(f"Self::{name}" for name in names)
        + f" => Some(const {{{slot}.page_field()}}),"
        for slot, names in page_fields.items()
    )
    lines.append("_=>None, } } }")
    expansions: defaultdict[str, list[str]] = defaultdict(list)
    for f in rows:
        if f.expansion:
            expansions[f.expansion].append(f.name)
    lines.append(
        "impl Code {pub(super) fn expansion(self, word:u32)->Option<super::block::Long>{use super::block::Long;Some(match self {"
    )
    lines.extend(
        " | ".join(f"Self::{name}" for name in codes) + f"=>{expr},"
        for expr, codes in expansions.items()
    )
    lines.append("_=>return None,})}}")
    for mask, entries in masks.items():
        for value, form in entries:
            classes[form.group].append((mask, value, form.name))
    canonical = {}
    original = []
    for f in rows:
        if Slot("Pstate") in f.operands:
            canonical[f.name] = "{ super::PstateField::read(word)?; word }"
        constrained, ones = f.should
        if not (f.ignored or constrained or f.logical is not None or f.unused_index):
            continue
        value = "word"
        if mask := f.ignored | constrained:
            value += f" & !{mask:#x}"
        rotation = "0"
        if f.logical is not None:
            field = f"super::immediate::unused_rotation(bits, {f.logical})"
            rotation = f"{field}.unwrap()"
            value += f" & !super::immediate::unused_rotation(word, {f.logical})?"
        index_masks = ["0", "0"]
        if f.unused_index:
            expr, high = f.unused_index
            index_masks[int(high)] = expr
            value += f" & !({expr.replace('bits', 'word')})"
        if ones:
            value += f" | {ones:#x}"
        canonical[f.name] = value
        # An edit may inherit bits only within the same role and should-be polarity.
        original.append(
            (
                f,
                f"[{f.ignored:#x}, {rotation}, {constrained & ~ones:#x}, {ones:#x},{','.join(index_masks)}]",
            )
        )
    overlays = {f.group for f in rows if f.catch_all}
    lines.extend(identify(index, classes, canonical, overlays))
    for name, ty, default, entries in (
        (
            "accepts",
            "bool",
            "true",
            [
                (
                    f,
                    " && ".join(
                        f"(bits & {mask:#x}) != {value:#x}"
                        for mask, value in f.excluded
                    ),
                )
                for f in rows
                if f.excluded
            ]
            + [
                (f, f"matches!(id_{f.group}(bits),Some((c,_)) if c.0 == code.0)")
                for f in rows
                if f.catch_all
            ],
        ),
        ("original_bits", "[u32; 6]", "[0; 6]", original),
        (
            "deviates",
            "bool",
            "false",
            [
                (f, f"bits & {f.should[0]:#x} != {f.should[1]:#x}")
                for f in rows
                if f.should[0]
            ],
        ),
        (
            "unpredictable",
            "bool",
            "false",
            [(f, f.unpredictable) for f in rows if f.unpredictable],
        ),
    ):
        groups: defaultdict[str, list[str]] = defaultdict(list)
        for f, expression in entries:
            groups[expression].append(f"Code::{f.name}")
        qualifier = "const " if name == "accepts" else ""
        lines.append(
            f"pub(super) {qualifier}fn {name}(code: Code, bits: u32) -> {ty} {{ match code {{"
        )
        for expr, codes in groups.items():
            lines.append(f"{' | '.join(codes)} => {expr},")
        lines.append(f"_ => {default}, }} }}")
    lines.extend(alias.emit(rows, ordered, names, vectors, index))
    lines.extend(effects.emit(rows))
    lines.extend(registers.stack(rows))
    lines.extend(formatter.generate(rows))
    output.mkdir(parents=True, exist_ok=True)
    sysregs = system.generate(register_source, source, output / "system.rs")
    lines.extend(sync_fields(sysregs.descriptions))
    lines.extend(memory.transfers(rows, sysregs))
    requirements.generate(rows, sysregs, source, output / "requirements.rs")
    nep = register_fields(sysregs.descriptions, "FPCR")["NEP"]
    lines.append(f"pub(super) const NEP:u32={nep.bit_length() - 1};")
    registers.emit(
        rows, int(constants["MAX_PL"]), output / "registers.rs", sysregs, shared
    )
    (output / "mod.rs").write_text("\n".join(lines) + "\n")
    (output / "notice.xml").write_bytes((source / "notice.xml").read_bytes())
