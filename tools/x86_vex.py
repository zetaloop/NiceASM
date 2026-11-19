from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any

from .x86_encoding import PREFIX, Encodings
from .x86_operands import pattern_calls

type Policy = tuple[str, str]
type Slot = tuple[str, Policy]
type Tests = tuple[tuple[str, tuple[int, ...]], ...]

DOMAINS = {
    "Mode": 3,
    "Memory": 2,
    "Reg": 8,
    "Rm": 8,
    "Reserved": 2,
    "R": 2,
    "Addr16": 2,
}


@dataclass
class View:
    slots: list[dict[int, tuple[str, str, str]]]
    memory: set[int]
    prefix: dict[tuple[int, bool], set[int]]
    tail: int
    index: str
    group: int
    flags: str


def generate(
    enc: Encodings,
    variants: dict,
    specs: dict,
    fields: dict[str, str],
    ids: dict[str, int],
    names: list[str],
    table: Callable[[str], Any],
    output: Path,
) -> None:
    @cache
    def binding(name: str, mode: int, eosz: int) -> tuple[str, str, str]:
        role = {"REG": "R", "RM": "B", "VEXDEST210": "N", "ESRC": "S"}[fields[name]]
        registers = []
        for n in range(16):
            env = dict(MODE=mode, EOSZ=eosz, REXR4=0, REXB4=0, VEXDEST4=0)
            env.update(
                {
                    "R": dict(REG=n & 7, REXR=n >> 3),
                    "B": dict(RM=n & 7, REXB=n >> 3),
                    "N": dict(VEXDEST210=(~n) & 7, VEXDEST3=(~n >> 3) & 1),
                    "S": dict(ESRC=n),
                }[role]
            )
            child = name
            while True:
                t = table(child)
                rule = t.tuple2rule.get(tuple(env[k] for k in t.cnames))
                if rule is None:
                    registers.append(None)
                    break
                (op,) = [
                    o
                    for o in rule.operands
                    if o.type != "imm" and o.name != "ENCODER_PREFERRED"
                ]
                if op.name != "OUTREG" or pattern_calls(rule):
                    raise ValueError(f"Not a register selection: {child}")
                if op.is_ntluf():
                    child = op.lookupfn_name
                    continue
                registers.append(
                    None
                    if op.bits == "XED_REG_ERROR"
                    else op.bits.removeprefix("XED_REG_")
                )
                break
        bank = registers[0]
        if bank is None:
            raise ValueError(f"Missing register zero in {name}")
        offsets = [ids[r] - ids[bank] if r is not None else None for r in registers]
        low = list(range(8))
        policy = {
            tuple(range(16)): "All",
            tuple(low * 2): "Low",
            tuple(low + [None] * 8): "Check",
        }.get(tuple(offsets))
        if policy is None:
            raise ValueError(f"Unknown register numbering: {name} {registers}")
        return role, bank, policy

    @cache
    def size(mode: int, w: int) -> int:
        t = table("OSZ_NONTERM")
        env = dict(MODE=mode, OSZ=0, REXW=w)
        rule = t.tuple2rule[tuple(env[k] for k in t.cnames)]
        return next(int(o.bits, 0) for o in rule.operands if o.name == "EOSZ")

    views: dict[str, View] = {}
    pages: dict[tuple[int, int, int], dict[int, set[tuple[str, Tests]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for p in enc.patterns:
        if p.vv not in (1, 3):
            continue
        record, pred = p.ii, p.constraints
        i = record.inum
        calls = set(pattern_calls(record))
        addr = calls & {"MODRM", "VMODRM_XMM", "VMODRM_YMM"}
        tails = calls - addr
        tail = {(): 0, ("UIMM8",): 1, ("UIMM32",): 4, ("SE_IMM8",): 1}[
            tuple(sorted(tails))
        ]
        index = next(
            (n.removeprefix("VMODRM_") + "0" for n in addr if n.startswith("VMODRM_")),
            "INVALID",
        )
        ops = specs[i]
        memory = any(o.name == "MEM0" for o in ops)
        if memory != bool(addr):
            raise ValueError(f"Address field mismatch: {record.iform_enum}")
        for o in record.operands:
            if (
                o in ops
                or o.type in {"imm", "reg"}
                or (o.type == "imm_const" and o.name in {"BCAST", "MEM0"})
            ):
                continue
            if (o.name, o.lookupfn_name) not in {
                ("BASE0", "ArDI"),
                ("SEG0", "FINAL_DSEG"),
            }:
                raise ValueError(f"Unknown implicit VEX field: {o}")
        rest = {}
        for key, values in pred.items():
            vals = tuple(sorted(values))
            if key in {"MODE", "VEX_PREFIX", "VL", "REXW"}:
                continue
            if key == "MOD":
                rest["Memory"] = {(3,): (0,), (0, 1, 2): (1,)}[vals]
            elif key in {"REG", "RM", "REXR"}:
                rest[{"REG": "Reg", "RM": "Rm", "REXR": "R"}[key]] = vals
            elif key == "EASZ" and vals == (2, 3):
                rest["Addr16"] = (0,)
            elif (
                key in {"VEXDEST210", "VEXDEST3"}
                and set(pred["VEXDEST210"]) == {7}
                and set(pred["VEXDEST3"]) == {1}
            ):
                rest["Reserved"] = (1,)
            elif key != "ZEROING" or 0 not in values:
                raise ValueError(f"Unknown VEX restriction: {key}={vals}")
        fixed = (min(pred.get("REG", [0])) << 3) | min(pred.get("RM", [0]))
        attributes = record.attributes or ()
        flags = (
            " | ".join(
                "Form::" + name
                for name, used in (
                    ("MODRM", "MOD" in pred),
                    ("SIB", memory and 4 in pred.get("RM", ())),
                    (
                        "DISTINCT",
                        "GATHER" in attributes or "NO_REG_MATCH" in attributes,
                    ),
                    ("IMMEDIATE", any(o.name == "IMM0" for o in ops)),
                )
                if used
            )
            or "0"
        )
        (pp,) = pred["VEX_PREFIX"]
        key = (p.vv, p.map_info.map_id, int(p.opcode, 0))
        for w, vl in product(pred.get("REXW", range(2)), pred.get("VL", range(2))):
            prefix = (w << 7) | (vl << 2) | PREFIX[pp]
            by_code = defaultdict(list)
            for mode in pred.get("MODE", range(3)):
                eosz = size(mode, w)
                code = variants[i][(mode, eosz)]
                by_code[code].append(mode)
                if code not in views:
                    views[code] = View(
                        [{} for _ in ops], set(), {}, tail, index, fixed, flags
                    )
                v = views[code]
                if (v.group, v.tail, v.index, v.flags, len(v.slots)) != (
                    fixed,
                    tail,
                    index,
                    flags,
                    len(ops),
                ):
                    raise ValueError(f"Inconsistent encoding fields: {code}")
                v.prefix.setdefault((mode, memory), set()).add(prefix)
                for slot, o in enumerate(ops):
                    if o.name == "MEM0":
                        v.memory.add(slot)
                        continue
                    if o.name == "IMM0":
                        desc = (
                            "Imm4" if "SE_IMM8" in calls else "Imm",
                            "INVALID",
                            "All",
                        )
                    elif o.is_ntluf():
                        desc = binding(o.lookupfn_name, mode, eosz)
                    else:
                        desc = ("Fixed", o.bits.removeprefix("XED_REG_"), "All")
                    if v.slots[slot].setdefault(mode, desc) != desc:
                        raise ValueError(f"Inconsistent operand: {code} {slot}")
            for code, modes in by_code.items():
                tests = dict(rest)
                if len(modes) != 3:
                    tests["Mode"] = tuple(sorted(modes))
                pages[key][(PREFIX[pp] << 2) | (vl << 1) | w].add(
                    (code, tuple(sorted(tests.items())))
                )

    text = [
        "use crate::x86::{Code, Register, OperandKind, DecodeError, Instruction};",
        "use crate::x86::instruction::Layout;",
        "use crate::x86::vex::{Form, Field, Number, Decision, Axis, Head};",
    ]
    shapes: dict[tuple[Slot, ...], int] = {}
    forms = []
    codes = sorted(views)
    numbers = {code: i + 1 for i, code in enumerate(codes)}
    for code in codes:
        v = views[code]
        props = []
        banks = ["INVALID"] * 4
        for slot, options in enumerate(v.slots):
            if not options:
                assert slot in v.memory
                props.append(("Memory", ("All", "All")))
                continue
            ((role, bank),) = {(r, b) for r, b, _ in options.values()}
            if bank != "INVALID":
                banks[slot] = bank
            low = {t for m, (_, _, t) in options.items() if m != 2}
            if len(low) > 1:
                raise ValueError(code)
            p64 = options.get(2, next(iter(options.values())))[2]
            if slot in v.memory:
                assert role == "B"
                role = "Rm"
            props.append((role, (next(iter(low), p64), p64)))
        shape = shapes.setdefault(tuple(props), len(shapes))
        prefixes = set.intersection(*v.prefix.values())
        if not prefixes:
            raise ValueError(f"Missing common prefix: {code}")
        banks_rs = ", ".join(f"Register::{b}" for b in banks)
        forms.append(
            f"Form {{ code: Code::{code}, banks: [{banks_rs}], shape: {shape}, tail: {v.tail}, prefix: {min(prefixes)}, group: {v.group}, flags: {v.flags}, index: Register::{v.index} }}"
        )
    text.append(f"pub(crate) static FORMS: [Form;{len(forms)}]=[{','.join(forms)}];")
    text.append(
        f"pub(crate) static BY_CODE: [u16;{len(names)}]={[numbers.get(n, 0) for n in names]};"
    )
    emit_shapes(text, shapes)
    emit_dispatch(text, enc, pages, numbers)
    output.write_text("\n".join(text))


def emit_shapes(text: list[str], shapes: dict[tuple[Slot, ...], int]) -> None:
    bindings = []
    readers = []
    for slots, s in shapes.items():
        operands = []
        body = []
        kinds = []
        for i, (role, (low, high)) in enumerate(slots):
            operands.append(
                f"(Field::{role},{8 if low != 'All' else 16},{8 if high != 'All' else 16})"
            )
            kinds.append(
                "Memory"
                if role == "Memory"
                else "Immediate"
                if role.startswith("Imm")
                else "Register"
            )
            if role == "Memory":
                continue
            if role.startswith("Imm"):
                value = "tail & 15" if role == "Imm4" else "tail"
                body.append(f"instruction.values[0] = u64::from({value});")
                continue
            if role == "Fixed":
                body.append(f"instruction.registers[{i}] = form.banks[{i}];")
                continue
            source = {"R": "reg", "N": "vvvv", "B": "rm", "Rm": "rm", "S": "suffix"}[
                role
            ]
            expr = f"number.{source}"
            policies = {
                "All": expr,
                "Low": f"{expr} & 7",
                "Check": f"Number::low({expr})?",
            }
            val = (
                policies[high]
                if high == low
                else f"if number.long {{ {policies[high]} }} else {{ {policies[low]} }}"
            )
            line = f"instruction.registers[{i}] = Register(form.banks[{i}].0 + u16::from({val}));"
            body.append(f"if !memory {{ {line} }}" if role == "Rm" else line)
        bindings.append(f"&[{','.join(operands)}]")

        def layout(kinds: list[str]) -> str:
            return (
                "const { Layout::new(&["
                + ",".join("OperandKind::" + s for s in kinds)
                + "]) }"
            )

        register_layout = layout(kinds)
        if "Rm" in [k for k, _ in slots]:
            i = next(i for i, (k, _) in enumerate(slots) if k == "Rm")
            kinds[i] = "Memory"
            register_layout = (
                f"if memory {{ {layout(kinds)} }} else {{ {register_layout} }}"
            )
        body.append(register_layout)
        readers.append(f"{s} => {{ {' '.join(body)} }},")
    text.append(
        f"pub(crate) static FIELDS: [&[(Field,u8,u8)];{len(bindings)}]=[{','.join(bindings)}];"
    )
    text.append(
        "pub(crate) fn operands(form:&Form, number:Number, memory:bool, tail:u32, instruction:&mut Instruction)->Result<Layout,DecodeError>{ Ok(match form.shape {"
    )
    text.extend(readers)
    text.append('_=>unreachable!("invalid operand layout"), }) }')


def emit_dispatch(text: list[str], enc: Encodings, pages: dict, numbers: dict) -> None:
    nodes: dict[tuple[str, tuple[int, ...]], int] = {}
    decisions = []
    edges = []
    blocks = {}

    @cache
    def choose(rules: frozenset[tuple[int, Tests]]) -> int:
        if not rules:
            return 0
        keys = {k for _, ts in rules for k, _ in ts}
        if not keys:
            (value,) = {v for v, _ in rules}
            return value
        name = next(k for k in DOMAINS if k in keys)
        branches = tuple(
            choose(
                frozenset(
                    (v, tuple((k, a) for k, a in ts if k != name))
                    for v, ts in rules
                    if n in dict(ts).get(name, range(DOMAINS[name]))
                )
            )
            for n in range(DOMAINS[name])
        )
        if len(set(branches)) == 1:
            return branches[0]
        if (name, branches) not in nodes:
            nodes[name, branches] = len(numbers) + 1 + len(decisions)
            decisions.append((name, len(edges)))
            edges.extend(branches)
        return nodes[name, branches]

    tables = []
    for space, mp in sorted({(s, m) for s, m, _ in pages}):
        group = next(
            p.map_info
            for p in enc.patterns
            if p.vv == space and p.map_info.map_id == mp
        )
        rows = []
        modrm = (
            {int(k, 0): v for k, v in enc.modrm[group.map_name].items()}
            if group.modrm == "var"
            else {}
        )
        for op in range(256):
            entries = pages.get((space, mp, op), {})
            values = tuple(
                choose(frozenset((numbers[c], t) for c, t in entries.get(k, ())))
                for k in range(16)
            )
            page = blocks.setdefault(values, len(blocks))
            if group.modrm == "yes":
                has = True
            elif group.modrm == "no":
                has = False
            else:
                has = modrm[op] == "XED_ILD_HASMODRM_TRUE"
            rows.append(f"Head {{ page:{page}, modrm:{str(has).lower()} }}")
        label = f"MAP_{space}_{mp}"
        text.append(f"static {label}:[Head;256]=[{','.join(rows)}];")
        tables.append(f"({space},{mp})=>&{label},")
    text.append(
        f"pub(crate) static PAGES:[[u16;16];{len(blocks)}]=[{','.join(str(list(b)) for b in blocks)}];"
    )
    text.append(f"pub(crate) static EDGES:[u16;{len(edges)}]={edges};")
    text.append(f"pub(crate) static DECISIONS:[Decision;{len(nodes)}]=[")
    for axis, start in decisions:
        text.append(f"Decision {{axis:Axis::{axis},start:{start}}},")
    text.extend(
        [
            "];",
            "pub(crate) fn head(space:u8,map:u8,op:u8)->Option<Head>{ let lut=match (space,map){",
            *tables,
            "_=>return None,}; Some(lut[usize::from(op)]) }",
        ]
    )
