from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any

from . import x86_layout
from .x86_encoding import (
    ADDRESS_INDEX,
    PREFIX,
    Encodings,
    Target,
    Tests,
    free_bits,
    ignored_bits,
    modrm_kinds,
    opcode_pages,
    pattern_calls,
)

type Policy = tuple[str, str]
type Slot = tuple[str, Policy]
type Reader = tuple[tuple[Slot, ...], x86_layout.Shape, int, str, str]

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
    table: Callable[[str], Any],
    signatures: dict[str, x86_layout.Shape],
    output: Path,
) -> tuple[dict[str, int], dict[str, int]]:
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
        addr = calls & ADDRESS_INDEX.keys()
        tails = calls - addr
        tail = {(): 0, ("UIMM8",): 1, ("UIMM32",): 4, ("SE_IMM8",): 1}[
            tuple(sorted(tails))
        ]
        index = next((ADDRESS_INDEX[n] for n in addr), "INVALID")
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
        "use crate::x86::{Code, Register, DecodeError, Instruction};",
        "use crate::x86::metadata::OperandLayout;",
        "use crate::x86::vex::{Form, Field, low, Decision, Axis, Head};",
        "use crate::x86::decoder::{Decoder,handler::{Decode,Read}};",
        "struct Layout<const N:usize>;",
    ]
    shapes: dict[Reader, int] = {}
    bank_pool: dict[str, int] = {"INVALID": 0}
    form_pool: dict[str, int] = {}
    leaf_codes: list[str] = []
    leaf_forms: list[int] = []
    encoder_forms: dict[str, int] = {}
    codes = sorted(views)
    targets: dict[str, Target[int, int]] = {}
    for code in codes:
        v = views[code]
        props = []
        banks = ["INVALID"] * 4
        for slot, options in enumerate(v.slots):
            if not options:
                assert slot in v.memory
                props.append(("Memory", ("All", "All")))
                continue
            ((role, bname),) = {(r, b) for r, b, _ in options.values()}
            if bname != "INVALID":
                banks[slot] = bname
            low = {t for m, (_, _, t) in options.items() if m != 2}
            if len(low) > 1:
                raise ValueError(code)
            p64 = options.get(2, next(iter(options.values())))[2]
            if slot in v.memory:
                assert role == "B"
                role = "Rm"
            props.append((role, (next(iter(low), p64), p64)))
        shape_id = shapes.setdefault(
            (tuple(props), signatures[code], v.tail, v.index, v.flags), len(shapes)
        )
        targets[code] = Target(shape_id, len(leaf_codes) + 1)
        prefixes = set.intersection(*v.prefix.values())
        if not prefixes:
            raise ValueError(f"Missing common prefix: {code}")
        bank_ids = [bank_pool.setdefault(b, len(bank_pool)) for b in banks]
        banks_bits = sum(b << (i * 4) for i, b in enumerate(bank_ids))
        idx_id = bank_pool.setdefault(v.index, len(bank_pool))
        form_str = (
            f"Form {{ banks: {banks_bits}, index: {idx_id}, shape: {shape_id}, "
            f"tail: {v.tail}, prefix: {min(prefixes)}, group: {v.group}, flags: {v.flags} }}"
        )
        form_id = form_pool.setdefault(form_str, len(form_pool))
        leaf_codes.append(f"Code::{code}")
        leaf_forms.append(form_id)
        encoder_forms[code] = form_id + 1
    if len(bank_pool) > 8 or len(form_pool) > 256:
        raise ValueError(
            f"VEX pool overflow: banks={len(bank_pool)} forms={len(form_pool)}"
        )
    padded_banks = list(bank_pool) + ["INVALID"] * (8 - len(bank_pool))
    banks_rs = ",".join(f"Register::{b}" for b in padded_banks)
    text.extend(
        [
            f"pub(crate) static BANKS: [Register; 8]=[{banks_rs}];",
            f"pub(crate) static FORMS: [Form;{len(form_pool)}]=[{','.join(form_pool)}];",
            f"pub(crate) static LEAF_CODES: [Code;{len(leaf_codes)}]=[{','.join(leaf_codes)}];",
            f"pub(crate) static LEAF_FORMS: [u8;{len(leaf_forms)}]={leaf_forms};",
        ]
    )
    emit_shapes(text, shapes)
    emit_dispatch(text, enc, pages, targets)
    spellings = ignored_bits(
        text,
        {
            c: {(m, int(mem)): (free_bits(p), 0) for (m, mem), p in v.prefix.items()}
            for c, v in views.items()
        },
    )
    output.write_text("\n".join(text))
    return encoder_forms, spellings


def emit_shapes(text: list[str], shapes: dict[Reader, int]) -> None:
    bindings = []
    readers = []
    for (slots, signature, tail, index, flags), s in shapes.items():
        operands = []
        body = []
        roles = {r for r, _ in slots}
        if "Memory" in roles or "Rm" in roles:
            address = f"d.read_address(instruction,1,Register::{index},{tail})?;"
            if "Rm" in roles:
                body.extend(
                    ["let memory=d.state.r#mod!=3;", f"if memory {{{address}}}"]
                )
            else:
                body.append(address)
        if tail:
            body.append(
                f"let tail=d.vex_tail::<{tail},{str('Form::IMMEDIATE' in flags).lower()}>()?;"
            )
        for i, (role, (low, high)) in enumerate(slots):
            field = "Imm" if role == "Imm4" else role
            operands.append(
                f"(Field::{field},{8 if low != 'All' else 16},{8 if high != 'All' else 16})"
            )
            if role == "Memory":
                continue
            if role.startswith("Imm"):
                value = "tail & 15" if role == "Imm4" else "tail"
                body.append(f"instruction.values[0] = u64::from({value});")
                continue
            if role == "Fixed":
                body.append(f"instruction.registers[{i}] = form.bank({i});")
                continue
            source = {"R": "reg", "N": "vvvv", "B": "rm", "Rm": "rm", "S": "suffix"}[
                role
            ]
            expr = {
                "reg": "d.state.reg | d.state.reg_ext",
                "vvvv": "d.state.vvvv",
                "rm": "d.state.rm | d.state.base_ext",
                "suffix": "(tail as u8)>>4",
            }[source]
            policies = {
                "All": expr,
                "Low": f"({expr}) & 7" if " | " in expr else f"{expr} & 7",
                "Check": f"low({expr})?",
            }
            val = (
                policies[high]
                if high == low
                else f"if d.state.mode==2 {{ {policies[high]} }} else {{ {policies[low]} }}"
            )
            line = f"instruction.registers[{i}] = Register(form.bank({i}).0 + u16::from({val}));"
            body.append(f"if !memory {{ {line} }}" if role == "Rm" else line)
        bindings.append(f"&[{','.join(operands)}]")
        layout = x86_layout.layout(
            signature, "memory" if "Rm" in roles else "Memory" in roles
        )
        body.append(f"instruction.decoded(code,{layout},0);")
        if "Form::DISTINCT" in flags:
            body.append(
                "if !form.distinct(instruction,d.bitness()){return Err(DecodeError::InvalidInstruction);}"
            )
        decoder = (
            "d"
            if tail
            or roles & {"R", "N", "B", "Rm", "Memory"}
            or "Form::DISTINCT" in flags
            else "_"
        )
        form_arg = (
            "form"
            if roles & {"R", "N", "B", "Rm", "S", "Fixed"} or "Form::DISTINCT" in flags
            else "_"
        )
        readers.append(
            f"impl Decode<Code> for Layout<{s}>{{type Params=Form;#[inline(always)]"
            f"fn read({form_arg}:&Form,{decoder}:&mut Decoder<'_>,code:Code,instruction:&mut Instruction)"
            f"->Result<(),DecodeError>{{{' '.join(body)}Ok(())}}}}"
        )
    text.append(
        f"pub(crate) static FIELDS: [&[(Field,u8,u8)];{len(bindings)}]=[{','.join(bindings)}];"
    )
    text.append(
        f"pub(crate) static READERS:[Read<Code,Form>;{len(shapes)}]=["
        + ",".join(f"Layout::<{s}>::read" for s in shapes.values())
        + "];"
    )
    text.extend(readers)


def emit_dispatch(
    text: list[str], enc: Encodings, pages: dict, targets: dict[str, Target[int, int]]
) -> None:
    nodes: dict[tuple[str, tuple[int, ...]], int] = {}
    decisions = []
    edges = []

    @cache
    def choose(rules: frozenset[tuple[Target[int, int], Tests]]) -> int:
        if not rules:
            return 0
        keys = {k for _, ts in rules for k, _ in ts}
        if not keys:
            (value,) = {v for v, _ in rules}
            return value.params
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
            nodes[name, branches] = len(targets) + 1 + len(decisions)
            decisions.append((name, len(edges)))
            edges.extend(branches)
        return nodes[name, branches]

    maps = {}
    for space, mp in sorted({(s, m) for s, m, _ in pages}):
        group = next(
            p.map_info
            for p in enc.patterns
            if p.vv == space and p.map_info.map_id == mp
        )
        rows: list[list[str]] = [[] for _ in range(16)]
        for op, kind in enumerate(modrm_kinds(enc, group)):
            entries = pages.get((space, mp, op), {})
            for k, row in enumerate(rows):
                target = choose(
                    frozenset((targets[c], t) for c, t in entries.get(k, ()))
                )
                if target >= 0x8000:
                    raise ValueError(f"VEX target overflow: {target}")
                row.append(f"Head({(int(kind == 1) << 15) | target})")
        maps[space, mp] = rows
    opcode_pages(text, "Head", maps)
    text.append(f"pub(crate) static EDGES:[u16;{len(edges)}]={edges};")
    text.append(f"pub(crate) static DECISIONS:[Decision;{len(nodes)}]=[")
    for axis, start in decisions:
        text.append(f"Decision {{axis:Axis::{axis},start:{start}}},")
    text.append("];")
