from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any

from . import layout
from .encoding import (
    ADDRESS_INDEX,
    PREFIX,
    Encodings,
    VectorPages,
    free_bits,
    ignored_bits,
    pattern_calls,
    vector_pages,
)

type Policy = tuple[str, str]
type Slot = tuple[str, Policy]
type Reader = tuple[tuple[Slot, ...], layout.Shape, int, str, str]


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
    signatures: dict[str, layout.Shape],
    code_ids: dict[str, int],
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
    pages: VectorPages = defaultdict(lambda: defaultdict(set))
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
                    tests["Bitness"] = tuple(sorted(modes))
                pages[key][(PREFIX[pp] << 2) | (vl << 1) | w].add(
                    (code, tuple(sorted(tests.items())))
                )

    text = [
        "use crate::x86::{Code, Register, DecodeError, Instruction};",
        "use crate::x86::metadata::OperandLayout;",
        "use crate::x86::vex::{Form, Fields, low, Head};",
        "use crate::x86::decoder::{Decoder,handler::{Decode,Read}};",
        "struct Layout<const N:usize>;",
    ]
    shapes: dict[Reader, int] = {}
    bank_pool: dict[str, int] = {"INVALID": 0}
    form_pool: dict[str, int] = {}
    encoder_forms: dict[str, int] = {}
    for code in sorted(views):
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
            # Outside 64-bit mode the prefix decoder already limits ModRM registers to 0..7.
            p32 = p64 if role in ("R", "B") else next(iter(low), p64)
            if slot in v.memory:
                assert role == "B"
                role = "Rm"
            props.append((role, (p32, p64)))
        shape_id = shapes.setdefault(
            (tuple(props), signatures[code], v.tail, v.index, v.flags), len(shapes)
        )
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
        encoder_forms[code] = form_id + 1
    if len(bank_pool) > 8 or len(shapes) > 256:
        raise ValueError(
            f"VEX pool overflow: banks={len(bank_pool)} shapes={len(shapes)}"
        )
    padded_banks = list(bank_pool) + ["INVALID"] * (8 - len(bank_pool))
    banks_rs = ",".join(f"Register::{b}" for b in padded_banks)
    text.extend(
        [
            f"pub(crate) static BANKS: [Register; 8]=[{banks_rs}];",
            f"pub(crate) static FORMS: [Form;{len(form_pool)}]=[{','.join(form_pool)}];",
        ]
    )
    emit_shapes(text, shapes)
    vector_pages(text, enc, pages, code_ids, evex=False)
    spellings = ignored_bits(
        text,
        {
            c: {(m, int(mem)): (free_bits(p), 0) for (m, mem), p in v.prefix.items()}
            for c, v in views.items()
        },
    )
    output.write_text("\n".join(text))
    return encoder_forms, spellings


def encode_fields(slots: tuple[Slot, ...]) -> str:
    fields = {"R": "form.group >> 3 & 7", "N": "0", "B": "form.group & 7"}
    setup = []
    suffix = []
    memory = "memory:false"
    for i, (role, (_, high)) in enumerate(slots):
        if role == "Memory":
            memory = "memory:true"
        elif role.startswith("Imm"):
            suffix.append("pass!(inst.encoded_literal(bits,0)) as u32")
        elif role == "Fixed":
            setup.append(
                f"if inst.registers[{i}].0!=form.bank({i}).0{{return Err(EncodeError::Operands)}}"
            )
        else:
            count = "count" if high == "All" else 8
            value = (
                f"need!(number(inst.registers[{i}],form.bank({i}),{count}),Operands)"
            )
            if role == "S":
                suffix.append(f"({value} as u32)<<4")
            elif role == "Rm":
                setup.append(f"let memory=inst.memory_operand({i});")
                memory = "memory"
                fields["B"] = f"if memory {{0}} else {{{value}}}"
            else:
                fields[role] = value
    r, n, b = fields["R"], fields["N"], fields["B"]
    tail = " | ".join(suffix) or "0"
    return f"{''.join(setup)}Fields{{r:{r},n:{n},b:{b},suffix:{tail},{memory}}}"


def emit_shapes(text: list[str], shapes: dict[Reader, int]) -> None:
    writers = defaultdict(list)
    readers = []
    for (slots, signature, tail, index, flags), s in shapes.items():
        writers[encode_fields(slots)].append(str(s))
        body = []
        roles = {r for r, _ in slots}
        distinct = "Form::DISTINCT" in flags
        last = []
        if roles & {"Memory", "Rm"}:
            address = f"d.read_address(instruction,1,Register::{index},{tail})?;"
            if "Rm" in roles:
                body.append("let memory=d.state.mod_bits()!=3;")
                address = f"if memory {{{address}}}"
            # A truncated displacement takes precedence over register errors.
            if tail or distinct or any("Check" in policy for _, policy in slots):
                body.append(address)
            else:
                last.append(address)
        if tail:
            body.append(
                f"let tail=d.vex_tail::<{tail},{str('Form::IMMEDIATE' in flags).lower()}>()?;"
            )
        for i, (role, (low, high)) in enumerate(slots):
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
                "reg": "d.state.reg() | d.state.reg_ext",
                "vvvv": "d.state.vvvv",
                "rm": "d.state.rm() | d.state.base_ext",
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
                else f"if d.state.bitness==2 {{ {policies[high]} }} else {{ {policies[low]} }}"
            )
            line = f"instruction.registers[{i}] = Register(form.bank({i}).0 + u16::from({val}));"
            body.append(f"if !memory {{ {line} }}" if role == "Rm" else line)
        operand_layout = layout.layout(
            signature, "memory" if "Rm" in roles else "Memory" in roles
        )
        body.append(f"instruction.decoded(code,{operand_layout},0);")
        if distinct:
            assert signature in {
                ("Register", "Memory", "Register"),
                ("Register", "Register", "Register"),
            }
            body.append(
                "if !form.distinct(instruction){return Err(DecodeError::InvalidInstruction);}"
            )
        body.extend(last)
        decoder = (
            "d" if tail or roles & {"R", "N", "B", "Rm", "Memory"} or distinct else "_"
        )
        form_arg = (
            "form" if roles & {"R", "N", "B", "Rm", "S", "Fixed"} or distinct else "_"
        )
        readers.append(
            f"impl Decode<Code> for Layout<{s}>{{type Params=Form;#[inline(always)]"
            f"fn read({form_arg}:&Form,{decoder}:&mut Decoder<'_>,code:Code,instruction:&mut Instruction)"
            f"->Result<(),DecodeError>{{{' '.join(body)}Ok(())}}}}"
        )
    text.append("""
        use crate::x86::{Bitness, EncodeError, encoder::number};
        pub(crate) const fn fields(form:&Form,bits:Bitness,inst:&Instruction)->Result<Fields,EncodeError>{
            let count=if matches!(bits,Bitness::Bits64) {16} else {8};
            Ok(match form.shape {
    """)
    text.extend(f"{'|'.join(ids)}=>{{{body}}}," for body, ids in writers.items())
    text.append("_=>unreachable!(),})}")
    text.append(
        f"pub(crate) static READERS:[Read<Code,Form>;{len(shapes)}]=["
        + ",".join(f"Layout::<{s}>::read" for s in shapes.values())
        + "];"
    )
    text.extend(readers)
