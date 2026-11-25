from collections import defaultdict
from collections.abc import Callable
from functools import cache
from itertools import product
from math import prod
from pathlib import Path
from typing import Any, NamedTuple

from . import x86_layout
from .x86_emit import Emitter
from .x86_encoding import Encodings, Tests, alternatives, modrm_kinds
from .x86_operands import MANDATORY_REP, flags, pattern_calls

DOMAINS = {
    "Mod": 4,
    "Reg": 8,
    "Rm": 8,
    "Repeat": 4,
    "Lock": 2,
    "AddressOverride": 2,
    "Rex": 3,
    "B": 2,
    "B4": 2,
}


class Slot(NamedTuple):
    field: str
    register: str = "INVALID"
    mask: int = 0
    table: int = 0


class Tail(NamedTuple):
    immediate: int
    second: bool
    displacement: int
    wrap: int


class Prefix(NamedTuple):
    lock: bool
    mandatory_repeat: bool
    no_rip: bool
    hints: tuple[int, ...]


class Form(NamedTuple):
    code: str
    slots: tuple[Slot, ...]
    tail: Tail
    prefix: Prefix
    trailing_opcode: bool


def generate(
    agi: Any,
    enc: Encodings,
    variants: dict,
    specs: dict,
    fields: dict[str, str],
    ids: dict[str, int],
    table: Callable[[str], Any],
    option_names: dict[str, str],
    signatures: dict[str, x86_layout.Shape],
    output: Path,
) -> dict[str, int]:
    def rule(name: str, state: dict):
        t = table(name)
        if not t.cnames:
            return agi.generator_dict[name].parser_output.instructions[0]
        return t.tuple2rule.get(tuple(state[k] for k in t.cnames))

    @cache
    def context(
        chain: tuple[str, ...], mode: int, osz: int, w: int, asz: int, hint: int
    ):
        state = dict(MODE=mode, SMODE=mode, OSZ=osz, REXW=w, ASZ=asz, HINT=hint)
        for name in ("OSZ_NONTERM", "ASZ_NONTERM", *chain):
            r = rule(name, state)
            if r is None:
                if agi.generator_dict[name].parser_output.otherwise_ok:
                    continue
                raise ValueError(f"No context for {name}: {state}")
            if pattern_calls(r):
                raise ValueError(f"Unexpected nested size rule: {name}")
            for o in r.operands:
                if o.type == "imm_const":
                    state[o.name] = int(o.bits, 0)
                elif o.type != "imm" and not (o.name == "SEG0" and o.type == "reg"):
                    raise ValueError(f"Unexpected field in {name}: {o}")
        return state

    def register(name: str, state: dict) -> str | None:
        while (r := rule(name, state)) is not None:
            if pattern_calls(r):
                raise ValueError(f"Unexpected register rule: {name}")
            (out,) = [o for o in r.operands if o.name == "OUTREG"]
            if out.is_ntluf():
                name = out.lookupfn_name
            else:
                return (
                    out.bits.removeprefix("XED_REG_")
                    if out.bits != "XED_REG_ERROR"
                    else None
                )
        return None

    banks: dict[tuple[str, ...], int] = {}
    emitter = Emitter(banks)

    @cache
    def binding(name: str, mode: int, eosz: int, easz: int, rex: int) -> Slot:
        source = fields.get(name)
        state = dict(
            MODE=mode,
            SMODE=mode,
            EOSZ=eosz,
            EASZ=easz,
            REX=int(rex == 1),
            REX2=int(rex == 2),
            VEXVALID=0,
            SEG_OVD=0,
        )
        if source not in ("REG", "RM", "SRM"):
            value = register(name, state)
            if value is None:
                raise ValueError(f"Invalid implicit register: {name}")
            return Slot("Fixed", value)
        field = {"REG": "R", "RM": "B", "SRM": "Op"}[source]
        ext = "REXR" if source == "REG" else "REXB"
        values = []
        for n in range(32):
            state.update({source: n & 7, ext: n >> 3 & 1, ext + "4": n >> 4})
            values.append(register(name, state) or "INVALID")
        while (
            len(values) > 1 and values[: len(values) // 2] == values[len(values) // 2 :]
        ):
            values = values[: len(values) // 2]
        bank = values[0]
        mask = len(values) - 1
        if all(
            v != "INVALID" and ids[v] == ids[bank] + n for n, v in enumerate(values)
        ):
            return Slot(field, bank, mask)
        key = tuple(values)
        return Slot(field, "INVALID", mask, banks.setdefault(key, len(banks) + 1))

    patterns = [p for p in enc.patterns if p.vv == 0]
    lockable = {
        code
        for p in patterns
        if "LOCKED" in (p.ii.attributes or ())
        for code in variants[p.ii.inum].values()
    }
    rm = {}
    for i in {p.ii.inum for p in patterns}:
        for j, o in enumerate(specs[i]):
            if o.is_ntluf() and fields[o.lookupfn_name] == "RM":
                for code in set(variants[i].values()):
                    if rm.setdefault((code, j), o.lookupfn_name) != o.lookupfn_name:
                        raise ValueError(f"Ambiguous r/m register in {code}")
    paired = {
        (code, j)
        for p in patterns
        for j, o in enumerate(specs[p.ii.inum])
        if o.name in ("MEM0", "AGEN")
        for code in variants[p.ii.inum].values()
        if (code, j) in rm
    }
    refs = {}
    pages = defaultdict(lambda: defaultdict(set))
    options = {
        k: v
        for k, v in option_names.items()
        if any(k in p.constraints for p in patterns)
    }
    names = {
        "MOD": "Mod",
        "REG": "Reg",
        "RM": "Rm",
        "LOCK": "Lock",
        "REP": "Repeat",
        "REXB": "B",
        "REXB4": "B4",
        **{k: v.title().replace("_", "") for k, v in options.items()},
    }
    axes = {**DOMAINS, **{names[k]: 2 for k in options}}

    @cache
    def project(
        r: Any, mode: int, osz: int, w: int, asz: int, rex: int, trailing_opcode: bool
    ) -> Form:
        i = r.inum
        source = pattern_calls(r)
        chain = tuple(n for n in source if n != "MODRM")
        state = context(chain, mode, osz, w, asz, 0)
        size, address = state["EOSZ"], state["EASZ"]
        code = variants[i][mode, size]
        args = specs[i]
        slots = []
        for j, o in enumerate(args):
            if o.name.startswith("REG"):
                s = (
                    binding(o.lookupfn_name, mode, size, address, rex)
                    if o.is_ntluf()
                    else Slot("Fixed", o.bits.removeprefix("XED_REG_"))
                )
                if s.field == "B" and (code, j) in paired:
                    s = s._replace(field="Rm")
            elif o.name in ("MEM0", "AGEN"):
                if (code, j) in paired:
                    s = binding(rm[code, j], mode, size, address, rex)._replace(
                        field="Rm"
                    )
                else:
                    s = Slot("Moffs" if "MEMDISPv" in source else "Memory")
            else:
                s = Slot(
                    {
                        "IMM0": "One"
                        if "IMPLICIT_ONE" in (r.attributes or ())
                        else "Imm",
                        "IMM1": "Imm2",
                        "RELBR": "Branch",
                        "ABSBR": "Absolute",
                        "PTR": "Far",
                    }[o.name]
                )
            slots.append(s)
        # An implicit access can constrain a register number even when the value isn't returned.
        for o in r.operands:
            if o in args or not o.is_ntluf():
                continue
            if o.lookupfn_name in {a.lookupfn_name for a in args}:
                continue
            if fields.get(o.lookupfn_name) in ("REG", "RM", "SRM"):
                raise ValueError(
                    f"Unmodelled implicit register field: {r.iform_enum} {o}"
                )
            if not implicit(o.lookupfn_name, mode, size, address):
                raise ValueError(f"Partial implicit register: {r.iform_enum} {o}")
        imm = (
            state.get("IMM_WIDTH", 0) // 8
            if "IMPLICIT_ONE" not in (r.attributes or ())
            else 0
        )
        if state.get("IMM0SIGNED"):
            imm = -imm
        rel = state.get("BRDISP_WIDTH", 0) // 8
        wrap = (3 if mode == 2 else 2) if r.iclass == "XBEGIN" else size
        tail = Tail(
            imm,
            any(o.name == "IMM1" for o in args),
            rel,
            wrap if any(o.name == "RELBR" for o in args) else 0,
        )
        hints = []
        for hint in (1, 2):
            final = context(chain, mode, osz, w, asz, hint)["HINT"]
            if final != hint:
                if final not in ({3} if hint == 1 else {4, 5}):
                    raise ValueError(f"Unexpected hint {final}")
                hints.append(hint)
        prefix = Prefix(
            code in lockable,
            bool(flags(r) & MANDATORY_REP) and i not in enc.repeated,
            "NO_RIP_REL" in (r.attributes or ()),
            tuple(hints),
        )
        return Form(code, tuple(slots), tail, prefix, trailing_opcode)

    @cache
    def implicit(name, mode, size, address) -> bool:
        return all(
            register(
                name, dict(MODE=mode, SMODE=mode, EOSZ=size, EASZ=address, SEG_OVD=seg)
            )
            is not None
            for seg in range(7)
        )

    for p in patterns:
        pred = p.constraints
        op = int(p.opcode, 0)
        if op & 7 not in pred.get("SRM", range(8)):
            continue
        rest = {}
        for key, values in pred.items():
            vals = tuple(sorted(values))
            if key in {"MODE", "OSZ", "ASZ", "EASZ", "REXW", "REX2", "SRM"}:
                continue
            rest[names[key]] = vals
        for mode, osz, w in product(
            pred.get("MODE", range(3)),
            pred.get("OSZ", range(2)),
            pred.get("REXW", range(2)),
        ):
            if mode != 2 and w:
                continue
            lane = mode * 2 + osz + w * 2
            # Only 64-bit mode can have REX/REX2. W=1 already implies one of them.
            rexes = tuple(
                n
                for n in (range(int(w != 0), 3) if mode == 2 else (0,))
                if int(n == 2) in pred.get("REX2", (0, 1))
            )
            if not rexes:
                continue
            for asz in pred.get("ASZ", range(2)):
                if context((), mode, osz, w, asz, 0)["EASZ"] not in pred.get(
                    "EASZ", (1, 2, 3)
                ):
                    continue
                by_form = defaultdict(list)
                for rex in rexes:
                    form = project(p.ii, mode, osz, w, asz, rex, p.map_info.opcpos < 0)
                    emitter.add(p, form, mode, osz, w, rex)
                    by_form[refs.setdefault(form, len(refs) + 1)].append(rex)
                for idx, available in by_form.items():
                    tests = dict(rest, AddressOverride=(asz,))
                    if len(available) != (3 - int(w != 0) if mode == 2 else 1):
                        tests["Rex"] = tuple(available)
                    pages[p.map_info.map_id, op][lane].add(
                        (idx, tuple(sorted(tests.items())))
                    )

    text = [
        "use crate::x86::{Code,Register,Instruction,DecodeError};",
        "use crate::x86::instruction::Header;",
        "use crate::x86::metadata::OperandLayout;",
        "use crate::x86::decoder::{Decoder,legacy::{self, Form, Head}};",
    ]
    for row, b in banks.items():
        text.append(
            f"static REGISTERS_{b}:[Register;{len(row)}]=[{','.join('Register::' + r for r in row)}];"
        )
    expr = {
        "Lane": "d.state.mode*2 + d.state.osz + d.state.rexw*2",
        "Mod": "d.state.r#mod",
        "Reg": "d.state.reg",
        "Rm": "d.state.rm",
        "Repeat": "inst.repeat_prefix()",
        "Lock": "u8::from(inst.has_lock())",
        "AddressOverride": "d.state.asz",
        "Rex": "d.state.rex + 2*d.state.rex2",
        "B": "(d.state.base_ext >> 3) & 1",
        "B4": "d.state.base_ext >> 4",
        **{names[k]: f"u8::from(d.options.{v})" for k, v in options.items()},
    }
    domains = {k: tuple(range(n)) for k, n in dict(Lane=8, **axes).items()}
    domains["Repeat"] = (0, 2, 3)
    dispatch(text, pages, list(refs), enc, patterns, domains, expr, signatures)
    numbers = emitter.emit(text)
    output.write_text("\n".join(text))
    return numbers


def indices(
    rules: list[tuple[int, Tests]], domains: dict[str, tuple[int, ...]]
) -> tuple[list[tuple[str, list[int]]], list[int]]:
    keys = {k for _, ts in rules for k, _ in ts}
    axes = [(k, vs) for k, vs in domains.items() if k in keys]
    sizes = [len(vs) for _, vs in axes]
    rows = [0] * prod(sizes)
    strides = [prod(sizes[i + 1 :]) for i in range(len(sizes))]
    for form, ts in rules:
        conditions = dict(ts)
        positions = [
            (
                tuple(vs.index(v) for v in conditions[k])
                if k in conditions
                else range(len(vs))
            )
            for k, vs in axes
        ]
        for pos in product(*positions):
            index = sum(p * s for p, s in zip(pos, strides, strict=True))
            if rows[index] not in (0, form):
                raise ValueError(f"Overlapping forms: {rows[index]}, {form}")
            rows[index] = form
    terms = []
    # An axis can distinguish two values only if some combination of the other fields distinguishes them.
    for i, (k, vs) in enumerate(axes):
        step = prod(sizes[i + 1 :])
        width = sizes[i] * step
        groups = {}
        mapping = [0] * (max(vs) + 1)
        for n, v in enumerate(vs):
            column = tuple(
                value
                for start in range(n * step, len(rows), width)
                for value in rows[start : start + step]
            )
            mapping[v] = groups.setdefault(column, len(groups))
        rows = [
            n
            for start in range(0, len(rows) // sizes[i], step)
            for column in groups
            for n in column[start : start + step]
        ]
        sizes[i] = len(groups)
        if len(groups) > 1:
            terms.append((k, mapping))
    return terms, rows


def column(source: str, mapping: list[int], columns: dict[bytes, int]) -> str:
    if mapping == list(range(len(mapping))):
        return f"usize::from({source})"
    if max(mapping) == 1:
        ones = [i for i, v in enumerate(mapping) if v]
        return f"usize::from(matches!({source},{alternatives(ones)}))"
    index = columns.setdefault(bytes(mapping), len(columns))
    return f"usize::from(COLUMN_{index}[usize::from({source})])"


def dispatch(
    text: list[str],
    pages: dict,
    forms: list[Form],
    enc: Encodings,
    patterns: list[Any],
    domains: dict,
    expr: dict,
    signatures: dict[str, x86_layout.Shape],
) -> None:
    shapes = {}
    lockable = sorted({form.code for form in forms if form.prefix.lock})
    text.append(
        f"#[cold] fn lockable(code:Code)->bool {{matches!(code,{'|'.join('Code::' + code for code in lockable)})}}"
    )

    def operand_shape(form: Form) -> tuple:
        return (
            tuple((s.field, s.mask, s.table) for s in form.slots),
            form.tail,
            form.prefix._replace(lock=False),
            form.trailing_opcode,
        )

    locks = defaultdict(set)
    for form in forms:
        locks[operand_shape(form)].add(form.prefix.lock)

    def reader(form: Form) -> int:
        shape = operand_shape(form)
        return shapes.setdefault((*shape, tuple(sorted(locks[shape]))), len(shapes))

    selectors = {}
    columns: dict[bytes, int] = {}
    blocks = {}
    pool = []
    prefixes = {
        0x0F: ("escape", 0),
        0x26: ("prefix", 3),
        0x2E: ("prefix", 1),
        0x36: ("prefix", 6),
        0x3E: ("prefix", 2),
        0x64: ("prefix", 4),
        0x65: ("prefix", 5),
        **dict.fromkeys((0x66, 0x67, 0xF0, 0xF2, 0xF3), ("prefix", 0)),
        **dict.fromkeys((0x62, 0x8F, 0xC4, 0xC5), ("vector_prefix", 0)),
        0xD5: ("rex2", 0),
    }
    opcodes = defaultdict(list)
    for mp in sorted({m for m, o in pages}):
        mapping = next(p.map_info for p in patterns if p.map_info.map_id == mp)
        heads = []
        for op, kind in enumerate(modrm_kinds(enc, mapping)):
            rules = [
                (idx, (*tests, ("Lane", (lane,))))
                for lane, branches in pages.get((mp, op), {}).items()
                for idx, tests in branches
            ]
            terms, rows = indices(rules, domains)
            block = tuple(dict.fromkeys(n for n in rows if n))
            if block not in blocks:
                blocks[block] = len(pool)
                pool.extend(forms[n - 1] for n in block)
            if not block:
                fn = "invalid"
            else:
                offsets = {n: i for i, n in enumerate(block)}
                ids = tuple(offsets.get(n) for n in rows)
                key = ""
                for k, m in terms:
                    term = column(expr[k], m, columns)
                    key = f"({key})*{max(m) + 1}+{term}" if key else term
                readers_used = {reader(forms[n - 1]) for n in block}
                read = (
                    f"read_{next(iter(readers_used))}"
                    if len(readers_used) == 1
                    else "READERS[usize::from(f.reader)]"
                )
                direct = ""
                if len(readers_used) > 1 and all(
                    k in ("Lane", "Rex") for k, _ in terms
                ):
                    reachable = set()
                    for lane, rex in product(range(4, 8), range(2)):
                        if lane >= 6 and not rex:
                            continue
                        ix = 0
                        for k, m in terms:
                            ix = ix * (max(m) + 1) + m[lane if k == "Lane" else rex]
                        reachable.add(rows[ix])
                    if len(reachable) == 1 and 0 not in reachable:
                        (target,) = reachable
                        direct = f"if d.state.mode==2 && d.state.rex2==0 {{return read_{reader(forms[target - 1])}(d,&FORMS[usize::from(base)+{offsets[target]}],op,inst);}}"
                sig = key, ids, read, direct
                if sig not in selectors:
                    name = f"select_{len(selectors)}"
                    selectors[sig] = name
                    args = "d:&mut Decoder<'_>,base:u16,op:u8,inst:&mut Instruction"
                    text.append(f"fn {name}({args})->Result<(),DecodeError>{{")
                    if direct:
                        text.append(direct)
                    if key:
                        if ids == tuple(range(len(block))):
                            text.append(f"let i={key};")
                        else:
                            values = [len(block) if i is None else i for i in ids]
                            width = "u8" if max(values) <= 255 else "u16"
                            text.append(f"const IDS:[{width};{len(ids)}]={values};")
                            text.append(f"let i=usize::from(IDS[{key}]);")
                            if None in ids:
                                text.append(
                                    f"if i=={len(block)} {{return Err(DecodeError::InvalidInstruction);}}"
                                )
                        text.append("let f=&FORMS[usize::from(base)+i];")
                    else:
                        text.append("let f=&FORMS[usize::from(base)];")
                    text.append(f"{read}(d,f,op,inst)")
                    text.append("}")
                fn = selectors[sig]
            head = f"Head {{base:{blocks[block]},read:{fn},modrm:{kind}}}"
            if mp == 0 and op in prefixes:
                opcodes[head].append(op)
                handler, parameter = prefixes[op]
                head = f"Head {{base:{parameter},read:legacy::{handler},modrm:0}}"
            heads.append(head + ",")
        text.extend([f"static MAP_{mp}:[Head;256]=[", *heads, "];"])
    text.extend(
        f"static COLUMN_{index}:[u8;{len(values)}]={list(values)};"
        for values, index in columns.items()
    )
    maps = sorted({m for m, _ in pages})
    assert maps == list(range(len(maps)))
    text.append(
        f"pub(crate) static MAPS:[&[Head;256];{len(maps)}]=[{','.join(f'&MAP_{m}' for m in maps)}];"
    )
    text.append("pub(crate) fn opcode(op:u8)->&'static Head {match op {")
    text.extend(f"{alternatives(values)}=>&{head}," for head, values in opcodes.items())
    text.append("_=>&MAP_0[usize::from(op)],}}")
    text.append(
        "fn invalid(_: &mut Decoder<'_>,_:u16,_:u8,_:&mut Instruction)->Result<(),DecodeError>{Err(DecodeError::InvalidInstruction)}"
    )
    text.append(f"static FORMS:[Form;{len(pool)}]=[")
    for form in pool:
        registers = [
            s.register for s in form.slots if s.field in ("R", "B", "Rm", "Op", "Fixed")
        ]
        registers += ["INVALID"] * (3 - len(registers))
        layout = x86_layout.layout(
            signatures[form.code],
            any(s.field in ("Memory", "Moffs") for s in form.slots),
        )
        text.append(
            f"Form {{header:Header {{code:Code::{form.code},layout:{layout}}},reader:{reader(form)},regs:[{','.join('Register::' + r for r in registers)}]}},"
        )
    text.append("];")
    text.append(
        f"static READERS:[legacy::Reader;{len(shapes)}]=[{','.join(f'read_{i}' for i in range(len(shapes)))}];"
    )
    readers(text, shapes)


def readers(text: list[str], shapes: dict) -> None:
    for (slots, tail, prefix, trailing_opcode, locks), idx in shapes.items():
        body = []
        values = []
        checks = []
        value_slot = 0
        reg_slot = 0
        roles = [f for f, _, _ in slots]
        size = abs(tail.immediate) + int(tail.second)
        address = (
            ""
            if trailing_opcode
            else f"decoder.read_address(instruction,1,Register::INVALID,{size})?;"
        )
        for i, (role, mask, tab) in enumerate(slots):
            if role in ("R", "B", "Rm", "Op", "Fixed"):
                reg = f"form.regs[{reg_slot}]"
                if role != "Fixed":
                    low, ext = {
                        "R": ("decoder.state.reg", "reg_ext"),
                        "B": ("decoder.state.rm", "base_ext"),
                        "Rm": ("decoder.state.rm", "base_ext"),
                        "Op": ("(op & 7)", "base_ext"),
                    }[role]
                    n = f"{low} | decoder.state.{ext}" if mask > 7 else low
                    if mask not in (7, 31):
                        n = f"({n}) & {mask}"
                    if tab:
                        reg = f"REGISTERS_{tab}[usize::from({n})]"
                    else:
                        reg = f"Register({reg}.0+u16::from({n}))"
                stmt = f"instruction.registers[{i}]={reg};"
                if tab:
                    test = "decoder.state.r#mod==3 && " if role == "Rm" else ""
                    checks.append(
                        f"if {test}instruction.registers[{i}]==Register::INVALID {{return Err(DecodeError::InvalidInstruction);}}"
                    )
                reg_slot += 1
                if role == "Rm":
                    body.append(
                        f"let memory=decoder.state.r#mod!=3;if memory {{{address}}} else {{{stmt}}}"
                    )
                else:
                    body.append(stmt)
            elif role == "Memory":
                body.append(address)
            elif role == "Moffs":
                body.append("decoder.read_moffs(instruction)?;")
            else:
                expr = {
                    "Imm": "imm",
                    "Imm2": "u64::from(imm2)",
                    "One": "1",
                    "Absolute": "disp as u64",
                    "Far": "(imm<<32) | u64::from(disp as u32)",
                    "Branch": {
                        0: "",
                        1: "u64::from(decoder.next_ip().wrapping_add_signed(disp) as u16)",
                        2: "u64::from(decoder.next_ip().wrapping_add_signed(disp) as u32)",
                        3: "decoder.next_ip().wrapping_add_signed(disp)",
                    }[tail.wrap],
                }[role]
                values.append(f"instruction.values[{value_slot}]={expr};")
                value_slot += 1
        if tail.displacement:
            body.append(f"let disp=decoder.read_displacement({tail.displacement})?;")
        if tail.immediate:
            ty = ("i" if tail.immediate < 0 else "u") + str(abs(tail.immediate) * 8)
            raw = f"{ty}::from_le_bytes(decoder.legacy_immediate()?)"
            body.append(f"let imm={raw}{' as u64' if ty != 'u64' else ''};")
        if tail.second:
            body.append("let imm2=decoder.legacy_second()?;")
        opcode = "op" if "Op" in roles else "_"
        uses_decoder = (
            size
            or tail.displacement
            or prefix.lock
            or prefix.no_rip
            or prefix.hints
            or any(
                role not in ("Fixed", "One", "Op") or (role == "Op" and mask > 7)
                for role, mask, _ in slots
            )
        )
        decoder = "decoder" if uses_decoder else "_"
        text.append(
            f"fn read_{idx}({decoder}:&mut Decoder<'_>,form:&Form,{opcode}:u8,instruction:&mut Instruction)->Result<(),DecodeError>{{"
        )
        text.extend(body)
        text.extend(values)
        text.extend(checks)
        invalid_lock = {
            (False,): "",
            (True,): " && decoder.state.r#mod==3",
            (
                False,
                True,
            ): " && (decoder.state.r#mod==3 || !lockable(form.header.code))",
        }[locks]
        text.append(
            f"if instruction.has_lock(){invalid_lock} {{return Err(DecodeError::InvalidInstruction);}}"
        )
        if prefix.no_rip:
            text.append(
                "if decoder.state.mode==2 && decoder.state.r#mod==0 && decoder.state.rm==5 {return Err(DecodeError::InvalidInstruction);}"
            )
        if prefix.hints:
            text.append(
                f"if matches!(decoder.state.hint,{alternatives(prefix.hints)}) {{instruction.set_segment_index(decoder.state.hint);}}"
            )
        if prefix.mandatory_repeat:
            text.append("instruction.set_repeat_prefix(0);")
        text.append("instruction.header=form.header;")
        if "Rm" in roles:
            text.append(f"instruction.set_memory_operand({roles.index('Rm')},memory);")
        text.append("Ok(()) }")
