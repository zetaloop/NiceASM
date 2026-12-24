from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple

from . import dispatch, layout
from .cpu import OPTIONS, PREFETCH_MODES, controls, option, recognition
from .emit import Emitter
from .encoding import Encodings, Target, alternatives, modrm_kinds, pattern_calls

DOMAINS = {
    "Mod": 4,
    "Reg": 8,
    "Rm": 8,
    "Repeat": 4,
    "Lock": 2,
    "Address32": 2,
    "B": 2,
    "B4": 2,
}


class Slot(NamedTuple):
    field: str
    register: str = "INVALID"
    mask: int = 0
    table: int = 0
    addr_size: bool = False


class Tail(NamedTuple):
    immediate: int
    second: bool
    displacement: int
    wrap: int


class Prefix(NamedTuple):
    lock: bool
    no_rip: bool
    hints: tuple[int, ...]
    notrack: bool


class Form(NamedTuple):
    code: str
    slots: tuple[Slot, ...]
    tail: Tail
    prefix: Prefix
    trailing_opcode: bool


class Reader(NamedTuple):
    slots: tuple[tuple[str, int, int], ...]
    tail: Tail
    prefix: Prefix
    trailing_opcode: bool

    @property
    def opcode(self) -> bool:
        return any(field == "Op" for field, _, _ in self.slots)

    @property
    def decoder(self) -> bool:
        return bool(
            self.tail.immediate
            or self.tail.second
            or self.tail.displacement
            or self.prefix.no_rip
            or self.prefix.hints
            or self.prefix.notrack
            or any(
                field not in ("Fixed", "One", "Op") or (field == "Op" and mask > 7)
                for field, mask, _ in self.slots
            )
        )


REGISTER_FIELDS = {"R", "B", "Rm", "Op", "Fixed"}


def generate(
    agi: Any,
    enc: Encodings,
    variants: dict,
    specs: dict,
    fields: dict[str, str],
    ids: dict[str, int],
    table: Callable[[str], Any],
    signatures: dict[str, layout.Shape],
    all_codes: list[str],
    output: Path,
) -> tuple[dict[str, int], dict[str, int]]:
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
    repeated_reps: dict[str, set[int]] = defaultdict(set)
    for p in patterns:
        if p.ii.inum in enc.repeated:
            for code in set(variants[p.ii.inum].values()):
                repeated_reps[code].update(p.constraints.get("REP", ()))
    repeat_kinds: dict[str, int] = {
        code: 1 if 2 in reps else 2 for code, reps in repeated_reps.items()
    }
    for p in patterns:
        attrs = set(p.ii.attributes or ())
        kind = (
            3
            if "MPX_PREFIX_ABLE" in attrs
            else (4 if p.ii.iclass != "XCHG" else 5)
            if "HLE_ACQ_ABLE" in attrs
            else 6
            if "HLE_REL_ABLE" in attrs
            else 0
        )
        if kind:
            for code in set(variants[p.ii.inum].values()):
                if repeat_kinds.setdefault(code, kind) != kind:
                    raise ValueError(f"Conflicting repeat kind on {code}")
    emitter = Emitter(
        banks,
        repeat_kinds,
        enc.repeated,
        {k: option(v, "options") for k, v in OPTIONS.items()},
    )
    lockable = {
        code
        for p in enc.patterns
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
    controlled = list(controls(patterns))
    options = {
        k: v for k, v in OPTIONS.items() if any(k in pred for _, pred in controlled)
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
                if o.is_ntluf():
                    s = binding(o.lookupfn_name, mode, size, address, rex)
                    alt = 5 - address if mode == 2 else 3 - address
                    if (
                        binding(o.lookupfn_name, mode, size, alt, rex).register
                        != s.register
                    ):
                        s = s._replace(addr_size=True)
                else:
                    s = Slot("Fixed", o.bits.removeprefix("XED_REG_"))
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
        notrack = False
        for hint in (1, 2):
            final = context(chain, mode, osz, w, asz, hint)["HINT"]
            if hint == 2 and final == 5:
                notrack = True
            elif final == hint + 2:
                hints.append(hint)
            elif final != hint:
                raise ValueError(f"Unexpected hint {final}")
        prefix = Prefix(
            code in lockable,
            "NO_RIP_REL" in (r.attributes or ()),
            tuple(hints),
            notrack,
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

    for p, pred in controlled:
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
            if mode != 2 and (
                w or any(0 not in pred.get(k, (0,)) for k in ("REX2", "REXB", "REXB4"))
            ):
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
                easz = context((), mode, osz, w, asz, 0)["EASZ"]
                if easz not in pred.get("EASZ", (1, 2, 3)):
                    continue
                by_form = defaultdict(list)
                for rex in rexes:
                    form = project(p.ii, mode, osz, w, asz, rex, p.map_info.opcpos < 0)
                    emitter.add(p, pred, form, mode, osz, w, easz, asz, rex)
                    by_form[refs.setdefault(form, len(refs) + 1)].append(rex)
                for idx, available in by_form.items():
                    tests = dict(rest, Address32=(int(easz == 2),))
                    if len(available) != (3 - int(w != 0) if mode == 2 else 1):
                        tests["Rex"] = tuple(available)
                    pages[p.map_info.map_id, op][lane].add(
                        (idx, tuple(sorted(tests.items())))
                    )

    nibbles = [(int(c in lockable) << 3) | repeat_kinds.get(c, 0) for c in all_codes]
    if len(nibbles) & 1:
        nibbles.append(0)
    packed_flags = [
        nibbles[i] | (nibbles[i + 1] << 4) for i in range(0, len(nibbles), 2)
    ]
    text = [
        "use crate::x86::{Code,Register,Instruction,DecodeError};",
        "use crate::x86::instruction::Header;",
        "use crate::x86::metadata::OperandLayout;",
        "use crate::x86::decoder::{Decoder,legacy::{self,Entry,Handler}};",
        f"pub(crate) static PREFIX_FLAGS:[u8;{len(packed_flags)}]={packed_flags};",
    ]
    for row, b in banks.items():
        text.append(
            f"static REGISTERS_{b}:[Register;{len(row)}]=[{','.join('Register::' + r for r in row)}];"
        )
    expr = {
        "Context": "(input>>8)as u8",
        "Mod": "d.state.mod_bits()",
        "Reg": "d.state.reg()",
        "Rm": "d.state.rm()",
        "Repeat": "d.state.rep",
        "Lock": "u8::from(inst.has_lock())",
        "Address32": "u8::from(d.state.easz==2)",
        "B": "(d.state.base_ext >> 3) & 1",
        "B4": "d.state.base_ext >> 4",
        **{names[k]: f"u8::from({option(v, 'd.options')})" for k, v in options.items()},
    }
    domains = {k: tuple(range(n)) for k, n in axes.items()}
    domains["Repeat"] = (0, 2, 3)
    maps = {p.map_info.map_id: p.map_info for p in patterns}
    kinds = [modrm_kinds(enc, maps[i]) for i in range(len(maps))]
    targets, banks_by_reader = operand_targets(refs, signatures)
    # AMD APM Table A-7 aliases reserved memory encodings to /0.
    for rules in pages[1, 0x0D].values():
        rows = [(idx, dict(tests)) for idx, tests in rules]
        reserved = tuple(
            sorted(
                {
                    reg
                    for _, d in rows
                    if "PrefetchAliases" in d
                    for reg in d.get("Reg", ())
                }
            )
        )
        for idx, d in rows:
            if d.get("Reg") == (0,):
                d.update(Reg=reserved, PrefetchAliases=(1,))
                rules.add((idx, tuple(sorted(d.items()))))
    recognition(text, pages, targets, domains)
    # Hardware flags are independent; the decoder selects one interpretation.
    domains["Prefetch"] = tuple(range(len(PREFETCH_MODES)))
    expr["Prefetch"] = (
        "match d.options.prefetch {"
        + "".join(
            f"crate::x86::PrefetchMode::{name}=>{i}u8,"
            for i, name in enumerate(PREFETCH_MODES)
        )
        + "}"
    )
    for rules in pages[1, 0x0D].values():
        for row in tuple(rules):
            idx, tests = row
            d = dict(tests)
            aliases = d.pop("PrefetchAliases", (0, 1))
            wt1 = d.pop("PrefetchWt1", (0, 1))
            d["Prefetch"] = tuple(
                i
                for i, (a, w) in enumerate(PREFETCH_MODES.values())
                if a in aliases and w in wt1
            )
            rules.remove(row)
            rules.add((idx, tuple(sorted(d.items()))))
    shapes = dispatch.emit(text, pages, targets, kinds, domains, expr)
    emit_readers(text, shapes, banks_by_reader)
    numbers = emitter.emit(text)
    output.write_text("\n".join(text))
    return numbers


def operand_targets(forms: Iterable[Form], signatures: dict[str, layout.Shape]):
    specs = []
    banks = defaultdict(set)
    for form in forms:
        reader = Reader(
            tuple((s.field, s.mask, s.table) for s in form.slots),
            form.tail,
            form.prefix._replace(lock=False),
            form.trailing_opcode,
        )
        registers = tuple(s.register for s in form.slots if s.field in REGISTER_FIELDS)
        banks[reader].add(registers)
        operand_layout = layout.resolved(
            signatures[form.code],
            any(s.field in ("Memory", "Moffs") for s in form.slots),
        )
        specs.append(
            Target(reader, (form.code, layout.name(operand_layout), registers))
        )

    # A reader only needs arguments for register groups that vary independently.
    refs, sources = {}, {}
    for reader, groups in banks.items():
        columns = {}
        names = []
        positions = []
        for i, values in enumerate(zip(*sorted(groups), strict=True)):
            if len(set(values)) == 1:
                names.append(values[0])
            else:
                if values not in columns:
                    columns[values] = len(positions)
                    positions.append(i)
                names.append(columns[values])
        refs[reader] = names
        sources[reader] = positions
    return [
        Target(
            reader,
            dispatch.Params(
                code, operand_layout, tuple(regs[i] for i in sources[reader])
            ),
        )
        for reader, (code, operand_layout, regs) in specs
    ], refs


def emit_readers(
    text: list[str], shapes: dict[Reader, int], banks: dict[Reader, list[str | int]]
) -> None:
    for reader, idx in shapes.items():
        slots, tail, prefix, trailing_opcode = reader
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
        last_address = (
            bool(address)
            and ("Rm" in roles or "Memory" in roles)
            and not (size or tail.displacement or prefix.no_rip)
            and not any(table for _, _, table in slots)
        )
        for i, (role, mask, tab) in enumerate(slots):
            if role in REGISTER_FIELDS:
                bank = banks[reader][reg_slot]
                reg = f"bank{bank}" if isinstance(bank, int) else f"Register::{bank}"
                if role != "Fixed":
                    low, ext = {
                        "R": ("decoder.state.reg()", "reg_ext"),
                        "B": ("decoder.state.rm()", "base_ext"),
                        "Rm": ("decoder.state.rm()", "base_ext"),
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
                    test = "decoder.state.mod_bits()==3 && " if role == "Rm" else ""
                    checks.append(
                        f"if {test}instruction.registers[{i}]==Register::INVALID {{return Err(DecodeError::InvalidInstruction);}}"
                    )
                reg_slot += 1
                if role == "Rm":
                    body.append("let memory=decoder.state.mod_bits()!=3;")
                    if last_address:
                        body.append(f"if !memory {{{stmt}}}")
                    else:
                        body.append(f"if memory {{{address}}} else {{{stmt}}}")
                else:
                    body.append(stmt)
            elif role == "Memory":
                if not last_address:
                    body.append(address)
            elif role == "Moffs":
                body.append("decoder.read_moffs(instruction)?;")
            else:
                expr = {
                    "Imm": "imm",
                    "Imm2": "u64::from(imm2)",
                    "One": "1",
                    "Absolute": "disp as u64",
                    "Far": f"(imm<<32) | u64::from(disp as u{tail.displacement * 8})",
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
        args = ["decoder:&mut Decoder<'_>"] if reader.decoder else []
        args.extend(["instruction:&mut Instruction", "header:Header"])
        args.extend(
            f"bank{b}:Register"
            for b in dict.fromkeys(banks[reader])
            if isinstance(b, int)
        )
        if reader.opcode:
            args.append("op:u8")
        text.append(f"fn read_{idx}({','.join(args)})->Result<(),DecodeError>{{")
        text.extend(body)
        text.extend(values)
        text.extend(checks)
        if prefix.no_rip:
            text.append(
                "if decoder.state.bitness==2 && decoder.state.mod_bits()==0 && decoder.state.rm()==5 {return Err(DecodeError::InvalidInstruction);}"
            )
        if prefix.hints:
            text.append(
                f"if matches!(decoder.state.hint,{alternatives(prefix.hints)}) {{instruction.set_segment_index(decoder.state.hint);}}"
            )
        text.append("instruction.header=header;")
        if "Rm" in roles:
            text.append(f"instruction.set_memory_operand({roles.index('Rm')},memory);")
        if last_address:
            text.append("if memory {" + address + "}" if "Rm" in roles else address)
        if prefix.notrack:
            text.append("if decoder.state.hint==2 {instruction.set_notrack();}")
        text.append("Ok(()) }")
