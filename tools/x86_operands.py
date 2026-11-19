import re
from collections import Counter, defaultdict
from collections.abc import Callable
from functools import cache
from itertools import product
from typing import Any

MANDATORY_REP = 1 << 6

type Control = tuple[int, bool, bool, bool]

ADDRESS_INDEX = {
    "MODRM": "INVALID",
    "VMODRM_XMM": "XMM0",
    "VMODRM_YMM": "YMM0",
    "UISA_VMODRM_XMM": "XMM0",
    "UISA_VMODRM_YMM": "YMM0",
    "UISA_VMODRM_ZMM": "ZMM0",
}


def pattern_calls(record: Any) -> tuple[str, ...]:
    return tuple(
        bit.nonterminal_name() for bit in record.ipattern.bits if bit.is_nonterminal()
    )


def layout(kinds: list[str]) -> str:
    return (
        "const { Layout::new(&[" + ",".join("OperandKind::" + k for k in kinds) + "]) }"
    )


def flags(record: Any) -> int:
    attrs = record.attributes or ()
    names = (
        "LOCKED",
        "GATHER",
        "MASKOP_EVEX",
        "NO_REG_MATCH",
        "NO_SRC_DEST_MATCH",
        "NO_RIP_REL",
    )
    mandatory_rep = any(
        bit.is_operand_decider()
        and bit.token == "REP"
        and bit.test == "eq"
        and bit.requirement
        for bit in record.ipattern.bits
    )
    return sum(1 << i for i, name in enumerate(names) if name in attrs) | (
        MANDATORY_REP if mandatory_rep else 0
    )


def families(
    patterns: list[Any],
    specs: dict[int, tuple[Any, ...]],
    variants: dict[int, dict[tuple[int, int], str]],
    nonterminals: dict[str, Any],
    tables: dict[str, Any],
    fields: set[str],
    total_register: Callable[[str], bool],
    register_fields: dict[str, str],
    register_ids: dict[str, int],
) -> tuple[dict[int, tuple[str, str]], dict[int, tuple[str, str]]]:
    constraints: dict[int, list[Any]] = defaultdict(list)
    for p in patterns:
        constraints[p.ii.inum].append(p.constraints)

    def apply(name: str, state: dict[str, int]) -> bool:
        info = nonterminals[name].parser_output
        table = tables[name]
        if table.cnames:
            rule = table.tuple2rule.get(tuple(state[k] for k in table.cnames))
            if rule is None:
                return bool(info.otherwise_ok)
        else:
            rule = info.instructions[0]
        if any(o.type == "error" for o in rule.operands):
            return False
        for child in pattern_calls(rule):
            if not apply(child, state):
                return False
        for op in rule.operands:
            if op.type == "imm_const":
                state[op.name] = int(op.bits, 0)
            elif op.type != "imm":
                raise ValueError(f"Unexpected {name} assignment: {op}")
        return True

    @cache
    def evaluate(chain: tuple[str, ...], mode: int, osz: int, w: int, vl: int, b: int):
        state = {
            "MODE": mode,
            "OSZ": osz,
            "REXW": w,
            "REX": 0,
            "VL": vl,
            "LLRC": vl,
            "BCRC": b,
        }
        if not apply("OSZ_NONTERM", state):
            raise ValueError(f"Invalid operand size: {state}")
        before = state["EOSZ"]
        for name in chain:
            if not apply(name, state):
                return before, None, (0, False, False, False)
        scale = (
            (state["NELEM"] * state["ELEMENT_SIZE"]) // 8 if state.get("NELEM") else 1
        )
        rounding = state.get("ROUNDC", 0)
        if not 0 < scale < 128 or rounding not in (0, vl + 1):
            raise ValueError(f"Unexpected vector tuple: {state}")
        return (
            before,
            state["EOSZ"],
            (
                scale,
                bool(state.get("BCAST") and b),
                bool(state.get("SAE")),
                bool(rounding),
            ),
        )

    @cache
    def vector_bank(name: str, field: str) -> str | None:
        if register_fields.get(name) != field:
            return None
        low, high = ("REXR", "REXR4") if field == "REG" else ("REXB", "REXX")
        base = None
        for mode, n in product(range(3), range(32)):
            env = {"MODE": mode, field: n & 7, low: (n >> 3) & 1, high: n >> 4}
            child = name
            while True:
                t = tables[child]
                if not env.keys() >= set(t.cnames):
                    return None
                r = t.tuple2rule.get(tuple(env[k] for k in t.cnames))
                if r is None or pattern_calls(r):
                    return None
                outputs = [
                    o
                    for o in r.operands
                    if o.type != "imm" and o.name != "ENCODER_PREFERRED"
                ]
                if len(outputs) != 1 or outputs[0].name != "OUTREG":
                    return None
                (op,) = outputs
                if op.is_ntluf():
                    child = op.lookupfn_name
                    continue
                if op.type != "reg" or op.bits == "XED_REG_ERROR":
                    return None
                reg = op.bits.removeprefix("XED_REG_")
                break
            if base is None:
                if reg not in {"XMM0", "YMM0", "ZMM0"}:
                    return None
                base = reg
            if register_ids[reg] - register_ids[base] != (n if mode == 2 else n & 7):
                return None
        return base

    def rust_control(v: Control | None) -> str:
        scale, broadcast, sae, rounding = v or (0, False, False, False)
        return f"VectorControl::new({scale}, {str(broadcast).lower()}, {str(sae).lower()}, {str(rounding).lower()})"

    forms = {}
    records = {p.ii.inum: p for p in patterns}
    code_records = Counter(c for i in records for c in set(variants[i].values()))
    pairs: dict[str, list[tuple[int, str, str | None, list[Control | None]]]] = (
        defaultdict(list)
    )
    for inum, p in records.items():
        record = p.ii
        operands = tuple(
            o.lookupfn_name if o.type == "nt_lookup_fn" else o.name for o in specs[inum]
        )
        dest = src = None
        if len(operands) == 2:
            dest = vector_bank(operands[0], "REG")
            src = vector_bank(operands[1], "RM")
            if dest is None or (operands[1] != "MEM0" and src is None):
                continue
        elif not (
            len(operands) == 3
            and re.fullmatch("[XYZ]MM_R3", operands[0])
            and re.fullmatch("[XYZ]MM_N3", operands[1])
            and (operands[2] == "MEM0" or re.fullmatch("[XYZ]MM_B3", operands[2]))
        ):
            continue
        memory = "MEM0" in operands
        cases = constraints[inum]
        chain = pattern_calls(record)
        attrs = flags(record)
        fixed_broadcast = next(
            (
                int(o.bits, 0)
                for o in record.operands
                if o.name == "BCAST" and o.type == "imm_const"
            ),
            None,
        )
        if (
            any(
                not set(c.get("MOD", range(4))) <= ({0, 1, 2} if memory else {3})
                for c in cases
            )
            or chain.count("MODRM") != int(memory)
            or set(record.attributes or ()) & {"GATHER", "NO_REG_MATCH", "NO_RIP_REL"}
            or (
                dest is not None
                and set(record.attributes or ()) & {"LOCKED", "NO_SRC_DEST_MATCH"}
            )
            or any(
                o.name in fields
                or not (
                    o.type == "reg"
                    or (o.type == "nt_lookup_fn" and total_register(o.lookupfn_name))
                )
                for o in record.operands
                if o not in specs[inum]
                and o.type != "imm"
                and not (
                    dest is not None and o.name == "BCAST" and o.type == "imm_const"
                )
            )
        ):
            continue
        # The shared address reader implements MODRM. Project the remaining rules at generation time.
        chain = tuple(n for n in chain if n != "MODRM")
        if any(
            not (
                n.startswith(("ESIZE_", "NELEM_", "FIX_ROUND_LEN"))
                or n in ("SAE", "AVX512_ROUND")
            )
            for n in chain
        ):
            continue
        codes = set(variants[inum].values())
        if len(codes) != 1:
            continue
        controls: list[Control | None] = []
        complete = True
        for b in range(2):
            values = set()
            for c in cases:
                if b not in c.get("BCRC", (0, 1)):
                    continue
                for vl, mode, pp, w in product(
                    c.get("VL", range(4)),
                    c.get("MODE", range(3)),
                    c.get("VEX_PREFIX", range(4)),
                    c.get("REXW", range(2)),
                ):
                    if vl == 3 and (memory or not b):
                        continue
                    before, after, control = evaluate(
                        chain, mode, int(pp == 1), w, vl, b
                    )
                    if after is not None and after != before:
                        raise ValueError(
                            f"Vector operand size changed in {record.iform_enum}"
                        )
                    if after is not None and (mode, after) not in variants[inum]:
                        complete = False
                    if (
                        dest is not None
                        and fixed_broadcast is not None
                        and after is not None
                    ):
                        control = (
                            control[0],
                            bool(memory and b and fixed_broadcast),
                            control[2],
                            control[3],
                        )
                    values.add(control)
            if len(values) > 1:
                break
            controls.append(next(iter(values), None))
        else:
            code = codes.pop()
            if dest is not None:
                if complete:
                    pairs[code].append((inum, dest, src, controls))
                continue
            banks = ", ".join(
                "Register::" + (o[:3] + "0" if o != "MEM0" else "INVALID")
                for o in operands
            )
            contexts = sum(1 << (m * 4 + e) for m, e in variants[inum])
            forms[inum] = (
                "Vector",
                f"VectorForm {{ code: Code::{code}, banks: [{banks}], contexts: {contexts}, controls: [{', '.join(map(rust_control, controls))}], flags: {attrs} }}",
            )
    pair_forms = {}
    for code, rows in pairs.items():
        dests = {d for _, d, _, _ in rows}
        sources = {s for _, _, s, _ in rows if s is not None}
        if (
            len(rows) != code_records[code]
            or len(dests) != 1
            or len(sources) != 1
            or all(s is not None for _, _, s, _ in rows)
        ):
            continue
        # Each Code has one register wiring, with distinct controls for ModRM.mod and EVEX.b.
        modes = [
            {v[b] for _, _, s, v in rows if (s is None) == mem and v[b] is not None}
            for mem, b in product((False, True), range(2))
        ]
        if any(len(opts) > 1 for opts in modes):
            continue
        rr, er, mm, bc = (rust_control(next(iter(opts), None)) for opts in modes)
        pair = f"VectorPair {{ banks: [Register::{dests.pop()}, Register::{sources.pop()}], controls: [[{rr},{er}],[{mm},{bc}]] }}"
        for inum, _, _, _ in rows:
            pair_forms[inum] = code, pair
    return forms, pair_forms


class FormTables:
    def __init__(self, forms: dict[int, tuple[str, str]]):
        self.forms = forms
        self.items: dict[str, list[str]] = {k: [] for k in ("Vector", "Mixed")}
        self.blocks: dict[tuple[str, tuple[str, ...]], int] = {}

    def block(self, table: str, items: tuple[str, ...]) -> int:
        key = table, items
        if key not in self.blocks:
            self.blocks[key] = len(self.items[table]) + 1
            self.items[table].extend(items)
        return self.blocks[key]

    def route(
        self, inums: tuple[int, ...], general: Callable[[tuple[int, ...]], int]
    ) -> tuple[str, int]:
        kinds = {self.forms[i][0] if i in self.forms else "General" for i in inums}
        if len(kinds) == 1:
            kind = kinds.pop()
            return kind, general(inums) if kind == "General" else self.block(
                kind, tuple(self.forms[i][1] for i in inums)
            )
        mixed = []
        for i in inums:
            if i in self.forms:
                kind, record = self.forms[i]
                index = self.block(kind, (record,))
            else:
                kind, index = "General", general((i,))
            mixed.append(f"(FormTable::{kind}, {index})")
        return "Mixed", self.block("Mixed", tuple(mixed))

    def emit(self) -> list[str]:
        text = []
        for table, name, ty in (
            ("Vector", "VECTOR_FORMS", "VectorForm"),
            ("Mixed", "MIXED_FORMS", "(FormTable, u16)"),
        ):
            rows = self.items[table]
            text.append(f"pub(crate) static {name}: [{ty}; {len(rows)}] = [")
            text.extend(f"{row}," for row in rows)
            text.append("];")
        return text
