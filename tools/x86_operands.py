import re
from collections import defaultdict
from collections.abc import Callable
from functools import cache
from itertools import product
from typing import Any

MANDATORY_REP = 1 << 6


def pattern_calls(record: Any) -> tuple[str, ...]:
    return tuple(
        bit.nonterminal_name() for bit in record.ipattern.bits if bit.is_nonterminal()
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
    mandatory_rep = "REP" not in attrs and any(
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
) -> dict[int, tuple[str, str]]:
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
    def implicit_register(name: str) -> bool:
        # A hidden register lookup may reject an encoding (e.g. a required mask).
        table = tables[name]
        domains = {"MASK": range(8), "EOSZ": range(1, 4)}
        if any(key not in domains for key in table.cnames):
            return False
        for key in product(*(domains[k] for k in table.cnames)):
            rule = table.tuple2rule.get(key)
            if rule is None or pattern_calls(rule):
                return False
            outputs = [o for o in rule.operands if o.type != "imm"]
            if (
                len(outputs) != 1
                or outputs[0].name != "OUTREG"
                or outputs[0].type != "reg"
                or outputs[0].bits == "XED_REG_ERROR"
            ):
                return False
        return True

    forms = {}
    for inum, p in {p.ii.inum: p for p in patterns}.items():
        record = p.ii
        operands = tuple(
            o.lookupfn_name if o.type == "nt_lookup_fn" else o.name for o in specs[inum]
        )
        integer = (
            p.vv == 0
            and len(operands) == 2
            and re.fullmatch(r"GPR(8|16|32|64|v)_R", operands[1])
        )
        if integer:
            if operands[0] not in ("MEM0", operands[1][:-1] + "B"):
                continue
        elif not (
            p.vv == 2
            and len(operands) == 3
            and re.fullmatch("[XYZ]MM_R3", operands[0])
            and re.fullmatch("[XYZ]MM_N3", operands[1])
            and (operands[2] == "MEM0" or re.fullmatch("[XYZ]MM_B3", operands[2]))
        ):
            continue
        memory = "MEM0" in operands
        cases = constraints[inum]
        chain = pattern_calls(record)
        attrs = flags(record)
        if (
            any(
                not set(c.get("MOD", range(4))) <= ({0, 1, 2} if memory else {3})
                for c in cases
            )
            or chain.count("MODRM") != int(memory)
            or set(record.attributes or ()) & {"GATHER", "NO_REG_MATCH", "NO_RIP_REL"}
            or any(
                o.name in fields
                or not (
                    o.type == "reg"
                    or (o.type == "nt_lookup_fn" and implicit_register(o.lookupfn_name))
                )
                for o in record.operands
                if o not in specs[inum] and o.type != "imm"
            )
        ):
            continue
        # The shared address reader implements MODRM. Project the remaining rules at generation time.
        chain = tuple(n for n in chain if n != "MODRM")
        if integer:
            if set(chain) - {"DF64", "CR_WIDTH"} or "NO_SRC_DEST_MATCH" in (
                record.attributes or ()
            ):
                continue
            lanes = {}
            for mode, osz, w in product(range(3), range(2), range(2)):
                before, after, _ = evaluate(chain, mode, osz, w, 0, 0)
                if after is None:
                    break
                width = integer.group(1)
                bank = (
                    {1: "AX", 2: "EAX", 3: "RAX"}[after]
                    if width == "v"
                    else {"8": "AL", "16": "AX", "32": "EAX", "64": "RAX"}[width]
                )
                code = variants[inum].get((mode, after), "INVALID")
                lane = f"(Code::{code}, Register::{bank})"
                if lanes.setdefault((mode, before), lane) != lane:
                    break
            else:
                rows = [
                    "["
                    + ", ".join(
                        lanes.get((m, e), "(Code::INVALID, Register::INVALID)")
                        for e in range(4)
                    )
                    + "]"
                    for m in range(3)
                ]
                forms[inum] = (
                    "Integer",
                    f"IntegerForm {{ lanes: [{', '.join(rows)}], flags: {attrs} }}",
                )
            continue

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
        controls = []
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
                    values.add(control)
            if len(values) > 1:
                break
            scale, broadcast, sae, rounding = next(
                iter(values), (0, False, False, False)
            )
            controls.append(
                f"VectorControl::new({scale}, {str(broadcast).lower()}, {str(sae).lower()}, {str(rounding).lower()})"
            )
        else:
            banks = ", ".join(
                "Register::" + (o[:3] + "0" if o != "MEM0" else "INVALID")
                for o in operands
            )
            contexts = sum(1 << (m * 4 + e) for m, e in variants[inum])
            forms[inum] = (
                "Vector",
                f"VectorForm {{ code: Code::{codes.pop()}, banks: [{banks}], contexts: {contexts}, controls: [{', '.join(controls)}], flags: {attrs} }}",
            )
    return forms


class FormTables:
    def __init__(self, forms: dict[int, tuple[str, str]]):
        self.forms = forms
        self.items: dict[str, list[str]] = {
            k: [] for k in ("Integer", "Vector", "Mixed")
        }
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
            ("Integer", "INTEGER_FORMS", "IntegerForm"),
            ("Vector", "VECTOR_FORMS", "VectorForm"),
            ("Mixed", "MIXED_FORMS", "(FormTable, u16)"),
        ):
            rows = self.items[table]
            text.append(f"pub(crate) static {name}: [{ty}; {len(rows)}] = [")
            text.extend(f"{row}," for row in rows)
            text.append("];")
        return text
