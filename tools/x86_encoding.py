import importlib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from itertools import groupby
from typing import Any, NamedTuple

# XED prefix identifiers to the pp bits in VEX, XOP and EVEX.
PREFIX = (0, 1, 3, 2)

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


class Opcode(NamedTuple):
    space: int
    map: int
    byte: int
    variable_bits: int


class Form(NamedTuple):
    opcode: Opcode
    operands: tuple[str, ...]
    name: str


type Tests = tuple[tuple[str, tuple[int, ...]], ...]


class Target[Op, P](NamedTuple):
    operation: Op
    params: P


def target_rows[O, P](
    cases: Iterable[tuple[Target[O, P], Tests]],
) -> tuple[tuple[Target[O, P], ...], tuple[tuple[int, Tests], ...]]:
    numbers = {}
    rows = tuple(
        (numbers.setdefault(target, len(numbers)), tests) for target, tests in cases
    )
    return tuple(numbers), rows


def alternatives(values: Iterable[int]) -> str:
    parts = []
    for _, group in groupby(enumerate(sorted(values)), lambda item: item[1] - item[0]):
        values_in_run = [value for _, value in group]
        first, last = values_in_run[0], values_in_run[-1]
        parts.append(str(first) if first == last else f"{first}..={last}")
    return " | ".join(parts)


type Rule = int | str | tuple[int, int] | Switch


class Switch(NamedTuple):
    axis: str
    cases: tuple[tuple[tuple[int, ...], Rule], ...]
    default: Rule

    def __str__(self) -> str:
        cases = "".join(
            f"{' | '.join(map(str, keys))} => {rule}," for keys, rule in self.cases
        )
        return f"match {self.axis} {{ {cases}_ => {self.default} }}"


def select[V: Rule](
    rows: dict[tuple, V], axes: tuple[str, ...], used: set[str] | None = None
) -> Rule:
    values = set(rows.values())
    if len(values) == 1:
        return values.pop()
    for i in range(len(axes)):
        small = {k[:i] + k[i + 1 :]: v for k, v in rows.items()}
        if all(small[k[:i] + k[i + 1 :]] == v for k, v in rows.items()):
            return select(small, axes[:i] + axes[i + 1 :], used)
    groups = defaultdict(dict)
    for (first, *rest), number in rows.items():
        groups[first][tuple(rest)] = number
    arms = defaultdict(list)
    for k, group in sorted(groups.items()):
        arms[select(group, axes[1:], used)].append(k)
    if used is not None:
        used.add(axes[0])
    default = max(arms, key=lambda key: len(arms[key]))
    return Switch(
        axes[0],
        tuple((tuple(keys), rule) for rule, keys in arms.items() if rule != default),
        default,
    )


def spelling_rules(cases: dict[str, Rule]) -> tuple[str, dict[str, int]]:
    default = (0, 0)
    rules: dict[Rule, int] = {default: 0}
    ids = {
        code: rules.setdefault(rule, len(rules)) for code, rule in sorted(cases.items())
    }
    arms = "".join(f"{idx}=>{rule}," for rule, idx in rules.items() if idx)
    return f"match super::SPELLINGS[usize::from(code.0)] {{{arms}_=>{default}}}", ids


def ignored_bits(
    text: list[str], rows: dict[str, dict[tuple, tuple[int, int]]]
) -> dict[str, int]:
    axes = ("mode", "memory")
    used: set[str] = set()
    cases = {code: select(values, axes, used) for code, values in rows.items()}
    body, ids = spelling_rules(cases)
    args = ",".join((axis if axis in used else "_") + ":u8" for axis in axes)
    text.append(f"pub(crate) fn ignored_bits(code:Code,{args})->(u8,u8){{{body}}}")
    return ids


def free_bits(values: set[int]) -> int:
    return sum(
        1 << i
        for i in range(max(values).bit_length())
        if all(v ^ (1 << i) in values for v in values)
    )


def modrm_kinds(enc: Encodings, mapping: Any) -> list[int]:
    if mapping.modrm == "yes":
        return [1] * 256
    if mapping.modrm == "no":
        return [0] * 256
    kinds = [0] * 256
    for opcode, kind in enc.modrm[mapping.map_name].items():
        kinds[int(opcode, 0)] = {
            "XED_ILD_HASMODRM_FALSE": 0,
            "XED_ILD_HASMODRM_TRUE": 1,
            "XED_ILD_HASMODRM_IGNORE_MOD": 2,
            "XED_ILD_HASMODRM_UD0": 3,
            "XED_ILD_HASMODRM_UNDEF": 0,
        }[kind]
    return kinds


def opcode_pages(
    text: list[str], ty: str, maps: dict[tuple[int, int], list[list[str]]]
) -> None:
    blocks: dict[tuple[str, ...], int] = {}
    raw_maps = []
    for (space, mapping), pages in maps.items():
        directory = [
            [
                blocks.setdefault(tuple(row[i : i + 16]), len(blocks))
                for i in range(0, 256, 16)
            ]
            for row in pages
        ]
        raw_maps.append((space, mapping, directory))
    idx_ty = "u8" if len(blocks) <= 256 else "u16"
    tables = []
    for space, mapping, directory in raw_maps:
        name = f"MAP_{space}_{mapping}"
        text.append(f"static {name}:[[{idx_ty};16];{len(directory)}]={directory};")
        tables.append(f"({space},{mapping})=>&{name},")
    text.append(f"static BLOCKS:[[{ty};16];{len(blocks)}]=[")
    text.extend(f"[{','.join(block)}]," for block in blocks)
    text.extend(
        [
            "];",
            f"pub(crate) fn page(space:u8,map:u8,prefix:u8)->Option<&'static [{idx_ty};16]>{{let pages=match(space,map){{",
            *tables,
            "_=>return None,};Some(&pages[usize::from(prefix)])}",
            f"#[inline(always)]pub(crate) fn opcode(page:&[{idx_ty};16],op:u8)->{ty}{{",
            "BLOCKS[usize::from(page[usize::from(op>>4)])][usize::from(op&15)]}",
        ]
    )


def register_fields(agi: Any, lookups: set[str]) -> dict[str, str]:
    bits = {"REG", "RM", "SRM", "VEXDEST210", "ESRC", "MASK"}

    @cache
    def inputs(name: str) -> frozenset[str]:
        fields = set()
        for rule in agi.generator_dict[name].parser_output.instructions:
            for bit in rule.ipattern.bits:
                if bit.is_operand_decider() and bit.token in bits:
                    fields.add(bit.token)
                if bit.is_nonterminal():
                    fields.update(inputs(bit.nonterminal_name()))
            for operand in rule.operands:
                if operand.type == "nt_lookup_fn":
                    fields.update(inputs(operand.lookupfn_name))
        return frozenset(fields)

    result = {}
    for name in lookups:
        fields = inputs(name)
        if len(fields) > 1:
            raise ValueError(f"Multiple register number fields in {name}: {fields}")
        result[name] = next(iter(fields), name)
    return result


@dataclass
class Encodings:
    patterns: list[Any]
    state_space: Any
    modrm: Any
    opcodes: dict[int, Opcode]
    repeated: set[int]

    @classmethod
    def read(cls, agi: Any) -> Encodings:
        ild = importlib.import_module("ild")
        constraints = importlib.import_module("ild_cdict")
        eosz = importlib.import_module("ild_eosz")
        easz = importlib.import_module("ild_easz")
        imm = importlib.import_module("ild_imm")
        disp = importlib.import_module("ild_disp")
        modrm = importlib.import_module("ild_modrm")
        state_space = constraints.get_all_constraints_state_space(agi)
        ild.init_debug(agi)
        patterns = ild.get_patterns(
            agi,
            eosz.get_eosz_binding_nts(agi),
            easz.get_easz_binding_nts(agi),
            imm.get_imm_binding_nts(agi),
            disp.get_disp_binding_nts(agi),
            disp.get_brdisp_binding_nts(agi),
            state_space,
        )
        importlib.import_module("ild_info").init_ild_gap()
        modrm_table = modrm._gen_modrm_lookup(
            agi, ild._get_info_storage(agi, patterns, 0), ild.debug
        )
        ild.debug.close()
        spans: dict[int, set[int]] = defaultdict(set)
        for p in patterns:
            spans[p.ii.inum].add(int(p.opcode, 0))
        opcodes = {}
        for p in patterns:
            i = p.ii.inum
            if i not in opcodes:
                values = spans[i]
                base = min(values)
                variable = len(values) - 1
                if variable and (
                    variable != (1 << p.missing_bits) - 1
                    or base & variable
                    or values != set(range(base, base + variable + 1))
                ):
                    raise ValueError(f"Invalid embedded opcode field: {p.ptrn}")
                opcodes[i] = Opcode(p.vv, p.map_info.map_id, base, variable)
        forms = {(p.ii.iform_enum, opcodes[p.ii.inum]) for p in patterns}
        # Both REP MOVSB and REP XSTORE have an unprefixed form; PadLock XCRYPT requires F3.
        repeated = {
            p.ii.inum
            for p in patterns
            if "REP" in (p.ii.attributes or ())
            and p.ii.iclass.startswith(("REP_", "REPE_", "REPNE_"))
            and (p.ii.iform_enum.split("_", 1)[1], opcodes[p.ii.inum]) in forms
        }
        return cls(patterns, state_space, modrm_table, opcodes, repeated)
