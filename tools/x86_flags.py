import importlib
import tomllib
from collections import defaultdict
from pathlib import Path

from . import x86_leaves
from .x86_encoding import Encodings, pattern_calls

FIELDS = ("read", "written", "cleared", "set", "undefined", "conditional")
ACTION = {"tst": 0, "mod": 1, "ah": 1, "pop": 1, "0": 2, "1": 3, "u": 4}
SHIFTS = {
    "SHL": "Shift",
    "SHR": "Shift",
    "SAR": "Arithmetic",
    "SHLD": "Double",
    "SHRD": "Double",
    "ROL": "Rotate",
    "ROR": "Rotate",
    "RCL": "Carry",
    "RCR": "Carry",
}


def flag_rules(
    enc: Encodings,
    variants: dict,
    codes: dict,
    names: list[str],
    checks: dict[str, str],
    output: Path,
) -> dict[tuple[str, int], tuple[int, int, int] | None]:
    positions = {}
    shift = 0
    for name, width in importlib.import_module("flag_gen").flag_set_t.field_pairs:
        if not name.startswith(("fc", "must_be")):
            positions[name.lstrip("_")] = ((1 << width) - 1) << shift
        shift += width
    positions["all"] = sum(positions.values())
    data = tomllib.loads(Path(__file__).with_suffix(".toml").read_text())
    corrections = defaultdict(list)
    for scope, entries in data.items():
        modes = {"flags": (0, 1, 2), "long": (2,)}[scope]
        for selectors, groups in entries.items():
            for bits, roles in groups.items():
                mask = 0
                for bit in bits.split():
                    mask |= positions[bit]
                fields = tuple(FIELDS.index(role) for role in roles.split())
                for selector in selectors.split():
                    for mode in modes:
                        corrections[selector, mode].append((mask, fields))

    empty = (0,) * len(FIELDS)
    actions: dict[tuple[int, ...], int] = {empty: 0}
    by_code = defaultdict(lambda: defaultdict(dict))
    entries = {}
    for p in enc.patterns:
        r = p.ii
        masks = list(empty)
        for rec in r.flags_info.flags_recs if r.flags_info else ():
            for a in rec.flag_actions:
                if a.flag not in positions:
                    continue
                field = ACTION[a.action]
                masks[field] |= positions[a.flag]
                if field and rec.may_must == "MAY":
                    masks[-1] |= positions[a.flag]
        nf = "APX_NF" in (r.attributes or ())
        rep = r.inum in enc.repeated
        scc = "EVAPX_SCC" in pattern_calls(r)
        for (mode, _), code in variants[r.inum].items():
            if r.iclass in {"INT", "INT1", "INT3", "INTO", "SYSENTER", "SYSCALL"}:
                entries[code] = {
                    "INTO": "Into",
                    "SYSENTER": "System",
                    "SYSCALL": "System",
                }.get(r.iclass, "Interrupt")
            corrected = masks.copy()
            if not nf:
                for mask, fields in corrections.get((r.iclass, mode), ()):
                    for j in range(len(corrected)):
                        if j in fields:
                            corrected[j] |= mask
                        else:
                            corrected[j] &= ~mask
            action = actions.setdefault(tuple(corrected), len(actions))
            if nf:
                if any(corrected[1:]):
                    raise ValueError(f"Unexpected NF flag write: {r.iform_enum}")
                rule = ("Plain", action)
            elif r.iclass == "SYSCALL_AMD":
                rule = ("AmdCall", action)
            elif r.iclass in SHIFTS:
                ops = codes[code].operands
                if (
                    ops[-1].kind == "Immediate"
                    and sum(o.kind == "Immediate" for o in ops) == 1
                ):
                    count = "None"
                elif ops[-1].kind == "Register" and set(ops[-1].registers) == {"CL"}:
                    count = f"Some({len(ops) - 1})"
                else:
                    raise ValueError(f"Unknown shift count in {code}")
                rule = (
                    "Shift",
                    "Count::" + SHIFTS[r.iclass],
                    ops[0].bits,
                    count,
                )
            elif scc:
                (condition,) = p.constraints["SCC"]
                rule = ("Compare", action, condition)
            else:
                rule = ("Plain", action)
            if by_code[code][mode].setdefault((nf, rep), rule) != rule:
                raise ValueError(f"Conflicting flag rules for {code}")

    rules: dict[tuple, int] = {("Plain", 0): 0}
    ids = []
    images = list(actions)
    fred = actions.setdefault(
        (positions["all"], 0, positions["all"], 0, 0, 0), len(actions)
    )
    registers = {}
    guards = {}
    leaves = {}
    for name in names:
        modes = {}
        for mode, cases in by_code[name].items():
            rule = cases.get((False, False), ("Plain", 0))
            if (True, False) in cases and rule[0] == "Plain":
                suppressed = cases[True, False]
                if rule != suppressed:
                    rule = ("Suppress", rule[1], suppressed[1])
            if (False, True) in cases and rule != cases[False, True]:
                assert rule[0] == cases[False, True][0] == "Plain"
                rule = ("Repeat", rule[1], cases[False, True][1])
            modes[mode] = rule
            if rule[0] == "Plain" and name not in entries:
                read, written, cleared, set_bits, undefined, conditional = images[
                    rule[1]
                ]
                registers[name, mode] = (
                    read,
                    (written | cleared | set_bits | undefined) & ~conditional,
                    conditional,
                )
            else:
                registers[name, mode] = None
        common = next(iter(modes.values()), ("Plain", 0))
        if name in codes and x86_leaves.rows(codes[name].mnemonic, 2):
            choices = {}
            for mode in modes:

                def image(group, possible):
                    flags = (
                        x86_leaves.possible_flags(group)
                        if possible
                        else x86_leaves.flags(group[0].flags)
                    )
                    return actions.setdefault(flags, len(actions))

                selector = x86_leaves.dispatch(codes[name].mnemonic, mode, image)
                choices[mode] = leaves.setdefault(selector, len(leaves))
            common = (
                "Leaves",
                str([choices.get(m, next(iter(choices.values()))) for m in range(3)]),
            )
        elif name in entries:
            assert all(rule[0] == "Plain" for rule in modes.values())
            common = (
                "Entry",
                str([modes.get(i, common)[1] for i in range(3)]),
                fred,
                "EntryKind::" + entries[name],
            )
        elif any(rule != common for rule in modes.values()):
            assert all(rule[0] == "Plain" for rule in modes.values())
            common = ("Mode", str([modes.get(i, common)[1] for i in range(3)]))
        index = rules.setdefault(common, len(rules))
        if index and name in checks:
            index = rules.setdefault(
                ("Checked", index, guards.setdefault(checks[name], len(guards))),
                len(rules),
            )
        ids.append(index)
    rows = [
        "F{" + ",".join(f"{f}:{v}" for f, v in zip(FIELDS, row, strict=True)) + "}"
        for row in actions
    ]
    plans = [f"{kind}({','.join(map(str, args))})" for kind, *args in rules]
    output.write_text(
        "use crate::x86::{environment::When as W,flags::{FlagEffects as F,Count,EntryKind,FlagRule::{self,*}}};\n"
        "pub(crate) fn leaf(row:u8,input:Option<u64>,mode:crate::x86::Mode)->u8{match row{"
        + "".join(f"{n}=>{expr}," for expr, n in leaves.items())
        + "_=>unreachable!()}}\n"
        f"pub(crate) static CHECKS:[&[W];{len(guards)}]=[{','.join(guards)}];\n"
        f"pub(crate) static ACTIONS:[F;{len(rows)}]=[{','.join(rows)}];\n"
        f"pub(crate) static RULES:[FlagRule;{len(plans)}]=[{','.join(plans)}];\n"
        f"pub(crate) static IDS:[u8;{len(ids)}]={ids};"
    )
    return registers
