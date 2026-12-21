"""Project system register accessors onto the storage selected by EL, VHE and NV."""

import re
from collections.abc import Iterator

# EffectiveHCRX_EL2_NVTGE can only be set with EffectiveHCR_EL2_NVx == '101'.
BYTE = 0x0101_0101_0101_0101
NVTGE = (BYTE << 5) << 64
ALL = ((1 << 64) - 1) | NVTGE


def contexts(mask: int) -> tuple[int, int]:
    yes = (mask | (mask << 64)) & ALL
    return yes, ALL ^ yes


def condition(test: dict) -> tuple[int, int]:
    """Contexts in which each arm is possible. Unknown inputs permit both arms."""
    kind = test["_type"]
    if kind == "AST.Bool":
        return (ALL, 0) if test["value"] else (0, ALL)
    if kind == "AST.Function":
        if test["name"] == "ELIsInHost" and test["arguments"][0]["value"] == "EL2":
            return contexts(0xFF00_FF00_FF00_FF00)
        if (
            test["name"] == "IsFeatureImplemented"
            and test["arguments"][0].get("value") == "FEAT_NV3"
        ):
            return ALL, ALL ^ NVTGE
        if test["name"] == "EffectivelyAtEL0InHost":
            return contexts(0xFFFF | (0xFFFF << 32))[0], ALL
        if test["name"] == "EffectivelyAtEL0NotInHost":
            return contexts(0xFFFF | (0xFFFF << 16))[0], ALL
    if kind == "AST.UnaryOp" and test["op"] == "!":
        yes, no = condition(test["expr"])
        return no, yes
    if kind == "AST.BinaryOp":
        op, left, right = test["op"], test["left"], test["right"]
        if op in ("&&", "||"):
            a, b = condition(left)
            c, d = condition(right)
            return (a & c, b | d) if op == "&&" else (a | c, b & d)
        if left.get("_type") == "AST.DotAtom" and [
            v.get("value") for v in left["values"]
        ] == ["PSTATE", "EL"]:
            if target := re.fullmatch(r"EL([0-3])", str(right.get("value"))):
                assert op in ("==", "!=")
                yes, no = contexts(0xFFFF << (16 * int(target[1])))
                return (yes, no) if op == "==" else (no, yes)
        if left.get("name") == "EffectiveHCRX_EL2_NVTGE":
            assert op == "==" and right["value"] == "'1'"
            return NVTGE, ALL ^ NVTGE
        if left.get("name") == "EffectiveHCR_EL2_NVx":
            assert op in ("IN", "==", "!=")
            patterns = [
                x["value"].strip("'").replace("x", ".")
                for x in right.get("values", [right])
            ]
            yes, no = contexts(
                sum(
                    1 << n
                    for n in range(8)
                    if any(re.fullmatch(p, f"{n:03b}") for p in patterns)
                )
                * BYTE
            )
            return (no, yes) if op == "!=" else (yes, no)
    return ALL, ALL


def assignments(node: dict | list, contexts: int = ALL) -> Iterator[tuple[int, dict]]:
    if isinstance(node, list):
        for arm in node:
            yes, no = condition(arm["condition"])
            if contexts & yes:
                yield from assignments(arm["access"], contexts & yes)
            contexts &= no
            if not contexts:
                break
    elif node["_type"] == "Accessors.Permission.SystemAccess":
        yield from assignments([node], contexts)
    elif node["_type"] == "AST.Assignment":
        yield contexts, node


def offset(expr: dict, variable: str, index: int) -> int:
    match expr["_type"]:
        case "AST.Integer":
            return expr["value"]
        case "AST.Identifier":
            assert expr["value"] == variable
            return index
        case "AST.BinaryOp":
            a = offset(expr["left"], variable, index)
            b = offset(expr["right"], variable, index)
            assert expr["op"] in ("+", "*")
            return a + b if expr["op"] == "+" else a * b
    raise ValueError(expr)


def destination(
    node: dict, variable: str, index: int, names: set[str]
) -> str | int | None:
    kind = node["_type"]
    if kind == "AST.SquareOp":
        return destination(node["var"], variable, index, names)
    if kind == "AST.BinaryOp" and node["op"] == "::":
        # Some arrays expose the adjacent pair 2p+1:2p under a single selector p.
        left = destination(node["left"], variable, index, names)
        right = destination(node["right"], variable, index, names)
        assert left == right
        return left
    if kind != "AST.Function":
        return None
    name = node["name"].upper()
    args = node["arguments"]
    if name in ("NVMEM", "NVMEM128"):
        return offset(args[0], variable, index)
    if name in names:
        return name
    if variable:
        stem, sep, suffix = name.rpartition("_EL")
        candidate = f"{stem}{index}{sep}{suffix}" if sep else f"{name}{index}"
        if candidate in names:
            return candidate
    if len(args) == 1 and args[0].get("_type") == "AST.Function":
        return destination(args[0], variable, index, names)
    return None


type Routes = dict[str, dict[str | int | None, list[int]]]


def routes(entries: list[tuple[str, dict, int]], names: set[str]) -> Routes:
    result: Routes = {}
    cache = {}
    for name, accessor, index in entries:
        key = id(accessor)
        reading = accessor["name"] in ("A64.MRS", "A64.MRRS")
        if key not in cache:
            cache[key] = [
                (c, a["val" if reading else "var"])
                for c, a in assignments(accessor["access"])
            ]
        targets = result.setdefault(name, {})
        for contexts, node in cache[key]:
            target = destination(node, accessor.get("index_variable", ""), index, names)
            targets.setdefault(target, [0, 0])[int(not reading)] |= contexts
    return {name: r for name, r in result.items() if r.keys() - {name, None}}


def emit(bindings: Routes, names: list[str]) -> list[str]:
    masks: dict[tuple[int, int], int] = {}
    offsets = [0]
    rows = []
    for name in names:
        for target, (read, write) in bindings.get(name, {}).items():
            if isinstance(target, int):
                kind = f"Memory({target})"
            elif target is None:
                kind = "Unresolved"
            else:
                kind = f"Register(SysReg::{target})"
            rows.append(
                f"({masks.setdefault((read, write), len(masks))},Binding::{kind})"
            )
        offsets.append(len(rows))
    return [
        "use super::super::effects::Binding;",
        f"pub(in crate::aarch64) static CONTEXTS:[(u128,u128);{len(masks)}]={list(masks)};",
        f"pub(in crate::aarch64) static OFFSETS:[u16;{len(offsets)}]={offsets};",
        f"pub(in crate::aarch64) static ROUTES:[(u8,Binding);{len(rows)}]=[{','.join(rows)}];",
    ]
