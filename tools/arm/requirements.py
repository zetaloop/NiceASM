import re

from .system import register_fields

type Groups = tuple[tuple[str, ...], ...]
YES: Groups = ((),)
RESOURCE: Groups = (("?",),)


def either(*paths: Groups) -> Groups:
    choices = {frozenset(p) for path in paths for p in path}
    paths_sorted = [
        tuple(sorted(p)) for p in choices if not any(q < p for q in choices)
    ]
    return tuple(
        sorted(paths_sorted, key=lambda p: (any(a == "?" or "." in a for a in p), p))
    )


def both(a: Groups, b: Groups) -> Groups:
    return either(tuple(x + y for x in a for y in b))


def assuming(groups: Groups, known: set[str]) -> Groups:
    return either(tuple(tuple(t for t in group if t not in known) for group in groups))


TRACE_COUNTS = {
    "ADDRESS_COMPARATOR_PAIRS": "TRCIDR4.NUMACPAIRS",
    "CONTEXT_IDENTIFIER_COMPARATORS": "TRCIDR4.NUMCIDC",
    "VIRTUAL_CONTEXT_IDENTIFIER_COMPARATORS": "TRCIDR4.NUMVMIDC",
    "RESOURCE_SELECTOR_PAIRS": "TRCIDR4.NUMRSPAIR",
    "SINGLE_SHOT_COMPARATOR_CONTROLS": "TRCIDR4.NUMSSCC",
    "COUNTERS": "TRCIDR5.NUMCNTR",
    "EXTERNAL_INPUT_SELECTOR_RESOURCES": "TRCIDR5.NUMEXTINSEL",
}


def condition(node: dict) -> Groups:
    op = node.get("op")
    if op in ("&&", "||"):
        return (both if op == "&&" else either)(
            condition(node["left"]), condition(node["right"])
        )
    if node["_type"] == "AST.Bool":
        return YES if node["value"] else ()
    if op == "!":
        ((key,),) = condition(node["expr"])
        return (("!" + key,),)
    if op in ("==", "!=", ">"):
        left = node["left"]
        if left.get("name") == "UInt":
            (left,) = left["arguments"]
        assert left["_type"] == "Types.Field"
        name = left["value"]["name"] + "." + left["value"]["field"]
        value = node["right"]["value"]
        if isinstance(value, str):
            value = int(value.strip("'"), 2)
        return ((f"{name}{op}{value}",),)
    name = node["name"]
    arg = node["arguments"][0]["value"]
    if name == "IsFeatureImplemented":
        if arg in ("FEAT_GICv3", "FEAT_GICv3_NMI"):
            return RESOURCE
        return ((arg[5:].upper(),),)
    if name == "HaveEL":
        return ((arg,),)
    if name == "IsHighestEL":
        return ((arg, *(f"!EL{i}" for i in range(int(arg[-1]) + 1, 4))),)
    assert name in {
        "ImpDefBool",
        "HaveELUsingSecurityState",
        "IsG1ActivityMonitorImplemented",
        "IsG1ActivityMonitorOffsetImplemented",
    }
    return RESOURCE


def extent(accessor: dict, index: int) -> Groups:
    if "indexes" not in accessor:
        return YES

    def index_matches(test: dict) -> bool:
        if test["op"] == "||":
            return index_matches(test["left"]) or index_matches(test["right"])
        assert (
            test["op"] == "==" and test["left"]["value"] == accessor["index_variable"]
        )
        return index == test["right"]["value"]

    for branch in accessor["access"]["access"]:
        action = branch["access"]
        if not isinstance(action, dict) or action.get("name") != "Undefined":
            break
        check = branch["condition"]
        if check.get("op") == "!" and check["expr"].get("op") == "IN":
            expr = check["expr"]
            assert expr["left"]["value"] == accessor["index_variable"]
            if index not in {v["value"] for v in expr["right"]["values"]}:
                return ()
        if (
            check.get("op") == "&&"
            and check["right"].get("op") == "<"
            and str(check["right"]["left"].get("value")).startswith("NUM_")
            and index_matches(check["left"])
        ):
            return RESOURCE
        if (
            check.get("op") == "||"
            and check["left"].get("right", {}).get("op") == ">="
            and check["left"]["right"]["right"].get("value", "").startswith("NUM_")
        ):
            # Banked breakpoint and watchpoint arrays also depend on MDSELR.
            return RESOURCE
        if check.get("op") != ">=":
            continue
        rhs = check["right"]
        if (
            rhs["_type"] == "AST.Integer"
            and check["left"].get("value") == accessor["index_variable"]
        ):
            if index >= rhs["value"]:
                return ()
            continue
        if rhs.get("op") == "*":
            index //= rhs["right"]["value"]
            rhs = rhs["left"]
        name = rhs.get("value")
        if not isinstance(name, str) or not name.startswith("NUM_"):
            continue
        if not name.startswith("NUM_TRACE_"):
            return RESOURCE
        field = TRACE_COUNTS[name.removeprefix("NUM_TRACE_")]
        if field == "TRCIDR4.NUMRSPAIR":
            # Zero encodes no pairs. The numbered selectors start at pair one.
            assert index > 0
            index -= 1
        return ((f"{field}>{index}",),)
    return YES


def configuration(
    tests: dict[tuple[str, ...], int], descriptions: list[dict], visibility: str
) -> list[str]:
    masks = {}
    lines = [
        f"{visibility} fn config(id:u8,mut read:impl FnMut(SysReg)->Option<u64>)->Option<bool>{{match id{{"
    ]
    for group, i in tests.items():
        by_register: dict[str, list[str]] = {}
        for atom in group:
            m = re.fullmatch(r"(\w+)\.(\w+)(==|!=|>|<)(\d+)", atom)
            assert m
            reg, field, op, value = m.groups()
            name = re.sub(r"^TRCSSCSR\d+$", "TRCSSCSR<n>", reg)
            if name not in masks:
                masks[name] = register_fields(descriptions, name)
            # IHI 0064H.b §7.3.37 assigns bit 31 to REDFUNCNTR, not ETE's OE.
            mask = 1 << 31 if field == "REDFUNCNTR" else masks[name][field]
            shift = (mask & -mask).bit_length() - 1
            assert value == "0" or (mask >> shift) + 1 == 1 << mask.bit_count()
            by_register.setdefault(reg, []).append(
                f"(v&{mask:#x}){op}{int(value) << shift}"
            )
        expr = "None"
        for reg, terms in by_register.items():
            test = f"read(SysReg::{reg}).map(|v|" + "&&".join(terms) + ")"
            expr = (
                test if expr == "None" else f"crate::arm::barrier::and({expr},||{test})"
            )
        lines.append(f"{i}=>{expr},")
    return [*lines, "_=>unreachable!(),}}"]
