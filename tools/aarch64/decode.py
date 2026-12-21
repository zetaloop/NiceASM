import re
from collections import Counter, defaultdict
from xml.etree import ElementTree as ET

type Patterns = dict[str, list[tuple[int, int, str]]]


def diagram(
    boxes: list[ET.Element],
) -> tuple[int, int, dict[str, tuple[int, int]], tuple[int, int]]:
    mask = value = should = default = 0
    fields: dict[str, tuple[int, int]] = {}
    for box in boxes:
        width = int(box.get("width", "1"))
        start = int(box.attrib["hibit"]) + 1 - width
        if name := box.get("name"):
            fields[name] = start, width
        bits = "".join(
            c.text or "x" * int(c.get("colspan", "1")) for c in box.findall("c")
        )
        if bits.startswith("!= ") or set(bits) <= {"N", "Z"}:
            # The encoding index supplies the complete negated field comparison.
            continue
        cells = re.findall(r"\([01]\)|[x01]", bits)
        assert len(cells) == width and "".join(cells) == bits
        should |= (
            int("".join("1" if c.startswith("(") else "0" for c in cells), 2) << start
        )
        default |= int("".join("1" if c == "(1)" else "0" for c in cells), 2) << start
        bits = "".join(c if len(c) == 1 else "x" for c in cells)
        fixed = int("".join("0" if bit == "x" else "1" for bit in bits), 2) << start
        ones = int(bits.replace("x", "0"), 2) << start
        assert not (value ^ ones) & mask & fixed
        mask |= fixed
        value |= ones
    return mask, value, fields, (should & ~mask, default & ~mask)


def pattern(bits: str, start: int) -> tuple[int, int]:
    mask = int("".join("0" if bit == "x" else "1" for bit in bits), 2)
    return mask << start, int(bits.replace("x", "0"), 2) << start


def remaining(
    mask: int, value: int, excluded: list[tuple[int, int]] | tuple[tuple[int, int], ...]
) -> list[tuple[int, int]]:
    patterns = [(mask, value)]
    for bits, ones in excluded:
        split = []
        for mask, value in patterns:
            if (ones ^ value) & bits & mask:
                split.append((mask, value))
                continue
            free = bits & ~mask
            while free:
                bit = 1 << (free.bit_length() - 1)
                mask |= bit
                free ^= bit
                value |= ones & bit
                split.append((mask, value ^ bit))
        patterns = split
    return patterns


def dispatch(
    matches: dict[int, list[tuple[int, str]]], fallback: list[str]
) -> list[str]:
    lines = []
    if default := matches.get(0):
        ((_, target),) = default
        fallback = [target]
    for mask, values in matches.items():
        if not mask:
            continue
        if len(values) == 1:
            value, target = values[0]
            lines.append(f"if word & {mask:#x} == {value:#x} {{ return {target}; }}")
        else:
            lines.append(f"match word & {mask:#x} {{")
            lines.extend(f"{value:#x} => return {target}," for value, target in values)
            lines.append("_ => {} }")
    return lines + fallback


def node_dispatch(
    matches: dict[int, list[tuple[int, str]]], fallback: list[str]
) -> list[str]:
    common = 0xFFFF_FFFF
    for mask in matches:
        common &= mask
    groups: defaultdict[int, defaultdict[int, list[tuple[int, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    if common and len(matches) > 1:
        for mask, entries in matches.items():
            for value, target in entries:
                groups[value & common][mask & ~common].append((value & ~common, target))
    if len(groups) < 2:
        return dispatch(matches, fallback)
    lines = [f"match word & {common:#x} {{"]
    for value, group in groups.items():
        if len(group) == 1 and len(entries := next(iter(group.values()))) == 1:
            (mask,) = group
            ((bits, target),) = entries
            guard = f" if word & {mask:#x} == {bits:#x}" if mask else ""
            lines.append(f"{value:#x}{guard} => return {target},")
        else:
            lines.append(f"{value:#x} => {{")
            lines.extend(dispatch(group, []))
            lines.append("}")
    return [*lines, "_ => {} }", *fallback]


def identify(
    index: ET.Element, classes: Patterns, canonical: dict[str, str]
) -> list[str]:
    lines = []
    paths = Counter(
        n.attrib["iclass"] for n in index.iterfind("hierarchy//node[@iclass]")
    )
    emitted = set()

    def visit(node: ET.Element, held: int, base: int) -> str:
        matches: defaultdict[int, list[tuple[int, str]]] = defaultdict(list)
        if name := node.get("iclass"):
            function = f"id_{name}"
            if paths[name] > 1:
                if name in emitted:
                    return f"{function}(word)"
                # A shared leaf must work for every incoming branch of the encoding index.
                held = base = 0
                emitted.add(name)
            for mask, value, encoding in classes[name]:
                assert not (value ^ base) & held and not held & ~mask, encoding
                fields = canonical.get(encoding, "word")
                matches[mask & ~held].append(
                    (value & ~held, f"Some((Code::{encoding}, {fields}))")
                )
            body = dispatch(matches, ["None"])
        else:
            function = (
                "identify" if node is hierarchy else f"group_{node.attrib['groupname']}"
            )
            guards = []
            default = "None"
            for child in node.findall("node"):
                if not any(n.get("iclass") in classes for n in child.iter("node")):
                    continue
                mask = value = 0
                exclude = []
                for box in child.findall("decode/box"):
                    bits = box.findtext("c", "").strip()
                    if not bits:
                        continue
                    equal = not bits.startswith("!= ")
                    bits = bits.removeprefix("!= ")
                    assert len(bits) == int(box.get("width", "1"))
                    m, v = pattern(bits, int(box.attrib["hibit"]) + 1 - len(bits))
                    if equal:
                        mask |= m
                        value |= v
                    else:
                        exclude.append(f"word & {m:#x} != {v:#x}")
                assert not (value ^ base) & mask & held
                target = visit(child, held | mask, base | value)
                mask &= ~held
                value &= mask
                if exclude:
                    if mask:
                        exclude.insert(0, f"word & {mask:#x} == {value:#x}")
                    guards.append(f"if {' && '.join(exclude)} {{ return {target}; }}")
                elif mask:
                    matches[mask].append((value, target))
                else:
                    default = target
            body = node_dispatch(matches, [*guards, default])
        visibility = "pub(super) " if node is hierarchy else ""
        lines.extend(
            [
                f"{visibility}fn {function}(word: u32) -> Option<(Code,u32)> {{",
                *body,
                "}",
            ]
        )
        return f"{function}(word)"

    hierarchy = index.find("hierarchy")
    assert hierarchy is not None
    visit(hierarchy, 0, 0)
    return lines
