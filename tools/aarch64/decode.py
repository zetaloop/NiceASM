from collections import Counter, defaultdict
from xml.etree import ElementTree as ET

from ..arm.decode import dispatch, node_dispatch, pattern

type Patterns = dict[str, list[tuple[int, int, str]]]


def identify(
    index: ET.Element, classes: Patterns, canonical: dict[str, str], overlays: set[str]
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
        prefix = "pub(super) " if node is hierarchy else ""
        if name in overlays:
            prefix = "const "
        lines.extend(
            [
                f"{prefix}fn {function}(word: u32) -> Option<(Code,u32)> {{",
                *body,
                "}",
            ]
        )
        return f"{function}(word)"

    hierarchy = index.find("hierarchy")
    assert hierarchy is not None
    visit(hierarchy, 0, 0)
    return lines
