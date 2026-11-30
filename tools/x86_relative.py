from collections import defaultdict
from typing import Any, NamedTuple


class Head(NamedTuple):
    bytes: bytes
    opcode: int
    width: int
    target: int
    osz: int
    repeat: int
    hints: int


class RelativeForms:
    def __init__(self) -> None:
        self.forms: dict[str, dict[tuple[int, int, int, int], Head]] = defaultdict(dict)

    def add(
        self, p: Any, form: Any, mode: int, osz: int, w: int, asz: int, rex: int
    ) -> None:
        pred = p.constraints
        if (
            tuple(s.field for s in form.slots) != ("Branch",)
            or form.tail.immediate
            or form.tail.second
            or form.trailing_opcode
            or pred.keys()
            - {
                "MODE",
                "OSZ",
                "REXW",
                "ASZ",
                "EASZ",
                "REX2",
                "REP",
                "MODEP5",
                "MOD",
                "REG",
                "RM",
            }
        ):
            raise ValueError(f"Unmodelled relative encoding: {p.ii.iform_enum}")
        head = bytearray()
        if rex == 2:
            head.extend((0xD5, p.map_info.map_id << 7 | w << 3))
        else:
            if rex:
                head.append(0x40 | w << 3)
            head.extend(
                int(byte, 16)
                for byte in p.map_info.get_legacy_escapes()
                if byte not in (None, "N/A")
            )
        opcode = len(head)
        head.append(0)
        if "MOD" in pred:
            (mod,), (reg,), (rm,) = (pred[k] for k in ("MOD", "REG", "RM"))
            if mod != 3:
                raise ValueError(
                    f"Relative encoding needs an address: {p.ii.iform_enum}"
                )
            head.append(mod << 6 | reg << 3 | rm)
        hints = sum(1 << (hint - 1) for hint in form.prefix.hints)
        choices = self.forms[form.code]
        mpx = "MPX_PREFIX_ABLE" in (p.ii.attributes or ())
        for rep in pred.get("REP", (0, 2, 3)):
            visible = 2 if mpx and rep == 2 else 0
            key = mode, asz, visible, form.tail.wrap
            option = Head(
                bytes(head),
                opcode,
                form.tail.displacement,
                8 << form.tail.wrap,
                osz,
                rep if not visible else 0,
                hints,
            )
            # Ignore redundant prefixes, but retain different architectural target widths.
            if key not in choices or self.order(option) < self.order(choices[key]):
                choices[key] = option

    @staticmethod
    def order(head: Head):
        return len(head.bytes) + head.osz + bool(head.repeat), head

    def emit(self, text: list[str], offset: int) -> dict[str, int]:
        numbers = {}
        forms = {}
        heads = []
        rows = []
        width = max(
            len(h.bytes) for choices in self.forms.values() for h in choices.values()
        )
        for code, choices in sorted(self.forms.items()):
            masks: dict[Head, int] = defaultdict(int)
            contexts = 0
            for (mode, asz, repeat, _), head in choices.items():
                bit = 1 << (mode * 6 + asz * 3 + (0, 2, 3).index(repeat))
                masks[head] |= bit
                contexts |= bit
            group = tuple((h, masks[h]) for h in sorted(masks, key=self.order))
            if group not in forms:
                forms[group] = len(rows)
                rows.append(
                    f"Branch {{ contexts:{contexts}, first:{len(heads)}, count:{len(group)} }}"
                )
                for h, mask in group:
                    heads.append(
                        f"Head {{ contexts:{mask}, bytes:{list(h.bytes.ljust(width, bytes(1)))}, "
                        f"len:{len(h.bytes)}, opcode:{h.opcode}, width:{h.width}, target:{h.target}, "
                        f"osz:{str(bool(h.osz)).lower()}, repeat:{h.repeat}, hints:{h.hints} }}"
                    )
            numbers[code] = offset + forms[group] + 1
        text.extend(
            [
                "use crate::x86::encoder::relative::{Branch,Head};",
                f"pub(crate) const HEAD_BYTES:usize={width};",
                f"pub(crate) static BRANCHES:[Branch;{len(rows)}]=[{','.join(rows)}];",
                f"pub(crate) static HEADS:[Head;{len(heads)}]=[{','.join(heads)}];",
            ]
        )
        return numbers
