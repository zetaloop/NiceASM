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
        self.loops: dict[tuple[str, int], set[str]] = defaultdict(set)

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
        # The two legacy IP widths share an opcode and an address-sized counter.
        if mode != 2 and p.ii.iclass in ("LOOP", "LOOPE", "LOOPNE"):
            self.loops[p.ii.iclass, int(p.opcode, 0)].add(form.code)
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
        mask_bits = 0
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
                mask_bits = max(mask_bits, len(group))
                forms[group] = len(rows)
                rows.append(
                    f"Branch {{ contexts:{contexts}, first:{len(heads)}, count:{len(group)} }}"
                )
                for h, mask in group:
                    heads.append(
                        f"Head {{ contexts:{mask}, bytes:{list(h.bytes.ljust(width, bytes(1)))}, "
                        f"len:{len(h.bytes)}, opcode:{h.opcode}, reach:Reach::new({len(h.bytes) + h.osz + h.width},{h.width},{h.target}), "
                        f"osz:{str(bool(h.osz)).lower()}, repeat:{h.repeat}, hints:{h.hints} }}"
                    )
            numbers[code] = offset + forms[group] + 1

        ccs = (
            "O",
            "NO",
            "B",
            "NB",
            "Z",
            "NZ",
            "BE",
            "NBE",
            "S",
            "NS",
            "P",
            "NP",
            "L",
            "NL",
            "LE",
            "NLE",
        )
        jcc_short = ",".join(f"Code::J{cc}_RELBRB" for cc in ccs)
        step_arms = [
            "Code::JMP_RELBRB => BranchStep::Widen(JMP_NEAR[bits as usize]),",
            "Code::JMP_RELBR16 => BranchStep::Widen(Code::JMP_RELBR32),",
            "Code::XBEGIN_RELBR16 => BranchStep::Widen(Code::XBEGIN_RELBR32),",
        ]
        handled = {
            "JMP_RELBRB",
            "JMP_RELBR16",
            "XBEGIN_RELBR16",
        }
        for cc in ccs:
            step_arms.append(
                f"Code::J{cc}_RELBRB => BranchStep::Widen([Code::J{cc}_RELBR16,Code::J{cc}_RELBR32,Code::J{cc}_RELBRD][bits as usize]),"
            )
            step_arms.append(
                f"Code::J{cc}_RELBR16 => BranchStep::Widen(Code::J{cc}_RELBR32),"
            )
            handled.update((f"J{cc}_RELBRB", f"J{cc}_RELBR16"))
        short_loops = sorted(
            c
            for c in self.forms
            if c.startswith(("JCXZ_", "JECXZ_", "JRCXZ_", "LOOP_", "LOOPE_", "LOOPNE_"))
        )
        terminals = sorted(
            c
            for c in self.forms
            if c.endswith(("_RELBR32", "_RELBRD")) or c == "CALL_NEAR_RELBR16"
        )
        unhandled = set(self.forms) - handled - set(short_loops) - set(terminals)
        if unhandled:
            raise ValueError(f"Unhandled relative branch forms: {sorted(unhandled)}")
        partners = {}
        for first, second in self.loops.values():
            partners[first], partners[second] = second, first
        for code in short_loops:
            alternate = f"Some(Code::{partners[code]})" if code in partners else "None"
            step_arms.append(f"Code::{code} => BranchStep::ShortLoop({alternate}),")
        step_arms.append("_ => BranchStep::Terminal,")

        text.extend(
            [
                'use crate::x86::encoder::relative::{Branch,Head,Reach}; #[cfg(feature="alloc")] use crate::x86::encoder::relative::BranchStep;',
                f"pub(crate) const HEAD_BYTES:usize={width};",
                f'#[cfg(feature="alloc")] pub(crate) type HeadMask=u{next(n for n in (8, 16, 32, 64, 128) if mask_bits <= n)};',
                f"pub(crate) static BRANCHES:[Branch;{len(rows)}]=[{','.join(rows)}];",
                f"pub(crate) static HEADS:[Head;{len(heads)}]=[{','.join(heads)}];",
                f'#[cfg(feature="alloc")] pub(crate) static JCC_SHORT:[Code;16]=[{jcc_short}];',
                '#[cfg(feature="alloc")] pub(crate) const JMP_NEAR:[Code;3]=[Code::JMP_RELBR16,Code::JMP_RELBR32,Code::JMP_RELBRD];',
                '#[cfg(feature="alloc")] pub(crate) const CALL_NEAR:[Code;3]=[Code::CALL_NEAR_RELBR16,Code::CALL_NEAR_RELBR32,Code::CALL_NEAR_RELBRD];',
                f'#[cfg(feature="alloc")] pub(crate) fn branch_step(code:Code,bits:Bitness)->BranchStep{{match code{{{"".join(step_arms)}}}}}',
            ]
        )
        return numbers
