from collections import defaultdict
from typing import Any, NamedTuple

from .x86_relative import RelativeForms


class Operand(NamedTuple):
    field: str
    bank: str
    mask: int
    mapping: int


class Encoding(NamedTuple):
    operands: tuple[Operand, ...]
    immediate: int
    digit: int
    modrm: bool
    lock: bool


class Emitter:
    def __init__(
        self, banks: dict[tuple[str, ...], int], repeats: dict[str, int]
    ) -> None:
        self.banks = banks
        self.repeats = repeats
        self.relative = RelativeForms()
        self.forms: dict[str, Encoding] = {}
        self.unsupported: set[str] = set()
        self.prefixes: dict[str, dict[tuple[int, bool, bool], set[int]]] = defaultdict(
            lambda: defaultdict(set)
        )

    def add(
        self, p: Any, form: Any, mode: int, osz: int, w: int, asz: int, rex: int
    ) -> None:
        if any(s.field == "Branch" for s in form.slots):
            self.relative.add(p, form, mode, osz, w, asz, rex)
            return
        if p.map_info.map_id or form.code in self.unsupported:
            return
        pred = p.constraints
        if (
            pred.keys() - {"REG", "MOD", "MODE", "LOCK", "REX2", "REXW", "OSZ"}
            or form.tail.second
            or form.tail.displacement
            or form.prefix.hints
            or form.prefix.no_rip
        ):
            # A Code must cover both r/m choices and every mode in which it decodes.
            self.unsupported.add(form.code)
            return
        slots = []
        for field, bank, mask, table in form.slots:
            if table:
                values = next(row for row, i in self.banks.items() if i == table)
                if values[0] == "AL":
                    bank, table = "AL", 0
            slots.append(Operand(field, bank, mask, table))
        (reg,) = pred.get("REG", (0,))
        desc = Encoding(
            tuple(slots), form.tail.immediate, reg, "MOD" in pred, form.prefix.lock
        )
        if self.forms.setdefault(form.code, desc) != desc:
            raise ValueError(
                f"Conflicting encoding fields: {form.code}: {self.forms[form.code]} / {desc}"
            )
        mem = "MOD" in pred and 3 not in pred["MOD"]
        self.prefixes[form.code][mode, mem, rex == 2].add(osz | w << 1)

    def emit(self, text: list[str]) -> dict[str, int]:
        numbers = {}
        shapes = {}
        sizes = {}
        data = []
        encodings = {}
        bank_fields = {"R", "B", "Rm", "Op", "Fixed"}
        codes = sorted(self.forms.keys() - self.unsupported)
        bank_count = max(
            sum(s.field in bank_fields for s in self.forms[c].operands) for c in codes
        )
        for code in codes:
            form = self.forms[code]
            physical = []
            for mode in range(3):
                variants = [
                    v for (m, _, _), v in self.prefixes[code].items() if m == mode
                ]
                if not variants:
                    physical.append(0)
                    continue
                common = set.intersection(*variants)
                if not common:
                    raise ValueError(f"No common operand size: {code}")
                physical.append(min(common, key=lambda p: (p.bit_count(), p)))
            size = sizes.setdefault(tuple(physical), len(sizes))
            rex = {r for m, _, r in self.prefixes[code] if m == 2}
            for mem in (False, True):
                available = {
                    r
                    for m, is_mem, r in self.prefixes[code]
                    if m == 2 and mem == is_mem
                }
                if available and available != rex:
                    raise ValueError(
                        f"REX2 availability depends on the r/m operand: {code}"
                    )
            regs = [s.bank for s in form.operands if s.field in bank_fields]
            regs += ["INVALID"] * (bank_count - len(regs))
            fields = tuple((s.field, s.mask, s.mapping) for s in form.operands)
            shape = shapes.setdefault(fields, len(shapes))
            flags = (
                int(form.modrm)
                | int(form.lock) << 1
                | int(True in rex) << 2
                | int(any(s.field == "Moffs" for s in form.operands)) << 3
                | int(rex == {True}) << 4
            )
            repeat = self.repeats.get(code, 0)
            key = tuple(regs), shape, size, form.immediate, form.digit, repeat, flags
            if key not in encodings:
                encodings[key] = len(data) + 1
                data.append(
                    f"Encoding {{ banks: [{','.join('Register::' + r for r in regs)}], shape:{shape}, size:{size}, imm:{form.immediate}, digit:{form.digit}, repeat:{repeat}, flags:{flags} }}"
                )
            numbers[code] = encodings[key]
        text.extend(
            [
                "use crate::x86::{Bitness,EncodeError};",
                "use crate::x86::encoder::legacy::{Encoding,Fields};",
                f"pub(crate) const BANK_COUNT:usize={bank_count};",
                f"pub(crate) static ENCODINGS:[Encoding;{len(data)}]=[{','.join(data)}];",
                f"pub(crate) static SIZES:[[u8;3];{len(sizes)}]={[list(s) for s in sizes]};",
                "pub(crate) fn fields(form:&Encoding,bits:Bitness,inst:&Instruction)->Result<Fields,EncodeError>{",
                "let mut f=Fields::new(form);match form.shape {",
            ]
        )
        for fields, index in shapes.items():
            text.append(f"{index}=>{{")
            roles = [field for field, _, _ in fields]
            if "Rm" in roles:
                text.append(f"f.memory=inst.memory_operand({roles.index('Rm')});")
            elif "Moffs" in roles or "Memory" in roles:
                text.append("f.memory=true;")
            bank = 0
            value = 0
            for i, (field, mask, tab) in enumerate(fields):
                if field in ("Memory", "Moffs"):
                    continue
                if field == "One":
                    text.append(
                        f"if inst.values[{value}]!=1 {{return Err(EncodeError::Operands);}}"
                    )
                    value += 1
                elif field == "Imm":
                    text.append(f"f.immediate(inst.values[{value}],form.imm)?;")
                    value += 1
                else:
                    reg = f"form.banks[{bank}]"
                    bank += 1
                    if field == "Fixed":
                        text.append(
                            f"if inst.registers[{i}]!={reg} {{return Err(EncodeError::Operands);}}"
                        )
                        continue
                    get = (
                        f"f.number(inst.registers[{i}],{reg},{mask + 1},bits)?"
                        if not tab
                        else f"REGISTERS_{tab}.iter().position(|&v|v==inst.registers[{i}] && v!=Register::INVALID).ok_or(EncodeError::Operands)? as u8"
                    )
                    dst = {"B": "b", "Rm": "b", "R": "r", "Op": "op"}[field]
                    write = f"f.{dst}={get};"
                    text.append(
                        f"if !f.memory {{ {write} }}" if field == "Rm" else write
                    )
            text.append("},")
        text.append('_=>unreachable!("invalid operand layout"), } Ok(f) }')
        return numbers | self.relative.emit(text, len(data))
