from collections import defaultdict
from itertools import product
from typing import TYPE_CHECKING, Any, NamedTuple

from .encoding import select, spelling_rules
from .relative import RelativeForms

if TYPE_CHECKING:
    from .forms import Definition


def absolute_forms(codes: dict[str, Definition]) -> list[str]:
    # A direct offset uses the accumulator selected by the transfer width.
    moffs = {
        (code.mnemonic, i, op.bits): name
        for name, code in codes.items()
        if code.fmt_flags & 8
        for i, op in enumerate(code.operands)
        if op.kind == "Memory"
    }
    lines = [
        '#[cfg(feature="alloc")] impl Code { pub(super) fn moffs(self)->Option<Code>{match self {'
    ]
    for name, code in codes.items():
        for i, op in enumerate(code.operands):
            if op.memory and (wide := moffs.get((code.mnemonic, i, op.memory.bits))):
                fixed = codes[wide].operands[1 - i].registers
                if fixed and fixed <= code.operands[1 - i].registers:
                    lines.append(f"Self::{name}=>Some(Self::{wide}),")
    lines.append("_=>None}}}")
    return lines


class Operand(NamedTuple):
    field: str
    bank: str
    mask: int
    mapping: int


class Encoding(NamedTuple):
    operands: tuple[Operand, ...]
    immediate: int
    second: bool
    group: int
    modrm: bool
    lock: bool
    no_rip: bool
    notrack: bool


BANK_FIELDS = {"R", "B", "Rm", "MemB", "Op", "OpNonZero", "Fixed"}


class Emitter:
    def __init__(
        self,
        banks: dict[tuple[str, ...], int],
        repeats: dict[str, int],
        repeated: set[int],
        options: dict[str, str],
    ) -> None:
        self.banks = banks
        self.repeats = repeats
        self.repeated = repeated
        self.options = options
        self.constraints = {
            "REG",
            "RM",
            "SRM",
            "MOD",
            "MODE",
            "LOCK",
            "REX2",
            "REXB",
            "REXB4",
            "REXW",
            "OSZ",
            "ASZ",
            "EASZ",
            "REP",
            *options,
        }
        self.relative = RelativeForms()
        self.forms: dict[str, dict[int, Encoding]] = defaultdict(dict)
        self.entries: dict[str, dict[int, list[tuple]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.easz: dict[str, dict[bool, set[tuple[int, int]]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self.rex2: dict[str, dict[bool, set[bool]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self.zero_op_excluded: set[str] = set()
        self.unused: dict[tuple[str, int], int] = {}

    def add(
        self,
        p: Any,
        form: Any,
        mode: int,
        osz: int,
        w: int,
        easz: int,
        asz: int,
        rex: int,
    ) -> None:
        if any(s.field == "Branch" for s in form.slots):
            self.relative.add(p, form, mode, osz, w, asz, rex)
            return
        # REX2.M0 selects the primary or 0F map without an escape byte.
        if rex == 2 and p.map_info.map_id > 1:
            return
        pred = p.constraints
        if pred.keys() - self.constraints:
            raise ValueError(f"Unmodelled constraint on {form.code}: {pred.keys()}")
        if "SRM" in pred and 0 not in pred["SRM"]:
            self.zero_op_excluded.add(form.code)
        slots = []
        for field, bank, mask, table, addr_size in form.slots:
            if addr_size:
                field = "Addr" + field
                bank = "INVALID"
            elif table:
                values = next(row for row, i in self.banks.items() if i == table)
                if values[0] == "AL":
                    bank, table = "AL", 0
            slots.append(Operand(field, bank, mask, table))
        roles = {s.field for s in slots}
        if {"B", "Memory"} <= roles:
            slots = [s._replace(field="MemB") if s.field == "B" else s for s in slots]
            roles = {s.field for s in slots}
        has_r = bool(roles & {"R", "AddrR"})
        has_rm = bool(roles & {"B", "Rm", "MemB", "AddrB", "Memory"})
        modrm = p.has_modrm != "XED_ILD_HASMODRM_FALSE"
        if modrm:
            unused = (0 if has_r or "REG" in pred else 0x38) | (
                0 if has_rm or "RM" in pred else 7
            )
            if p.has_modrm == "XED_ILD_HASMODRM_IGNORE_MOD" and "MOD" not in pred:
                unused |= 0xC0
        else:
            # Without ModRM only opcode registers and opcode selection can consume REX.B.
            unused = 0x44 if "Op" in roles or {"REXB", "REXB4"} & pred.keys() else 0x55
        self.unused[form.code, mode] = self.unused.get((form.code, mode), 0xFF) & unused
        reg = 0 if has_r else next(iter(pred.get("REG", (0,))))
        rm = 0 if has_rm else next(iter(pred.get("RM", (0,))))
        if (not has_r and len(pred.get("REG", (0,))) != 1) or (
            not has_rm and len(pred.get("RM", (0,))) != 1
        ):
            raise ValueError(f"Ambiguous fixed ModRM field on {form.code}: {pred}")
        imm = abs(form.tail.immediate)
        if "Far" in roles:
            imm += form.tail.displacement
        elif "Absolute" in roles:
            imm = form.tail.displacement
        desc = Encoding(
            tuple(slots),
            imm,
            form.tail.second,
            reg << 3 | rm,
            modrm,
            form.prefix.lock,
            form.prefix.no_rip,
            form.prefix.notrack,
        )
        if self.forms[form.code].setdefault(mode, desc) != desc:
            raise ValueError(f"Conflicting encoding fields on {form.code}")
        mem_vals = (
            [False]
            if "MOD" not in pred
            else ([False] if 3 in pred["MOD"] else [])
            + ([True] if set(pred["MOD"]) & {0, 1, 2} else [])
        )
        for mem in mem_vals:
            self.easz[form.code][mem].add((mode, easz))
            if mode == 2:
                self.rex2[form.code][mem].add(rex == 2)
        if p.ii.inum in self.repeated or ("LOCK" in pred and 0 not in pred["LOCK"]):
            return
        opts = {k: tuple(sorted(pred[k])) for k in pred if k in self.options}
        reg_vals = tuple(sorted(pred.get("REG", range(8)))) if has_r else (0,)
        rm_vals = tuple(sorted(pred.get("RM", range(8)))) if has_rm else (0,)
        rkind = self.repeats.get(form.code, 0)
        for mem in mem_vals:
            phys = {
                osz | w << 1 | rep << 2
                for rep in pred.get("REP", (0, 2, 3))
                if not (
                    (rkind == 3 and rep == 2)
                    or (rkind == 5 and mem and rep in (2, 3))
                    or (rkind == 6 and mem and rep == 3)
                )
            }
            if phys:
                self.entries[form.code][mode].append(
                    (mem, rex == 2, reg_vals, rm_vals if not mem else (0,), opts, phys)
                )

    def addr_mode(self, code: str) -> int:
        by_mem = self.easz[code]
        expected_reg = {
            e for m, _ in by_mem.get(False, ()) for e in ({2, 3} if m == 2 else {1, 2})
        }
        expected_mem = {
            e for m, _ in by_mem.get(True, ()) for e in ({2, 3} if m == 2 else {1, 2})
        }
        allowed_reg = {e for _, e in by_mem.get(False, ())}
        allowed_mem = {e for _, e in by_mem.get(True, ())}
        if allowed_reg == expected_reg and allowed_mem == expected_mem:
            return 0
        if expected_reg - allowed_reg == {2} and not expected_mem:
            return 3
        if expected_reg - allowed_reg == {3} and not expected_mem:
            return 4
        if allowed_reg == expected_reg and expected_mem - allowed_mem == {1}:
            return 2
        if (expected_reg | expected_mem) - (allowed_reg | allowed_mem) == {1}:
            return 1
        raise ValueError(f"Unmodelled address size constraint on {code}")

    def emit(self, text: list[str]) -> tuple[dict[str, int], dict[str, int]]:
        numbers = {}
        shapes = {}
        sizes = {}
        data = []
        encodings = {}
        spellings = {}
        codes = sorted(self.forms)
        bank_count = max(
            sum(s.field in BANK_FIELDS for s in form.operands)
            for c in codes
            for form in self.forms[c].values()
        )
        for code in codes:
            modes = self.forms[code]
            form = modes.get(2, next(iter(modes.values())))
            norm = tuple(s._replace(mask=min(7, s.mask)) for s in form.operands)
            if any(
                f._replace(
                    operands=tuple(s._replace(mask=min(7, s.mask)) for s in f.operands)
                )
                != form._replace(operands=norm)
                for f in modes.values()
            ):
                raise ValueError(f"Mode-dependent operand fields on {code}")
            operands = form.operands
            if code in self.zero_op_excluded:
                operands = tuple(
                    s._replace(field="OpNonZero") if s.field == "Op" else s
                    for s in operands
                )
            roles = {s.field for s in operands}
            has_r = bool(roles & {"R", "AddrR"})
            has_rm = bool(roles & {"B", "Rm", "MemB", "AddrB"})
            used_opts = sorted(
                {
                    k
                    for rows in self.entries[code].values()
                    for *_, opts, _ in rows
                    for k in opts
                }
            )
            physical = []
            spelling = {}
            for mode in range(3):
                rows = self.entries[code].get(mode)
                if not rows:
                    physical.append(0)
                    continue
                buckets: dict[tuple, set[int]] = defaultdict(set)
                for mem, r2, reg_vals, rm_vals, opts, phys in rows:
                    domains = [opts.get(k, (0, 1)) for k in used_opts]
                    for rg in reg_vals:
                        for rmg in rm_vals:
                            for ot in product(*domains):
                                buckets[mem, r2, rg, rmg, ot].update(phys)
                shared = set.intersection(*buckets.values())
                choices: dict[tuple, tuple[int, int]] = {
                    (int(mem), int(r2), rg, rm, *ot): (
                        sum(1 << v for v in values),
                        self.unused[code, mode],
                    )
                    for (mem, r2, rg, rm, ot), values in buckets.items()
                }
                spelling[mode,] = select(
                    choices,
                    (
                        "memory as u8",
                        "rex2 as u8",
                        "(mr>>3)&7",
                        "mr&7",
                        *(f"options.{self.options[k]} as u8" for k in used_opts),
                    ),
                )
                if not shared:
                    raise ValueError(f"No shared prefix on {code} in mode {mode}")
                for mem, r2, _, _, ot in {
                    (m, r2, 0, 0, ot) for (m, r2, _, _, ot) in buckets
                }:
                    for rg in range(8) if has_r else (0,):
                        for rmg in range(8) if (has_rm and not mem) else (0,):
                            if not (
                                buckets.get((mem, r2, rg, rmg, ot), set()) & shared
                            ):
                                raise ValueError(
                                    f"Incomplete register domain on {code}"
                                )
                physical.append(
                    min(
                        shared,
                        key=lambda p: ((p & 3).bit_count() + bool(p >> 2), p),
                    )
                )
            size = sizes.setdefault(tuple(physical), len(sizes))
            spellings[code] = select(spelling, ("bits as u8",))
            rex_sets = list(self.rex2[code].values())
            rex = rex_sets[0] if rex_sets else set()
            if any(s != rex for s in rex_sets):
                raise ValueError(f"REX2 availability depends on r/m: {code}")
            regs = [s.bank for s in operands if s.field in BANK_FIELDS]
            regs += ["INVALID"] * (bank_count - len(regs))
            fields = tuple((s.field, s.mask, s.mapping) for s in operands)
            shape = shapes.setdefault(fields, len(shapes))
            address = self.addr_mode(code)
            extra = self.repeats.get(code, 0) | address << 3
            # A plain ModRM pair only needs the position of the reg field and REX.W.
            if (
                form.modrm
                and len(operands) == 2
                and roles in ({"R", "Rm"}, {"R", "B"})
                and all(
                    not o.mapping and o.bank != "AL" and o.mask == 31 for o in operands
                )
                and physical[2] in {0, 2}
                and address == 0
                and rex != {True}
            ):
                extra |= 64 if operands[0].field == "R" else 128
            flags = (
                int(form.modrm)
                | int(form.lock) << 1
                | int(True in rex) << 2
                | int("Moffs" in roles) << 3
                | int(rex == {True}) << 4
                | int(form.second) << 5
                | int(form.no_rip) << 6
                | int(form.notrack) << 7
            )
            key = tuple(regs), shape, size, form.immediate, form.group, extra, flags
            if key not in encodings:
                encodings[key] = len(data) + 1
                data.append(
                    f"Encoding {{ banks: [{','.join('Register::' + r for r in regs)}], shape:{shape}, size:{size}, imm:{form.immediate}, group:{form.group}, extra:{extra}, flags:{flags} }}"
                )
            numbers[code] = encodings[key]
        text.extend(
            [
                "use crate::x86::{Bitness,EncodeError};",
                "use crate::x86::encoder::legacy::{Encoding,Fields};",
                f"pub(crate) const BANK_COUNT:usize={bank_count};",
                f"pub(crate) static ENCODINGS:[Encoding;{len(data)}]=[{','.join(data)}];",
                f"pub(crate) static SIZES:[[u8;3];{len(sizes)}]={[list(s) for s in sizes]};",
                "pub(crate) const fn fields(form:&Encoding,bits:Bitness,inst:&Instruction,f:&mut Fields)->Result<(),EncodeError>{",
                "match form.shape {",
            ]
        )
        for fields, index in shapes.items():
            text.append(f"{index}=>{{")
            roles = [field for field, _, _ in fields]
            if "Rm" in roles:
                text.append(f"f.memory=inst.memory_operand({roles.index('Rm')});")
            elif "Moffs" in roles or "Memory" in roles:
                text.append("f.memory=true;")
            if "MemB" in roles:
                text.append("f.mem_b=true;")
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
                    text.append(f"f.imm=pass!(inst.encoded_literal(bits,{value}));")
                    value += 1
                elif field == "Imm2":
                    text.append(
                        f"f.imm2=pass!(inst.encoded_literal(bits,{value})) as u8;"
                    )
                    value += 1
                elif field == "Far":
                    text.append(f"pass!(f.far(inst.values[{value}],form.imm));")
                    value += 1
                elif field == "Absolute":
                    text.append(f"f.imm=inst.values[{value}];")
                    value += 1
                elif field == "AddrFixed":
                    text.append(f"pass!(f.addr_fixed(inst.registers[{i}]));")
                elif field in ("AddrR", "AddrB"):
                    dst = "r" if field == "AddrR" else "b"
                    text.append(
                        f"f.{dst}=pass!(f.addr_number(inst.registers[{i}],bits));"
                    )
                else:
                    reg = f"form.banks[{bank}]"
                    bank += 1
                    if field == "Fixed":
                        text.append(
                            f"if inst.registers[{i}].0!={reg}.0 {{return Err(EncodeError::Operands);}}"
                        )
                        continue
                    get = (
                        f"f.number(inst.registers[{i}],{reg},{mask + 1},bits)"
                        if not tab
                        else f"Fields::mapped(inst.registers[{i}],&REGISTERS_{tab},bits)"
                    )
                    dst = {
                        "B": "b",
                        "Rm": "b",
                        "MemB": "b",
                        "R": "r",
                        "Op": "op",
                        "OpNonZero": "op",
                    }[field]
                    write = f"f.{dst}=pass!({get});"
                    if field == "OpNonZero":
                        write += "if f.op==0 {return Err(EncodeError::Operands);}"
                    text.append(
                        f"if !f.memory {{ {write} }}" if field == "Rm" else write
                    )
            text.append("},")
        text.append("_=>unreachable!(), } Ok(()) }")
        body, ids = spelling_rules(spellings)
        text.append(
            "pub(crate) fn spelling(code:Code,bits:Bitness,memory:bool,rex2:bool,mr:u8,options:&crate::x86::DecoderOptions)->(u16,u8){"
            + body
            + "}"
        )
        return numbers | self.relative.emit(text, len(data)), ids
