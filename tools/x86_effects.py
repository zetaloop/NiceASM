from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .x86_encoding import Encodings

if TYPE_CHECKING:
    from .x86 import Definition, Operand

type Parameter = str | int | tuple[int, str] | None
type Use = tuple[str, Parameter, str]
type Span = str | tuple[str, int]


@dataclass(frozen=True)
class Field:
    slot: int
    member: int
    count: int
    bank: str
    read: Span
    write: Span
    extension: str
    masking: str
    element: int


def operand_spans(
    d: Definition, n: int, op: Operand, packed: bool
) -> tuple[Span, Span]:
    declared: Span = ("Low", op.bits) if op.bits else "Whole"
    m = d.mnemonic
    low, high = ("Low", 64), ("High", 64)
    if packed:
        if m in {"MOVHPS", "MOVHPD", "MOVLHPS", "MOVLPS", "MOVLPD", "MOVHLPS"}:
            if n == 0:
                return (
                    (low, high) if m in {"MOVHPS", "MOVHPD", "MOVLHPS"} else (high, low)
                )
            return (high if m in {"MOVHPS", "MOVHPD", "MOVHLPS"} else low), declared
        if n > 0 and m in {"VMOVHLPS", "VMOVLHPS"}:
            return (high if m == "VMOVHLPS" else low), declared
        if n == 1 and m in {"VMOVHPS", "VMOVHPD", "VMOVLPS", "VMOVLPD"}:
            return (
                high if (len(d.operands) == 2) == (m in {"VMOVHPS", "VMOVHPD"}) else low
            ), declared
        if m in {
            "PUNPCKHBW",
            "PUNPCKHWD",
            "PUNPCKHDQ",
            "PUNPCKHQDQ",
            "UNPCKHPD",
            "UNPCKHPS",
        }:
            return "HighHalf", "Whole"
        if m in {
            "PUNPCKLBW",
            "PUNPCKLWD",
            "PUNPCKLDQ",
            "PUNPCKLQDQ",
            "UNPCKLPD",
            "UNPCKLPS",
        }:
            return "LowHalf", "Whole"
    m = m.removeprefix("V")
    if m in {
        "PINSRB",
        "PINSRW",
        "PINSRD",
        "PINSRQ",
        "PEXTRB",
        "PEXTRW",
        "PEXTRD",
        "PEXTRQ",
        "EXTRACTPS",
    }:
        lane = 32 if m == "EXTRACTPS" else {"B": 8, "W": 16, "D": 32, "Q": 64}[m[-1]]
        insert = m.startswith("PINSR")
        if not packed:
            return (("Low", lane) if insert else declared), declared
        assert d.operands[-1].kind == "Immediate"
        if not insert:
            return ("Lane", lane), declared
        if d.opcode.space == 0:
            return ("Outside", lane), ("Lane", lane)
        return (("Outside", lane) if n == 1 else declared), "Whole"
    return declared, declared


ACCESS = {
    "r": "Read",
    "w": "Write",
    "rw": "ReadWrite",
    "cr": "ConditionalRead",
    "cw": "ConditionalWrite",
    "rcw": "ReadConditionalWrite",
    "crw": "ConditionalReadWrite",
}

SAVE = {
    "FXSAVE": ("Fixed(3)", "Read"),
    "FXRSTOR": ("Fixed(3)", "Write"),
    "XSAVE": ("Xcr0", "ConditionalRead"),
    "XSAVEC": ("Xcr0", "ConditionalRead"),
    "XSAVEOPT": ("Xcr0", "ConditionalRead"),
    "XRSTOR": ("Xcr0", "ConditionalWrite"),
    "XSAVES": ("Xcr0OrXss", "ConditionalRead"),
    "XRSTORS": ("Xcr0OrXss", "ConditionalWrite"),
}


def saved_registers(name: str, mode: int):
    op = name.removesuffix("64")
    mask, action = SAVE[op]
    fixed = mask == "Fixed(3)"
    read = "Read" in action
    conditional = "ConditionalRead" if read else "ConditionalWrite"
    nv = 16 if mode == 2 else 8
    banks = (
        (0, "ST", 0, 8, None),
        (0, "MMX", 0, 8, None),
        (1, "XMM", 0, nv, None),
        (2, "YMM", 0, nv, (128, 256)),
        (3, "BND", 0, 4, None),
        (5, "K", 0, 8, None),
        (6, "ZMM", 0, nv, (256, 512)),
        (7, "ZMM", 16, 16 if mode == 2 else 0, None),
        (18, "TMM", 0, 8, None),
        (19, "R", 16, 16, None),
    )
    for bit, bank, start, count, bits in banks:
        if not fixed or bit <= 1:
            for j in range(start, start + count):
                yield (
                    (1 << bit, bank + str(j), bits),
                    conditional if bit == 1 else action,
                )
    wide = name != op
    for reg in (
        "X87CONTROL",
        "X87STATUS",
        "X87TAG",
        "X87OPCODE",
        "X87LASTIP",
        "X87LASTDP",
    ):
        bits = (
            (0, 32)
            if not wide and mode == 2 and read and reg in {"X87LASTIP", "X87LASTDP"}
            else None
        )
        yield (1, reg, bits), action
    if not wide:
        for reg in ("X87LASTCS", "X87LASTDS"):
            yield (1, reg, None), conditional
    yield (
        (6 if op in {"XSAVE", "XSAVEOPT", "XRSTOR"} else 2, "MXCSR", None),
        conditional,
    )
    if not fixed:
        for bit, reg in ((4, "BNDCFGU"), (4, "BNDSTATUS"), (17, "TILECONFIG")):
            yield (1 << bit, reg, None), action
        if mask == "Xcr0OrXss":
            for bit, reg in ((11, "IA32_U_CET"), (14, "UIF")):
                yield (1 << bit, reg, None), action


def select(rows: dict[tuple, int], axes: tuple[str, ...]) -> str:
    values = set(rows.values())
    if len(values) == 1:
        return str(values.pop())
    for i in range(len(axes)):
        small = {k[:i] + k[i + 1 :]: v for k, v in rows.items()}
        if all(small[k[:i] + k[i + 1 :]] == v for k, v in rows.items()):
            return select(small, axes[:i] + axes[i + 1 :])
    groups = defaultdict(dict)
    for (first, *rest), number in rows.items():
        groups[first][tuple(rest)] = number
    arms = defaultdict(list)
    for k, group in sorted(groups.items()):
        arms[select(group, axes[1:])].append(k)
    default = max(arms, key=lambda key: len(arms[key]))
    tests = "".join(
        f"{' | '.join(map(str, keys))} => {body},"
        for body, keys in arms.items()
        if body != default
    )
    return f"match {axes[0]} {{ {tests}_ => {default} }}"


def registers(
    agi: Any,
    enc: Encodings,
    variants: dict,
    specs: dict,
    codes: dict[str, Definition],
    names: list[str],
    widths: dict[str, list[int]],
    flags: dict[tuple[str, int], tuple[int, int, int] | None],
    output: Path,
) -> None:
    regs = {r.name: r for r in agi.regs_info}
    plans: dict[tuple[Use, ...], int] = {(): 0}
    choices: dict[str, dict[tuple, int]] = defaultdict(dict)
    masks = {}
    saved = {}
    fields: dict[Field, int] = {}
    saves = defaultdict(set)

    @cache
    def lookup(nt: str, mode: int, easz: int, eosz: int) -> str:
        env = dict(MODE=mode, EASZ=easz, EOSZ=eosz)
        matches = {
            o.bits.removeprefix("XED_REG_")
            for rule in agi.generator_dict[nt].parser_output.instructions
            if all(
                (env[bit.token] == bit.requirement) == (bit.test == "eq")
                for bit in rule.ipattern.bits
                if bit.is_operand_decider() and bit.token in env
            )
            for o in rule.operands
            if o.name == "OUTREG" and o.type == "reg" and o.bits != "XED_REG_INVALID"
        }
        (reg,) = matches
        return reg

    @cache
    def explicit(code: str, n: int, mode: int) -> tuple[Use, ...]:
        d = codes[code]
        op = d.operands[n]
        banks = {regs[x].rtype.upper() for x in op.registers}
        width = max(widths[x][mode] for x in op.registers)

        def sized(span: Span) -> Span:
            return (
                "Whole"
                if isinstance(span, tuple) and span[0] == "Low" and span[1] >= width
                else span
            )

        read, write = map(
            sized, operand_spans(d, n, op, banks <= {"MMX", "XMM", "YMM", "ZMM"})
        )
        if banks == {"MASK"}:
            write = "Whole"
        reads = op.access not in {"Write", "ConditionalWrite"}
        writes = op.access not in {"Read", "ConditionalRead"}
        merged = op.masking != "None"

        def widening(name: str) -> str:
            r = regs[name]
            bank = r.rtype.upper()
            enclosing = (
                r.max_enclosing_reg
                if mode == 2
                else (r.max_enclosing_reg_32 or r.max_enclosing_reg)
            )
            if name == enclosing:
                return "None"
            if (bank in {"XMM", "YMM", "ZMM"} and d.opcode.space != 0) or (
                mode == 2 and op.zero_upper and bank in {"GPR8", "GPR16", "GPR32"}
            ):
                return "Upper"
            return "Write" if mode == 2 and bank == "GPR32" else "None"

        (extension,) = {widening(x) for x in op.registers} if writes else {"None"}
        if (
            op.count == 1
            and not merged
            and (not reads or read == "Whole")
            and (not writes or write == "Whole")
        ):
            if extension == "None":
                return (("Operand", n, op.access),)
            if op.access in {"Write", "ReadWrite"}:
                source = (("Operand", n, "Read"),) if reads else ()
                return (*source, ("Enclosing", n, "Write"))
        bank = "INVALID"
        if op.count > 1:
            (name,) = banks
            bank = {"XMM": "XMM0", "YMM": "YMM0", "ZMM": "ZMM0", "MASK": "K0"}[name]
        pieces = []
        if reads or merged:
            pieces.append("Read")
        if writes:
            pieces.append("Write")
            if extension == "Upper" and (
                merged or op.access in {"ConditionalWrite", "ReadConditionalWrite"}
            ):
                pieces.append("Upper")
        uses = []
        for member in range(op.count):
            layout = Field(
                n,
                member,
                op.count,
                bank,
                read,
                write,
                extension,
                op.masking,
                op.element_bits if op.masking == "Element" else 0,
            )
            row = fields.setdefault(layout, len(fields))
            uses.extend(("Field", (row, piece), op.access) for piece in pieces)
        return tuple(uses)

    for p in enc.patterns:
        r = p.ii
        args = specs[r.inum]
        memory = any(o.name in {"MEM0", "AGEN"} for o in args)
        attrs = set(r.attributes or ())
        repeat = int(r.inum in enc.repeated)
        for (mode, eosz), code in variants[r.inum].items():
            for easz in sorted(
                set(p.constraints.get("EASZ", (1, 2, 3)))
                & ({2, 3} if mode == 2 else {1, 2})
            ):
                terms: dict[Use, None] = {}

                def add(
                    kind: str, action: str, param: Parameter = None, terms=terms
                ) -> None:
                    terms[kind, param, ACCESS.get(action, action)] = None

                d = codes[code]
                for n, (o, op) in enumerate(zip(args, d.operands, strict=True)):
                    if o.name in {"MEM0", "AGEN"}:
                        if (op.memory or op).access != "None":
                            add("Base", "r")
                            add("Index", "r")
                            if o.name != "AGEN":
                                add("Segment", "r", n)
                    elif o.name.startswith("REG") and op.access != "None":
                        terms.update(dict.fromkeys(explicit(code, n, mode)))
                for o in r.operands:
                    if o in args:
                        continue
                    nt = o.lookupfn_name
                    reg = o.bits.removeprefix("XED_REG_") if o.type == "reg" else ""
                    if nt in {"MASK1", "MASKNOT0"}:
                        add("Mask", o.rw)
                    elif o.name.startswith("SEG") and o.name[-1].isdigit():
                        if nt in {"FINAL_DSEG", "FINAL_DSEG1"}:
                            add("DataSegment", "r")
                        elif mode != 2:
                            if nt in {"FINAL_ESEG", "FINAL_ESEG1"}:
                                reg = "ES"
                            elif nt in {"FINAL_SSEG0", "FINAL_SSEG1"}:
                                reg = "SS"
                            if reg:
                                add("Reg", "r", reg)
                    elif o.internal and o.name != "INDEX":
                        continue
                    elif o.name.startswith(("REG", "BASE")) or o.name == "INDEX":
                        if reg in {
                            "STACKPUSH",
                            "STACKPOP",
                            "MSRS",
                            "FLAGS",
                            "EFLAGS",
                            "RFLAGS",
                        }:
                            continue
                        if nt == "rIP" and r.iclass == "RSM":
                            continue
                        if reg in {"X87PUSH", "X87POP", "X87POP2"}:
                            add("Reg", "rw", "X87STATUS")
                            add("Reg", "w", "X87TAG")
                        elif nt == "SrSP":
                            add("Stack", o.rw)
                        elif r.iclass == "LEAVE" and nt in {"ArBP", "OrSP"}:
                            add("Frame" if nt == "ArBP" else "Stack", o.rw)
                        elif nt == "A_GPR_R":
                            # The explicit register also supplies this implicit address.
                            continue
                        elif nt or reg:
                            if reg == "XCR0" and r.iclass in {"XGETBV", "XSETBV"}:
                                add("Reg", "r" if o.rw == "r" else "cw", "XCR0")
                            else:
                                value = reg or lookup(nt, mode, easz, eosz)
                                add("Reg", o.rw, value)
                if "MXCSR" in attrs and not any(t[1] == "MXCSR" for t in terms):
                    add("Mxcsr", "rcw")
                if "X87_CONTROL" in attrs and not any(
                    t[1] == "X87CONTROL" for t in terms
                ):
                    add("Reg", "r", "X87CONTROL")
                if r.iclass in {"EMMS", "FEMMS"} or any(
                    (o.lookupfn_name or "").startswith("MMX_") for o in args
                ):
                    add("Reg", "w", "X87TAG")
                if any(o.oc2 == "tv" for o in args) or r.iclass == "STTILECFG":
                    add("Reg", "r", "TILECONFIG")
                if r.iclass in {"TILERELEASE", "LDTILECFG"}:
                    add("Reg", "w", "TILECONFIG")
                if r.iclass == "SWAPGS":
                    add("Reg", "rw", "IA32_KERNEL_GS_BASE")
                if r.iclass == "UIRET":
                    add("Reg", "w", "UIF")
                # Intel SDM vol. 2, INT: the frame contains the interrupted CS and IP.
                interrupt = r.iclass in {"INT", "INT1", "INT3", "INTO"}
                if interrupt:
                    conditional = r.iclass == "INTO" or mode != 2
                    ip = next(
                        arg
                        for kind, arg, _ in terms
                        if kind == "Reg" and arg in {"IP", "EIP", "RIP"}
                    )
                    terms.pop(("Reg", ip, "Write"))
                    for kind, arg in (("Reg", ip), ("Reg", "CS"), ("Stack", None)):
                        if conditional:
                            add(kind, "cr", arg)
                            add(kind, "cw", arg)
                        else:
                            add(kind, "rw", arg)
                # CET transfer effects depend on privilege, enablement and the original relative displacement.
                if (
                    interrupt
                    or r.category in {"CALL", "RET", "SYSCALL"}
                    or r.iclass in {"UIRET", "ERETS", "ERETU"}
                ):
                    add("Reg", "cr", "SSP")
                    add("Reg", "cw", "SSP")
                elif r.category == "SYSRET" and r.iclass != "RSM":
                    add("Reg", "cw", "SSP")
                if r.iclass in {"SETSSBSY", "CLRSSBSY"}:
                    add("Reg", "w", "SSP")
                elif r.iclass in {"RSTORSSP", "SAVEPREVSSP"}:
                    for access in ("Read", "Write"):
                        terms.pop(("Reg", "SSP", access), None)
                    add("Reg", "rw", "SSP")
                if r.iclass in {"VZEROALL", "VZEROUPPER"}:
                    source = "Upper" if r.iclass == "VZEROUPPER" else "Reg"
                    for j in range(16 if mode == 2 else 8):
                        add(source, "w", f"{'XMM' if source == 'Upper' else 'ZMM'}{j}")
                if r.iclass in {"TILERELEASE", "LDTILECFG"}:
                    for j in range(8):
                        add("Reg", "w", f"TMM{j}")
                if r.iclass in {"FNSAVE", "FRSTOR", "FLDENV", "FNSTENV", "FNINIT"}:
                    env = {"FNSAVE": "rw", "FNSTENV": "r"}.get(r.iclass, "w")
                    for reg in (
                        "X87CONTROL",
                        "X87STATUS",
                        "X87TAG",
                        "X87OPCODE",
                        "X87LASTIP",
                        "X87LASTDP",
                        "X87LASTCS",
                        "X87LASTDS",
                    ):
                        # Environment stores save the old control word before masking exceptions.
                        for action in ACCESS.values():
                            terms.pop(("Reg", reg, action), None)
                        add(
                            "Reg",
                            "rw"
                            if r.iclass == "FNSTENV" and reg == "X87CONTROL"
                            else env,
                            reg,
                        )
                    if r.iclass in {"FNSAVE", "FRSTOR"}:
                        for j in range(8):
                            add("Reg", "r" if r.iclass == "FNSAVE" else "w", f"ST{j}")
                save = SAVE.get(r.iclass.removesuffix("64"))
                if save:
                    saves[save].add(d.mnemonic)
                    for item, action in saved_registers(r.iclass, mode):
                        terms.pop(("Reg", item[1], action), None)
                        add("Saved", action, saved.setdefault(item, len(saved)))
                if "REP" in attrs and repeat:
                    # With zero iterations the base registers and data operands are untouched.
                    for j in (0, 1):
                        base = next(
                            (o for o in r.operands if o.name == f"BASE{j}"), None
                        )
                        if base is not None and base.lookupfn_name in {"ArDI", "ArSI"}:
                            value = lookup(base.lookupfn_name, mode, easz, eosz)
                            terms.pop(("Reg", value, "ReadConditionalWrite"), None)
                            add("Reg", "cr", value)
                            add("Reg", "cw", value)
                status = flags[code, mode]
                if status is None:
                    for action in ("r", "w", "cw"):
                        add("Flags", action)
                else:
                    for mask, action in zip(status, ("r", "w", "cw"), strict=True):
                        if mask:
                            add("Status", action, masks.setdefault(mask, len(masks)))
                expanded = []
                for kind, arg, act in terms:
                    vector = (
                        kind == "Reg"
                        and regs[arg].rtype.upper() in {"XMM", "YMM"}
                        and d.opcode.space != 0
                    )
                    if (
                        kind == "Reg"
                        and act not in {"Read", "ConditionalRead"}
                        and (
                            vector or (mode == 2 and regs[arg].rtype.upper() == "GPR32")
                        )
                    ):
                        if act in {
                            "ReadWrite",
                            "ReadConditionalWrite",
                            "ConditionalReadWrite",
                        }:
                            expanded.append(
                                (
                                    kind,
                                    arg,
                                    "ConditionalRead"
                                    if act == "ConditionalReadWrite"
                                    else "Read",
                                )
                            )
                        conditional = act in {
                            "ReadConditionalWrite",
                            "ConditionalWrite",
                        }
                        if vector and conditional:
                            expanded.extend(
                                (
                                    (kind, arg, "ConditionalWrite"),
                                    ("Upper", arg, "Write"),
                                )
                            )
                        else:
                            expanded.append(
                                (
                                    kind,
                                    regs[arg].max_enclosing_reg,
                                    "ConditionalWrite" if conditional else "Write",
                                )
                            )
                    else:
                        expanded.append((kind, arg, act))
                key = (mode, easz, int(memory), repeat)
                number = plans.setdefault(tuple(expanded), len(plans))
                if choices[code].setdefault(key, number) != number:
                    raise ValueError(f"Conflicting register roles: {code} {key}")
    rules = {}
    ids = []
    for name in names:
        rows = choices.get(name)
        if not rows:
            ids.append(0)
        elif len(set(rows.values())) == 1:
            ids.append(next(iter(rows.values())))
        else:
            slot = next(
                (n for n, op in enumerate(codes[name].operands) if op.memory), 0
            )
            axes = (
                "e.mode.code as u8",
                "e.address_size() as u8 + 1",
                f"u8::from(e.instruction.memory_operand({slot}))",
                "u8::from(e.instruction.repeat_prefix()!=0)",
            )
            expr = select(rows, axes)
            ids.append(rules.setdefault(expr, len(plans) + len(rules)))
    flat = [v for plan in plans for v in plan]
    spans = []
    start = 0
    for plan in plans:
        spans.append(f"({start},{len(plan)})")
        start += len(plan)

    def term(u: Use) -> str:
        kind, arg, act = u
        match arg:
            case (row, piece):
                src = f"{kind}({row},Piece::{piece})"
            case str():
                src = f"{kind}(R::{arg})"
            case int():
                src = f"{kind}({arg})"
            case _:
                src = kind
        return f"({src},A::{act})"

    def span(value: Span) -> str:
        return (
            f"Span::{value}"
            if isinstance(value, str)
            else f"Span::{value[0]}({value[1]})"
        )

    layouts = [
        f"FieldLayout{{slot:{f.slot},member:{f.member},count:{f.count},bank:R::{f.bank},read:{span(f.read)},write:{span(f.write)},extension:Extension::{f.extension},masking:Masking::{f.masking},element:{f.element}}}"
        for f in fields
    ]
    components = [
        f"SavedRegister{{register:R::{reg},components:{mask},bits:{'None' if bits is None else f'Some({bits[0]}..{bits[1]})'}}}"
        for mask, reg, bits in saved
    ]
    save_arms = "".join(
        f"{'|'.join('Mnemonic::' + n for n in sorted(group))}=>Some((ComponentMask::{mask},A::{a})),"
        for (mask, a), group in saves.items()
    )
    output.write_text(
        "use crate::x86::{Access as A,ComponentMask,Effects,Mnemonic,Register as R,effects::{Extension,FieldLayout,Masking,Piece,SavedRegister,Span,Source::{self,*}}};\n"
        f"pub(crate) static FIELDS:[FieldLayout;{len(fields)}]=[{','.join(layouts)}];\n"
        f"pub(crate) static MASKS:[u32;{len(masks)}]=[{','.join(map(str, masks))}];\n"
        f"pub(crate) static SAVED:[SavedRegister;{len(saved)}]=[{','.join(components)}];\n"
        f"pub(crate) fn saved(m:Mnemonic)->Option<(ComponentMask,A)>{{match m {{{save_arms}_=>None}}}}\n"
        f"static USES:[(Source,A);{len(flat)}]=[{','.join(map(term, flat))}];\n"
        f"static SPANS:[(u16,u8);{len(plans)}]=[{','.join(spans)}];\n"
        f"static RULES:[u16;{len(ids)}]={ids};\n"
        "pub(crate) fn registers(e: Effects<'_>)-> &'static [(Source,A)] {"
        "let id=match RULES[e.instruction.code().0 as usize]{"
        + "".join(f"{v}=>{expr}," for expr, v in rules.items())
        + "v=>usize::from(v)};let(s,n)=SPANS[id];&USES[usize::from(s)..usize::from(s)+usize::from(n)]}"
    )
