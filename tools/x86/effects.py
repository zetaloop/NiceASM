import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import leaves
from .encoding import Encodings, Rule, Switch, select

if TYPE_CHECKING:
    from .forms import Definition, Operand

type Parameter = str | int | tuple[int, str] | tuple[str, int, int] | None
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
    merging: bool


def operand_spans(
    d: Definition, n: int, op: Operand, packed_width: int
) -> tuple[Span, Span]:
    declared: Span = ("Low", op.bits) if op.bits else "Whole"
    m = d.mnemonic
    low, high = ("Low", 64), ("High", 64)
    if n == 1 and m in {"VPBROADCASTMB2Q", "VPBROADCASTMW2D"}:
        return ("Low", 8 if m.endswith("2Q") else 16), declared
    if n == 1 and m in {"VEXTRACTF128", "VEXTRACTI128"}:
        return ("Lane", 128), declared
    if packed_width:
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
        if not packed_width:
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


def mask_width(p: Any, d: Definition) -> int:
    r = p.ii
    attrs = r.attributes
    if "SIMD_SCALAR" in attrs:
        return 1
    dest = d.operands[0]
    if "VL" in p.constraints:
        (length,) = p.constraints["VL"]
        vl = 128 << length
    else:
        vl = max(o.bits for o in d.operands)
    if "GATHER" in attrs or "SCATTER" in attrs:
        data = next(o for o in d.operands if o.kind == "Memory")
        return vl // max(data.bits, 32 if "DWORD_INDICES" in attrs else 64)
    source = next(o for o in reversed(d.operands) if o.kind != "Immediate")
    if dest.element_bits == 1:
        return vl // source.element_bits
    # Single-result conversions follow the wider element; concatenation fills the destination.
    if r.category in {"CONVERT", "DATAXFER"} and not r.iclass.startswith(
        ("VCVT2", "VCVTNE2")
    ):
        return vl // max(dest.element_bits, source.element_bits)
    return dest.bits // dest.element_bits


def element_inputs(record: Any, d: Definition) -> int | None:
    """Bits supplied by each factor in one result element, in result order."""
    dest = d.operands[0]
    if dest.element_bits == 1 and record.iclass.startswith(
        ("VCMP", "VPCMP", "VPTEST", "VFPCLASS")
    ):
        return d.operands[1].element_bits
    if dest.masking != "Packed" or not dest.registers:
        return None
    if record.category == "IFMA":
        return 52
    if record.iclass in {"VPMULDQ", "VPMULUDQ"}:
        return 32
    if (
        record.iclass == "VBITREV"
        or "MULTISOURCE4" in record.attributes
        or record.category
        in {
            "VFMA",
            "FP16",
            "LOGICAL",
            "LOGICAL_FP",
            "AVX512_BITALG",
        }
    ):
        return dest.element_bits
    if re.fullmatch(
        r"V(ADD|DIV|EXP2|FIXUPIMM|GETEXP|GETMANT|MAX|MIN|MINMAX|MUL|RANGE|RCP(14|28)?|REDUCE|RNDSCALE|RSQRT(14|28)?|SCALEF|SQRT|SUB)(P[HSD]|BF16)"
        r"|VP(ABS|ADD(US|S)?|AVG|LZCNT|M(AX|IN)[SU]|MUL(H|HU|HRS|L)|OPCNT|SUB(US|S)?)[BWDQ]"
        r"|VDP(BF16|PH)PS|VPDP[BW][SU][SU]DS?|VPMADD(UBSW|WD)|VGF2P8MULB",
        record.iclass,
    ):
        return dest.element_bits
    return None


def scalar_inputs(d: Definition) -> tuple[int, int, int, int, int]:
    """Low arithmetic inputs and the unconditional high source in 16-bit units."""
    dest, _, source = d.operands[:3]
    assert dest.element_bits in {16, 32, 64} and source.element_bits in {16, 32, 64}, (
        d.mnemonic
    )
    low = (1 << (dest.element_bits // 16)) - 1
    operand = (1 << (source.element_bits // 16)) - 1
    unary = d.mnemonic.startswith(
        ("VCVT", "VGET", "VMOV", "VRCP", "VREDUCE", "VRNDSCALE", "VRSQRT", "VSQRT")
    )
    accumulator = d.operands[1].count > 1 or re.search(
        r"(132|213|231)S[HSD]$", d.mnemonic
    )
    upper = 0 if accumulator else 1
    return (
        low if dest.access == "ReadWrite" else 0,
        0 if unary else low,
        operand,
        upper,
        low,
    )


def conversion(d: Definition) -> str:
    name = d.mnemonic
    dest, source = d.operands[:2]
    out = dest.element_bits
    if name.endswith(("2IBS", "2IUBS")):
        # In-place byte conversions preserve a whole word or dword when masked off.
        out = source.element_bits
    if name == "VUNPACKB":
        kind = "Unpack"
    elif name.startswith("VEXTRACT"):
        kind = "Extract"
    elif name.startswith("VCVTBIAS"):
        # FP16 to HF8 shifts the bias byte right once. BF16 uses the entire byte.
        if name.startswith("VCVTBIASPS"):
            kind = f"Bias(0,{21 if '2BF8' in name else 20})"
        elif name.startswith("VCVTBIASPH2HF8"):
            kind = "Bias(1,7)"
        else:
            kind = "Bias(0,8)"
    else:
        width = out if name[:-2] == "VPMOV" else source.element_bits
        if "2UF8" in name:
            width -= 1  # E5M3 ignores the BF16 sign bit.
        kind = "Pair" if name.startswith(("VCVT2", "VCVTNE2")) else "Single"
        kind = f"{kind}({width})"
    return f"{source.element_bits},{out},Conversion::{kind}"


def shuffle(d: Definition) -> str | None:
    name = d.mnemonic.removeprefix("V")
    if not d.operands:
        return None
    dest = d.operands[0]
    unit = dest.element_bits
    # Legacy packed operands can describe the storage container rather than a lane.
    if name.startswith(("BROADCAST", "PBROADCAST")) and not name.startswith(
        "PBROADCASTM"
    ):
        kind = f"Broadcast({name.partition('X')[2] or 1})"
    elif name == "INSERTPS":
        kind = "InsertScalar"
    elif name.startswith(("INSERTF", "INSERTI")):
        kind = f"Insert({d.operands[2].bits // unit})"
    elif interleave := re.fullmatch(r"P?UNPCK([HL])(BW|WD|DQ|QDQ|PS|PD)", name):
        unit = {"BW": 8, "WD": 16, "DQ": 32, "QDQ": 64, "PS": 32, "PD": 64}[
            interleave[2]
        ]
        kind = f"Interleave{{high:{str(interleave[1] == 'H').lower()},whole:false}}"
    elif name.startswith("PINTERLEAVE"):
        kind = f"Interleave{{high:{str(name[-2] == 'H').lower()},whole:true}}"
    elif name.startswith("PACK"):
        unit = 8 if name.endswith("B") else 16
        kind = "Pack"
    elif name.startswith(("SHUFI", "SHUFF")):
        kind = "Blocks"
    elif name.startswith("GF2P8AFFINE"):
        kind = "Affine"
    elif name.startswith("PCONFLICT"):
        kind = "Conflict"
    elif name in {"PMULTISHIFTQB", "PSHUFBITQMB"}:
        return f"BitSelect({8 if name == 'PMULTISHIFTQB' else 1})"
    elif d.operands[-1].kind != "Immediate":
        return None
    elif name in {"ALIGND", "ALIGNQ"}:
        kind = "Align"
    elif name in {"SHUFPD", "SHUFPS"}:
        kind = "Blend"
    elif name in {"PERMILPS", "PERMQ", "PERMPD", "PSHUFD", "PSHUFW"}:
        kind = "Select(4)"
    elif name == "PERMILPD":
        kind = "Select(2)"
    elif name in {"PSHUFHW", "PSHUFLW"}:
        unit = 16
        kind = f"Words({str(name == 'PSHUFHW').lower()})"
    elif name == "PALIGNR":
        unit, kind = 8, "AlignBytes"
    elif name in {"MPSADBW", "DBPSADBW"}:
        unit, kind = 16, "Sad" if name == "MPSADBW" else "DoubleSad"
    elif name in {"PBLENDW", "PBLENDD", "BLENDPS", "BLENDPD"}:
        unit = {"PBLENDW": 16, "PBLENDD": 32, "BLENDPS": 32, "BLENDPD": 64}[name]
        kind = "Pick"
    elif name in {"PERM2F128", "PERM2I128"}:
        unit, kind = 128, "Halves"
    else:
        return None
    assert unit and dest.bits % unit == 0, name
    return f"Shuffle({unit},{int(dest.access == 'Write')},Shuffle::{kind})"


def shadow_path(record: Any, mode: int, eosz: int) -> tuple[str, ...]:
    if any(o.name == "RELBR" for o in record.operands):
        return ("Shadow", f"NonzeroRelative({64 if mode == 2 else 8 << eosz})")
    return ("Shadow",)


def snp_bits(op: str, reg: str, width: int) -> tuple[int, int] | None:
    # AMD APM Vol. 3, page addresses, VMPL and page controls.
    if reg in {"AX", "EAX", "RAX"}:
        return {"PSMASH": 21, "RMPOPT": 30}.get(op, 12), width
    if op == "PVALIDATE":
        return 0, 1
    if op == "RMPADJUST":
        return 0, 1 if reg == "RCX" else 18
    if op == "RMPQUERY" and reg == "RDX":
        return 8, 64
    return None


def entry_checks(enc: Encodings, variants: dict) -> dict[str, str]:
    checks = {}
    for p in enc.patterns:
        op = p.ii.iclass
        if op in {
            "RDSSPD",
            "RDSSPQ",
            "SAVEPREVSSP",
            "RSTORSSP",
            "INCSSPD",
            "INCSSPQ",
            "WRSSD",
            "WRSSQ",
        }:
            tests = ("Shadow",)
        elif op in {"SETSSBSY", "CLRSSBSY"}:
            tests = ("Fred(false)", "SupervisorShadow", "Kernel")
        elif op in {"ERETS", "ERETU"}:
            tests = ("Fred(true)", "Kernel")
        elif op in {"SYSRET", "SYSRET64", "SYSRET_AMD", "SYSEXIT"}:
            tests = ("Fred(false)", "Kernel", "RealSegments(false)")
        elif op == "SYSCALL_AMD":
            tests = ("Fred(false)",)
        elif op == "SYSENTER":
            tests = ("Descriptors",)
        elif p.ii.extension == "AMD_INVLPGB":
            tests = ("RealSegments(false)", "Kernel")
        elif p.ii.extension == "SNP" or op in {
            "WRUSSD",
            "WRUSSQ",
            "ENCLS",
            "ENCLV",
            "PCONFIG",
            "SEAMOPS",
            "RDMSR",
            "RDMSRLIST",
            "WRMSR",
            "WRMSRNS",
            "WRMSRLIST",
            "XSETBV",
            "XSAVES",
            "XSAVES64",
            "XRSTORS",
            "XRSTORS64",
        }:
            tests = ("Kernel",)
        else:
            continue
        for code in variants[p.ii.inum].values():
            checks[code] = "&[" + ",".join("W::" + t for t in tests) + "]"
    return checks


def effect_ids(
    names: list[str], count: int, cases: dict, axes, checks: dict[str, str]
) -> tuple[list[int], dict[str, int]]:
    ids = []
    selectors = {}
    for name in names:
        rows = cases.get(name)
        expr = str(select(rows, axes(name))) if rows else "0"
        if expr != "0" and name in checks:
            expr = f"if e.permitted({checks[name]})==Some(false){{0}}else{{{expr}}}"
        ids.append(
            int(expr)
            if expr.isdecimal()
            else selectors.setdefault(expr, count + len(selectors))
        )
    return ids, selectors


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


def registers(
    agi: Any,
    enc: Encodings,
    variants: dict,
    specs: dict,
    codes: dict[str, Definition],
    names: list[str],
    widths: dict[str, list[int]],
    flags: dict[tuple[str, int], tuple[int, int, int] | None],
    selections: dict[tuple[int, int, int], tuple[str, int | None]],
    checks: dict[str, str],
    output: Path,
) -> None:
    regs = {r.name: r for r in agi.regs_info}
    plans: dict[tuple[Use, ...], int] = {(): 0}
    choices: dict[str, dict[tuple, int]] = defaultdict(dict)
    unmasked: dict[int, tuple[Use, ...]] = {}
    masks = {}
    opmasks = set()
    lane_counts = {}
    saved = {}
    fields: dict[Field, int] = {}
    guards = {}
    extents = {}
    sources = {}
    moves = {}
    permutations = defaultdict(set)
    elements = {}
    vectors = {}
    shifts = defaultdict(set)
    scalars = defaultdict(set)
    scalar_ops = {
        d.mnemonic
        for d in codes.values()
        if len(d.operands) >= 3 and d.operands[0].masking == "Element"
    }
    bounds_init: Use = ("Bounds", None, "Write")

    def bind(kind: str, param: Parameter, tests: tuple[str, ...]) -> int:
        return guards.setdefault((kind, param, tests), len(guards))

    def guarded(reg: str, *tests: str) -> int:
        return bind("Stack", None, tests) if reg == "Stack" else bind("Reg", reg, tests)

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
    def explicit(code: str, n: int, mode: int, memory: bool = False) -> tuple[Use, ...]:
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

        packed = width if banks <= {"MMX", "XMM", "YMM", "ZMM"} else 0
        read, write = map(sized, operand_spans(d, n, op, packed))
        if not memory and d.mnemonic in {"BT", "BTC", "BTR", "BTS"}:
            if n == 1:
                read = ("Low", width.bit_length() - 1)
            elif d.mnemonic == "BT":
                if d.operands[1].kind == "Register":
                    return (("TestBit", width, "Read"),)
                read = ("Lane", 1)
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
                merged,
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
        indexed = (
            len(args) == 3
            and args[2].name != "IMM0"
            and re.fullmatch(r"VPERM(I2|T2)?(B|W|D|Q|PS|PD)", r.iclass)
        )
        local = (
            args
            and args[-1].name != "IMM0"
            and r.iclass in {"PSHUFB", "VPSHUFB", "VPERMILPS", "VPERMILPD"}
        )
        shift = re.fullmatch(r"V?P(SLL|SRL|SRA|SHLD|SHRD|ROL|ROR)(V?)([WDQ])", r.iclass)
        grouped = "MULTISOURCE4" in attrs
        for (mode, eosz), code in variants[r.inum].items():
            d = codes[code]
            biased = r.iclass.startswith("VCVTBIAS")
            lanes = mask_width(p, d) if biased or "MASKOP_EVEX" in attrs else 0
            if lanes and lane_counts.setdefault(code, lanes) != lanes:
                raise ValueError(f"Conflicting lane counts: {code}")
            factor = element_inputs(r, d) if lanes else None
            rearrange = shuffle(d)
            scalar = d.mnemonic in scalar_ops and len(args) >= 3
            convert = biased or (
                lanes
                and d.operands[0].masking == "Packed"
                and args[0].name.startswith("REG")
                and (
                    r.category == "CONVERT"
                    or r.iclass.startswith(("VPMOV", "VEXTRACT"))
                    or r.iclass == "VUNPACKB"
                )
            )
            predicate, slot_mask = selections.get((r.inum, mode, eosz)) or (None, None)
            cfcmov = r.iclass.startswith("CFCMOV")
            if cfcmov:
                predicate = "Conditional"
            test = extents.setdefault(predicate, len(extents)) if predicate else None
            implicit = test is not None and "FIXED_BASE0" in attrs and "MASKOP" in attrs
            move = None
            if (
                "MASKOP_EVEX" in attrs
                and not scalar
                and args[0].name.startswith("REG")
                and (
                    r.category in {"COMPRESS", "EXPAND"}
                    or "MASK_AS_CONTROL" in attrs
                    or (r.category == "DATAXFER" and r.iclass.startswith("VMOV"))
                )
            ):
                target = d.operands[0]
                unit = target.element_bits
                assert target.masking != "None" or "MASK_AS_CONTROL" in attrs, code
                mapping = {
                    "VMOVDDUP": "Even",
                    "VMOVSLDUP": "Even",
                    "VMOVSHDUP": "Odd",
                }.get(r.iclass, "Copy")
                if r.category in {"COMPRESS", "EXPAND"}:
                    mapping = r.category.title()
                control = (
                    test
                    if test is not None
                    else extents.setdefault(f"Predicated({lanes})", len(extents))
                )
                move = (
                    control,
                    moves.setdefault((mapping, unit, lanes, len(args) - 1), len(moves)),
                    lanes > 1 and mapping in {"Copy", "Expand", "Compress"},
                )
            layout = None
            if implicit:
                layout = (0, 8, 8, 0)
            elif (
                test is not None
                and attrs & {"MASKOP", "MASKOP_EVEX"}
                and args[0].name == "MEM0"
                and args[0].rw == "w"
            ):
                (data,) = (
                    j
                    for j, x in enumerate(args)
                    if x.name.startswith("REG") and j != slot_mask
                )
                target = d.operands[0].memory or d.operands[0]
                source = d.operands[data]
                stride = source.element_bits
                # Truncating moves use only the low bits. Saturating conversions use the entire input.
                unit = target.element_bits if r.iclass[:-2] == "VPMOV" else stride
                block = target.bits if r.iclass.startswith("VEXTRACT") else 0
                assert 0 < unit <= stride and stride % unit == 0, code
                layout = (data, stride, unit, block)
            for easz in sorted(
                set(p.constraints.get("EASZ", (1, 2, 3)))
                & ({2, 3} if mode == 2 else {1, 2})
            ):
                terms: dict[Use, None] = {}
                active: dict[Use, Use | None] = {}
                key = (mode, easz, int(memory), repeat)
                if leaves.rows(r.iclass, mode):
                    choices[code][key] = 0
                    continue

                def add(
                    kind: str, action: str, param: Parameter = None, terms=terms
                ) -> None:
                    terms[kind, param, ACCESS.get(action, action)] = None

                def masked(
                    control: int,
                    part: str,
                    source: Use | None,
                    conditional: bool = False,
                    active=active,
                ) -> None:
                    add("Masked", "r", (control, part))
                    active["Masked", (control, part), "Read"] = source
                    if conditional:
                        add("Masked", "cr", (control, part))
                        active["Masked", (control, part), "ConditionalRead"] = None

                if cfcmov:
                    assert test is not None
                    if len(args) == 3:
                        add("Masked", "r", (test, "Alternative"))
                        add("Masked", "cr", (test, "Alternative"))
                    if args[-1].name.startswith("REG"):
                        add("Masked", "r", (test, f"Selected({len(args) - 1})"))

                if indexed or local:
                    unit = (
                        8
                        if local and r.iclass.endswith("B")
                        else d.operands[0].element_bits
                    )
                    count = d.operands[0].bits // unit
                    if indexed:
                        index = 0 if indexed[1] == "I2" else 1
                        scope = "Dual" if indexed[1] else "Single"
                    else:
                        index = len(args) - 1
                        scope = "Local"
                    permutations[unit, count, index, scope].add(code)
                    parts = [] if local and memory else ["Index", "Upper"]
                    if local and not memory and unit != 32:
                        parts.append("Top")
                    parts.append("Other")
                    if local or not memory:
                        parts.append("Last")
                    for part in parts:
                        for action in ("r", "cr"):
                            add("Permute", action, part)
                    add("Operand" if d.opcode.space == 0 else "Enclosing", "w", 0)

                if scalar:
                    scalars[scalar_inputs(d)].add(code)
                    control = (
                        test
                        if test is not None
                        else extents.setdefault("Predicated(1)", len(extents))
                    )
                    for slot in range(1 if grouped else 2 if memory else 3):
                        for action in ("r", "cr"):
                            add("Masked", action, (control, f"Scalar({slot})"))
                    add("Enclosing", "w", 0)

                if factor:
                    control = (
                        test
                        if test is not None
                        else extents.setdefault(f"Predicated({lanes})", len(extents))
                    )
                    dest = d.operands[0]
                    inputs = sum(
                        1 << j
                        for j, o in enumerate(args)
                        if o.name.startswith("REG")
                        and o.rw in {"r", "rw"}
                        and d.operands[j].count == 1
                    )
                    if dest.element_bits == 1:
                        # Mask results are zero outside the selected comparisons.
                        parts = []
                        product = f"Some(0..{factor})" if lanes == 1 else "None"
                    else:
                        stride = dest.element_bits
                        assert dest.bits == stride * lanes and factor <= stride, code
                        product = "None" if factor == stride else f"Some(0..{factor})"
                        if inputs & 1:
                            parts = [(0, 1, "None")]
                        else:
                            parts = [(0, inputs, product)]
                            if factor < stride:
                                parts.append((0, 0, f"Some({factor}..{stride})"))
                    for slot in range(1, len(args)):
                        if inputs & (1 << slot):
                            parts.append((slot, 1 << slot, product))
                    for part in parts:
                        row = elements.setdefault(part, len(elements))
                        if part[2] == "None":
                            masked(control, f"Element({row})", ("Element", row, "Read"))
                        else:
                            add("Masked", "r", (control, f"Element({row})"))
                    add("Enclosing", "w", 0)

                if grouped:
                    assert test is not None and (scalar or factor)
                    for kind, item, action in explicit(code, 1, mode):
                        assert (
                            kind == "Field"
                            and isinstance(item, tuple)
                            and action == "Read"
                        )
                        add("Masked", "r", (test, f"Group({item[0]})"))

                for n, (o, op) in enumerate(zip(args, d.operands, strict=True)):
                    if (
                        indexed
                        or local
                        or factor
                        or scalar
                        or shift
                        or convert
                        or rearrange
                        or (cfcmov and n)
                    ) and o.name.startswith("REG"):
                        continue
                    if test is not None and n == slot_mask:
                        add("Masked", "r", (test, "Sign"))
                        if op.access == "ReadWrite":
                            add("Enclosing", "w", n)
                    elif (
                        test is not None
                        and n == 0
                        and "GATHER" in attrs
                        and "PREFETCH" not in attrs
                    ):
                        for action in ("r", "cr"):
                            add("Masked", action, (test, "Gather"))
                        add("Enclosing", "w", 0)
                    elif move and o.name.startswith("REG"):
                        control, row, whole = move
                        if n == len(args) - 2:
                            masked(control, f"Merge({row})", None, True)
                        if n == 0:
                            add("Enclosing", "w", 0)
                        elif n == len(args) - 1:
                            if whole:
                                masked(
                                    control,
                                    f"Input({row})",
                                    ("Operand", n, "Read"),
                                    True,
                                )
                            else:
                                for action in ("r", "cr"):
                                    add("Masked", action, (control, f"Input({row})"))
                    elif layout and n == layout[0]:
                        assert test is not None
                        row = sources.setdefault(layout, len(sources))
                        _, stride, unit, block = layout
                        if (
                            not block
                            and stride == unit
                            and all(
                                widths[x][mode] == stride * lanes for x in op.registers
                            )
                        ):
                            masked(test, f"Data({row})", ("Operand", n, "Read"), True)
                        else:
                            for action in ("r", "cr"):
                                add("Masked", action, (test, f"Data({row})"))
                    elif o.name in {"MEM0", "AGEN"}:
                        if (op.memory or op).access != "None":
                            if test is not None:
                                masked(test, "Base", ("Base", None, "Read"))
                                if attrs & {"DWORD_INDICES", "QWORD_INDICES"}:
                                    parts = ["Vector"]
                                    if layout:
                                        slot, stride, _, _ = layout
                                        index = 32 if "DWORD_INDICES" in attrs else 64
                                        parts = [f"Scatter({slot})"]
                                        if index > stride:
                                            parts.append(f"ScatterHigh({slot})")
                                    for part in parts:
                                        for action in ("r", "cr"):
                                            add("Masked", action, (test, part))
                                else:
                                    masked(test, "Index", ("Index", 64, "Read"))
                                masked(test, f"Segment({n})", ("Segment", n, "Read"))
                            else:
                                limit = d.operands[0].bits if r.iclass == "LEA" else 64
                                if limit < 64:
                                    add("LeaBase", "r", limit)
                                else:
                                    add("Base", "r")
                                add("Index", "r", limit)
                                if o.name != "AGEN":
                                    add("Segment", "r", n)
                    elif o.name.startswith("REG") and op.access != "None":
                        terms.update(dict.fromkeys(explicit(code, n, mode, memory)))
                if convert or rearrange:
                    source = rearrange or f"Convert({conversion(d)})"
                    vector = vectors.setdefault(source, len(vectors))
                    add("Vector", "r", vector)
                    if memory and len(args) == 2 and args[0].rw == "w":
                        active["Vector", vector, "Read"] = None
                    add("Operand" if d.opcode.space == 0 else "Enclosing", "w", 0)
                if shift:
                    op = shift[1]
                    direction = (
                        "Signed"
                        if op == "SRA"
                        else "Left"
                        if op in {"SLL", "SHLD", "ROL"}
                        else "Right"
                    )
                    unit = {"W": 16, "D": 32, "Q": 64}[shift[3]]
                    count_kind = "Variable" if shift[2] else "Shared"
                    if args[-1].name == "IMM0":
                        count_kind = "Immediate"
                    count = d.operands[0].bits // unit
                    assert count and (not lanes or lanes == count), code
                    slot = int(args[0].rw == "w")
                    fill = "None"
                    if op in {"ROL", "ROR"}:
                        fill = f"Some({slot})"
                    elif op in {"SHLD", "SHRD"}:
                        fill = f"Some({slot + 1})"
                    shifts[direction, count_kind, unit, count, slot, fill].add(code)
                    add("Vector", "r", vectors.setdefault("Shift", len(vectors)))
                    add("Operand" if d.opcode.space == 0 else "Enclosing", "w", 0)
                for o in r.operands:
                    if o in args:
                        continue
                    nt = o.lookupfn_name
                    reg = o.bits.removeprefix("XED_REG_") if o.type == "reg" else ""
                    if implicit and nt in {"ArDI", "FINAL_DSEG", "FINAL_DSEG1"}:
                        assert test is not None
                        add(
                            "Masked",
                            "r",
                            (test, "Destination" if nt == "ArDI" else "DataSegment"),
                        )
                    elif nt in {"MASK1", "MASKNOT0"}:
                        assert 0 < lanes <= 64 and o.rw in {"r", "rw"}, code
                        opmasks.add(code)
                        add("Mask", "r")
                        if o.rw == "rw":
                            add("Mask", "w")
                    elif o.name.startswith("SEG") and o.name[-1].isdigit():
                        if nt in {"FINAL_DSEG", "FINAL_DSEG1"}:
                            add("DataSegment", o.rw)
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
                        elif r.iclass == "LEAVE":
                            # Copy BP to SP at stack width, then pop BP at operand width.
                            if nt == "ArBP":
                                add("Frame", "r")
                            elif nt == "OrSP":
                                add("Stack", "w")
                            else:
                                assert nt == "OrBP"
                                add("Reg", "w", lookup(nt, mode, easz, eosz))
                        elif nt == "A_GPR_R":
                            # The explicit register also supplies this implicit address.
                            continue
                        elif nt or reg:
                            if reg == "XCR0" and r.iclass in {"XGETBV", "XSETBV"}:
                                add("Reg", "r" if o.rw == "r" else "cw", "XCR0")
                            else:
                                value = reg or lookup(nt, mode, easz, eosz)
                                if r.iclass == "REP_XRNG2" and nt == "ArAX":
                                    add("Bits", "r", (value, 9, 11))
                                elif (
                                    r.extension in {"VIA_PADLOCK_RNG", "RNG2"}
                                    and nt == "ArDX"
                                ):
                                    add("Bits", "r", (value, 0, 2))
                                    add("Reg", "w", value)
                                elif r.iclass == "SM3" and nt == "ArBX":
                                    add("Bits", "r", (value, 5, 6))
                                elif (
                                    r.extension == "SNP"
                                    and o.rw in {"r", "cw"}
                                    and (
                                        interval := snp_bits(
                                            r.iclass, value, widths[value][mode]
                                        )
                                    )
                                ):
                                    add("Bits", o.rw, (value, *interval))
                                elif (
                                    d.flow.kind == "DirectJump"
                                    and d.flow.conditional
                                    and value in {"IP", "EIP", "RIP"}
                                ):
                                    add("Reg", "cr", value)
                                    add("Reg", "cw", value)
                                else:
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
                    # AMD APM vol. 1, 5.12: entering and leaving MMX state both clear TOP.
                    add("Bits", "w", ("X87STATUS", 11, 14))
                    add("Reg", "w", "X87TAG")
                if any(o.oc2 == "tv" for o in args) or r.iclass == "STTILECFG":
                    add("Reg", "r", "TILECONFIG")
                if r.iclass in {"TILERELEASE", "LDTILECFG"}:
                    add("Reg", "w", "TILECONFIG")
                if r.iclass == "SWAPGS":
                    add("Reg", "rw", "IA32_KERNEL_GS_BASE")
                if r.iclass == "UIRET":
                    add("Reg", "w", "UIF")
                if r.iclass == "VMGEXIT":
                    add("When", "r", guarded("RAX", "VmgexitParameter"))
                if r.iclass == "TLBSYNC":
                    add("TlbSync", "r")
                # Intel SDM vol. 1, E.5.4: BOUND clears BNDSTATUS on #BR with MPX active.
                if r.iclass == "BOUND":
                    add("When", "cw", guarded("BNDSTATUS", "Mpx"))
                if r.iclass in {"CALL_FAR", "JMP_FAR"}:
                    add("Far", "r")
                if r.iclass in {"CALL_FAR", "JMP_FAR", "RET_FAR"}:
                    add("Reg", "w", "CS")
                # Intel SDM vol. 2, INT: the frame contains the interrupted CS and IP.
                interrupt = d.flow.kind == "Interrupt"
                if interrupt:
                    ip = next(
                        arg
                        for kind, arg, _ in terms
                        if kind == "Reg" and arg in {"IP", "EIP", "RIP"}
                    )
                    terms.pop(("Reg", ip, "Write"))
                    read, write = ("cr", "cw") if d.flow.conditional else ("r", "w")
                    for action in (read, write):
                        add("When", action, guarded("RIP", "Ia32e(true)"))
                        add("When", action, guarded("RSP", "Ia32e(true)"))
                        add("When", action, guarded(ip, "Ia32e(false)"))
                        add("When", action, guarded("Stack", "Ia32e(false)"))
                    add("Reg", read, "CS")
                    add("When", write, guarded("CS", "LoadSegments"))
                    add("When", read, guarded("SS", "Ia32e(true)"))
                    add("When", write, guarded("SS", "Fred(true)", "User(true)"))
                if r.iclass == "SYSCALL_AMD":
                    # AMD APM vol. 3: compatibility mode enters 64-bit code via CSTAR.
                    terms.pop(("Reg", lookup("rIP", mode, easz, eosz), "Write"))
                    for reg in ("CS", "SS"):
                        add("Reg", "w", reg)
                    for action in ("r", "w"):
                        add("When", action, guarded("EIP", "Ia32e(false)"))
                        add("When", action, guarded("RIP", "Ia32e(true)"))
                    add("When", "w", guarded("ECX", "Ia32e(false)"))
                    for reg in ("RCX", "R11"):
                        add("When", "w", guarded(reg, "Ia32e(true)"))
                    add("When", "r", guarded("SSP", "Ia32e(true)", "Shadow"))
                    add("When", "w", guarded("SSP", "Ia32e(true)", "SupervisorShadow"))
                elif r.iclass in {"SYSCALL", "SYSENTER"}:
                    for reg in ("RCX", "R11"):
                        if ("Reg", reg, "Write") in terms:
                            terms.pop(("Reg", reg, "Write"))
                            add("When", "w", guarded(reg, "Fred(false)"))
                    for reg in ("CS", "SS"):
                        add("When", "r", guarded(reg, "Fred(true)"))
                        add("When", "w", guarded(reg, "LoadSegments"))
                    for reg in ("GSBASE", "IA32_KERNEL_GS_BASE"):
                        for action in ("r", "w"):
                            add(
                                "When", action, guarded(reg, "Fred(true)", "User(true)")
                            )
                    for reg in ("EIP", "RIP"):
                        if ("Reg", reg, "Write") in terms:
                            if r.iclass == "SYSCALL":
                                terms.pop(("Reg", reg, "Write"))
                                add("Reg", "rw", reg)
                            else:
                                terms.pop(("Reg", reg, "Write"))
                                add("When", "w", guarded("EIP", "Ia32e(false)"))
                                add("When", "w", guarded("RIP", "Ia32e(true)"))
                                add("When", "r", guarded("RIP", "Fred(true)"))
                    add("When", "r", guarded("RSP", "Fred(true)"))
                    if r.iclass == "SYSCALL":
                        add("When", "w", guarded("RSP", "Fred(true)"))
                    else:
                        for sp in ("ESP", "RSP"):
                            terms.pop(("Reg", sp, "Write"), None)
                        add("When", "w", guarded("ESP", "Ia32e(false)"))
                        add("When", "w", guarded("RSP", "Ia32e(true)"))
                    add("When", "r", guarded("SSP", "Shadow"))
                    add("When", "w", guarded("SSP", "SupervisorShadow"))
                elif r.iclass in {"CALL_NEAR", "RET_NEAR", "UIRET"}:
                    for action in ("r", "w"):
                        add("When", action, guarded("SSP", *shadow_path(r, mode, eosz)))
                elif r.iclass in {"ERETS", "ERETU"}:
                    add("When", "r", guarded("SSP", "SupervisorShadow"))
                    add(
                        "When",
                        "w",
                        guarded(
                            "SSP",
                            "SupervisorShadow" if r.iclass == "ERETS" else "UserShadow",
                        ),
                    )
                elif interrupt or r.category == "RET":
                    tests = ("TransferShadow",)
                    if r.iclass == "RET_FAR":
                        tests += ("RealSegments(false)",)
                    for action in ("cr", "cw"):
                        add("When", action, guarded("SSP", *tests))
                elif r.category == "SYSRET" and r.iclass != "RSM":
                    for reg in ("CS", "SS"):
                        add("Reg", "w", reg)
                    if r.iclass == "SYSEXIT" and mode != 2:
                        for narrow, wide in (("ESP", "RSP"), ("EIP", "RIP")):
                            terms.pop(("Reg", narrow, "Write"))
                            add("When", "w", guarded(narrow, "Ia32e(false)"))
                            add("When", "w", guarded(wide, "Ia32e(true)"))
                    if r.iclass == "SYSRET_AMD":
                        add("Reg", "r", "ECX")
                    elif r.iclass in {"SYSRET", "SYSRET64"}:
                        # Both forms replace RIP and take the same flag bits from R11.
                        terms.pop(("Reg", "EIP", "Write"), None)
                        terms.pop(("Reg", "R11", "Read"), None)
                        add("Reg", "w", "RIP")
                        add("RestoreFlags", "r", "R11")
                    add("When", "w", guarded("SSP", "UserShadow", "Fred(false)"))
                elif r.category == "SYSCALL":
                    add("When", "cr", guarded("SSP", "Shadow"))
                    add("When", "cw", guarded("SSP", "SupervisorShadow"))
                if r.iclass in {"RDSSPD", "RDSSPQ"}:
                    for kind, arg, action in tuple(terms):
                        if kind in {"Operand", "Enclosing"} or (kind, arg) == (
                            "Reg",
                            "SSP",
                        ):
                            del terms[kind, arg, action]
                            add("When", action, bind(kind, arg, ("Shadow",)))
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
                if r.iclass == "BSRINIT":
                    add("Reg", "w", "BSR0")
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
                    if r.iclass == "SYSCALL_AMD":
                        add("When", "r", bind("Flags", None, ("Ia32e(true)",)))
                    else:
                        add("Flags", "r")
                    add("Flags", "w")
                    add("Flags", "cw")
                else:
                    for mask, action in zip(status, ("r", "w", "cw"), strict=True):
                        if mask:
                            add("Status", action, masks.setdefault(mask, len(masks)))
                expanded: list[Use] = []
                for kind, arg, act in terms:
                    if (
                        kind == "Reg"
                        and act != "ReadWrite"
                        and (kind, arg, "ReadWrite") in terms
                    ):
                        continue
                    if (
                        r.iclass == "CPUID"
                        and kind == "Reg"
                        and arg == "ECX"
                        and act == "ConditionalReadWrite"
                    ):
                        expanded.append(("Reg", "ECX", "ConditionalRead"))
                        add_dest = "RCX" if mode == 2 else "ECX"
                        expanded.append(("Reg", add_dest, "Write"))
                        continue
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
                if ("Base", None, "Read") in terms:
                    data = {}
                    for term in expanded:
                        kind, arg, act = term
                        if act not in {"Read", "ReadWrite", "ReadConditionalWrite"}:
                            continue
                        if kind == "Operand":
                            assert isinstance(arg, int)
                            bank = d.operands[arg].registers
                        elif kind == "Reg":
                            bank = (arg,)
                        else:
                            continue
                        if all(regs[r].type == "GPR" for r in bank):
                            data[term] = ("Data" + kind, arg, act)
                    if data:
                        expanded = [
                            *data.values(),
                            *(u for u in expanded if u not in data),
                        ]
                if r.isa_set == "MPX":
                    expanded = [
                        ("When", bind(k, v, ("Mpx",)), a) for k, v, a in expanded
                    ]
                if "MPX_PREFIX_ABLE" in attrs:
                    expanded.append(bounds_init)
                if r.iclass.startswith("REP_XSHA") or r.iclass in {"SM3", "SM4"}:
                    # Read and write conditions can differ for the same pointer.
                    source = "Cipher" if r.iclass == "SM4" else "Hash"
                    accesses = []
                    for kind, arg, action in expanded:
                        if kind != "Reg":
                            accesses.append((kind, arg, action))
                            continue
                        if "Read" in action:
                            accesses.append((source, arg, "Read"))
                            if source == "Cipher" and arg in {"AX", "EAX", "RAX"}:
                                accesses.append((source, arg, "ConditionalRead"))
                        if "Write" in action:
                            accesses.append((source, arg, "Write"))
                    expanded = accesses
                number = plans.setdefault(tuple(expanded), len(plans))
                if code in opmasks:
                    # Without a writemask every element is active, including for merging forms.
                    full = tuple(
                        use
                        for term in expanded
                        if term[0] != "Mask"
                        and (use := active.get(term, term)) is not None
                    )
                    if unmasked.setdefault(number, full) != full:
                        raise ValueError(f"Conflicting unmasked register roles: {code}")
                if choices[code].setdefault(key, number) != number:
                    raise ValueError(f"Conflicting register roles: {code} {key}")

    def axes(name: str):
        slot = next((n for n, op in enumerate(codes[name].operands) if op.memory), 0)
        return (
            "bits as u8",
            "i.address_size().unwrap_or(bits) as u8 + 1",
            f"u8::from(i.memory_operand({slot}))",
            "u8::from(i.repeat_prefix()!=0)",
        )

    templates = list(guards)
    expanded_plans: dict[tuple[Use, ...], int] = {(): 0}
    replacements: list[int | str] = []
    for plan in plans:
        predicates = {
            templates[n][2]
            for kind, n, _ in plan
            if kind == "When" and isinstance(n, int)
        }
        if len(predicates) != 1:
            replacements.append(expanded_plans.setdefault(plan, len(expanded_plans)))
            continue
        (predicate,) = predicates
        arms = []
        for result in (False, True, None):
            uses = []
            for kind, arg, action in plan:
                if kind == "When":
                    if result is False:
                        continue
                    assert isinstance(arg, int)
                    kind, arg, _ = templates[arg]
                    if result is None and action in {"Read", "Write"}:
                        action = "Conditional" + action
                uses.append((kind, arg, action))
            arms.append(expanded_plans.setdefault(tuple(uses), len(expanded_plans)))
        tests = ",".join("W::" + w for w in predicate)
        off, on, unknown = arms
        replacements.append(
            f"match e.permitted(&[{tests}]) {{Some(false)=>{off},Some(true)=>{on},None=>{unknown}}}"
        )
    resolved: dict[str, dict[tuple, Rule]] = {
        name: {k: replacements[v] for k, v in rows.items()}
        for name, rows in choices.items()
    }
    plans = expanded_plans

    def flag_terms(image: tuple[int, ...]) -> list[Use]:
        read, written, cleared, set_bits, undefined, cond = image
        return [
            ("Status", masks.setdefault(m, len(masks)), a)
            for m, a in (
                (read, "Read"),
                ((written | cleared | set_bits | undefined) & ~cond, "Write"),
                (cond, "ConditionalWrite"),
            )
            if m
        ]

    def covers(outer: str, inner: str, mode: int) -> bool:
        if outer == inner:
            return True
        a, b = regs[outer], regs[inner]
        return (
            a.max_enclosing_reg == b.max_enclosing_reg
            and not a.hreg
            and widths[outer][mode] >= widths[inner][mode] + (8 if b.hreg else 0)
        )

    @cache
    def sm2(mode: int, easz: int) -> str:
        def encode(group, _possible):
            frequencies: dict[Use, int] = defaultdict(int)
            dx = lookup("ArDX", mode, easz, 1)
            for leaf in group:
                items: list[Use] = [("Bits", (dx, 0, 6), "Read")]
                if leaf.selector != 8:
                    items.append(("Bits", (dx, 6, 7), "Write"))
                if mode != 2:
                    items.append(("Reg", "ES", "Read"))
                for m in leaf.memory:
                    items.append(
                        ("Reg", lookup("Ar" + m.source, mode, easz, 1), "Read")
                    )
                for word in leaf.registers:
                    reg = lookup("Ar" + word.removesuffix("w"), mode, easz, 1)
                    if word.endswith("w"):
                        if mode == 2:
                            reg = regs[reg].max_enclosing_reg
                        items.append(("Reg", reg, "Write"))
                    else:
                        items.append(("Reg", reg, "Read"))
                for item in items:
                    frequencies[item] += 1
            uses = tuple(
                (kind, arg, action if n == len(group) else "Conditional" + action)
                for (kind, arg, action), n in frequencies.items()
            )
            return plans.setdefault(uses, len(plans))

        return leaves.dispatch("SM2", mode, encode)

    @cache
    def leaf_registers(name: str, mode: int) -> str:
        selector = leaves.selector(name)

        def encode(group, possible):
            use: dict[tuple[str, str, str], None] = {("Reg", selector, "Read"): None}
            for leaf in group:
                for word in leaf.registers:
                    reg = word.rstrip("rcw")
                    a = ACCESS[word[len(reg) :] or "r"]
                    if possible:
                        a = {
                            "Read": "ConditionalRead",
                            "Write": "ConditionalWrite",
                        }.get(a, a)
                    use["Reg", leaves.register(reg, mode), a] = None
            if possible:
                for term in tuple(use):
                    _, reg, access = term
                    if any(
                        access == other_access
                        and reg != other
                        and covers(other, reg, mode)
                        for _, other, other_access in use
                    ):
                        del use[term]
            image = (
                leaves.possible_flags(group)
                if possible
                else leaves.flags(group[0].flags)
            )
            return plans.setdefault((*use, *flag_terms(image)), len(plans))

        return leaves.dispatch(name, mode, encode)

    field_rows = list(fields)

    def aliases(d: Definition, uses: tuple[Use, ...], mode: int) -> Rule:
        roles = []
        fixed = [
            reg
            for kind, reg, act in uses
            if kind in {"Reg", "DataReg"}
            and isinstance(reg, str)
            and act.startswith("Read")
        ]
        conditions = defaultdict(list)
        for term in uses:
            kind, arg, access = term
            span: Span = "Whole"
            if kind == "Field":
                assert isinstance(arg, tuple) and len(arg) == 2
                f = field_rows[arg[0]]
                if arg[1] != "Read" or not access.startswith("Read"):
                    continue
                slot, span = f.slot, f.read
                access = "Read"
            elif kind in {"Operand", "DataOperand", "Enclosing"}:
                assert isinstance(arg, int)
                slot = arg
            else:
                continue
            operand = d.operands[slot]
            if fixed and kind in {"Operand", "DataOperand"} and access == "Read":
                covered = sorted(
                    r
                    for r in operand.registers
                    if any(covers(x, r, mode) for x in fixed)
                )
                if covered:
                    if len(covered) == len(operand.registers):
                        uses = tuple(u for u in uses if u != term)
                        continue
                    choices = "|".join("R::" + r for r in covered)
                    conditions[term].append(f"matches!(i.registers[{slot}],{choices})")
            width = max(widths[r][mode] for r in operand.registers)
            match span:
                case "Whole":
                    interval = range(width)
                case ("Low", end):
                    interval = range(end)
                case ("High", start):
                    interval = range(start, width)
                case _:
                    continue
            roles.append((slot, interval, access, term))
        roles.sort(key=lambda r: (d.operands[r[0]].count, len(r[1])), reverse=True)
        paired = None
        for outer, inner in combinations(roles, 2):
            a, whole, action, source = outer
            b, part, needed, redundant = inner
            if a == b or whole.start > part.start or whole.stop < part.stop:
                continue
            if action != needed and not (
                needed == "Read" and action.startswith("Read")
            ):
                continue
            if needed != "Read" and source[0] != redundant[0]:
                continue
            left, right = d.operands[a], d.operands[b]
            first, second = f"i.registers[{a}]", f"i.registers[{b}]"
            if left.count > 1:
                assert source[0] == "Field" and isinstance(source[1], tuple)
                first = f"FIELDS[{source[1][0]}].register(i)"
            same_root = f"{first}.enclosing(bits)=={second}.enclosing(bits)"
            if left.registers.isdisjoint(right.registers):
                if needed != "Read" or whole.stop <= part.stop:
                    continue
                roots = {regs[r].max_enclosing_reg for r in right.registers}
                matches = [
                    r for r in left.registers if regs[r].max_enclosing_reg in roots
                ]
                if not matches:
                    continue
                if len(roots) == len(matches) == 1:
                    test = f"{first}==R::{matches[0]}"
                else:
                    test = same_root
            else:
                test = f"{first}=={second}"
                if any(regs[r].hreg for r in left.registers | right.registers):
                    # Distinct byte operands on one root cover its low word.
                    kind, _, action = redundant
                    assert kind == "Operand" and action in {"Read", "ReadWrite"}
                    pair: list[Use] = [("BytePair", a, action)]
                    for term in uses:
                        if term[0] != "Operand" or term[1] not in (a, b):
                            pair.append(term)
                        elif action == "Read" and term[2] == "ReadWrite":
                            pair.append(("Operand", term[1], "Write"))
                    paired = same_root, plans.setdefault(tuple(pair), len(plans))
            conditions[redundant].append(test)

        tests = list(conditions.items())

        def select_plan(start: int, terms: tuple[Use, ...]) -> Rule:
            for j in range(start, len(tests)):
                redundant, alternatives = tests[j]
                if redundant not in terms:
                    continue
                kept = tuple(u for u in terms if u != redundant)
                if redundant[0] == "Field" and redundant[2] == "ReadWrite":
                    # A combined read/write was emitted by the read piece.
                    row = redundant[1]
                    assert isinstance(row, tuple)
                    write = ("Field", (row[0], "Write"), "ReadWrite")
                    kept = tuple(
                        (u[0], u[1], "Write") if u == write else u for u in kept
                    )
                return Switch(
                    f"u8::from({'||'.join(alternatives)})",
                    (((1,), select_plan(j + 1, kept)),),
                    select_plan(j + 1, terms),
                )
            number = plans.setdefault(terms, len(plans))
            if paired and terms == uses:
                test, combined = paired
                return Switch(f"u8::from({test})", (((1,), combined),), number)
            return number

        return select_plan(0, uses)

    existing = list(plans)
    by_value = []
    for name, table in resolved.items():
        op = codes[name].mnemonic
        if leaves.rows(op, 2) or op in {"CPUID", "XSTORE", "XRNG2"}:
            by_value.append(table)
        for k, n in table.items():
            if op == "SM2":
                table[k] = sm2(k[0], k[1])
            elif leaves.rows(op, k[0]):
                table[k] = leaf_registers(op, k[0])
            elif op == "XRNG2" or (op == "XSTORE" and k[3]):
                assert isinstance(n, int)
                count = ("CX", "ECX", "RCX")[k[1] - 1]
                zero = (("Reg", count, "Read"),)
                unknown = list(zero)
                for kind, arg, action in existing[n]:
                    if arg != count and "Read" in action:
                        unknown.append((kind, arg, "ConditionalRead"))
                    if "Write" in action:
                        unknown.append((kind, arg, "ConditionalWrite"))
                off = plans.setdefault(zero, len(plans))
                maybe = plans.setdefault(tuple(unknown), len(plans))
                table[k] = f"match input{{Some(0)=>{off},Some(_)=>{n},None=>{maybe}}}"
            elif op == "CMPXCHG" and not k[2]:
                assert isinstance(n, int)
                uses = existing[n]
                (acc,) = (r for kind, r, a in uses if kind == "Reg" and "Read" in a)
                dest = explicit(name, 0, k[0])
                source = ("Operand", 1, "Read")
                # With the accumulator as destination, both write paths name the same bits.
                tied = tuple(
                    (kind, arg, a.replace("Conditional", "") if kind == "Reg" else a)
                    for kind, arg, a in uses
                    if (kind, arg, a) not in dest
                )
                same = plans.setdefault(tied, len(plans))
                only = plans.setdefault(
                    tuple(u for u in tied if u != source), len(plans)
                )
                both = plans.setdefault(
                    tuple(u for u in uses if u != source), len(plans)
                )
                table[k] = (
                    f"if i.registers[0]==R::{acc} {{if i.registers[1]==R::{acc} {{{only}}}else{{{same}}}}}"
                    f"else if i.registers[1]==R::{acc} || i.registers[1]==i.registers[0] {{{both}}}else{{{n}}}"
                )
            elif op == "CPUID":
                assert isinstance(n, int)
                uses = existing[n]
                ecx = ("Reg", "ECX", "ConditionalRead")
                assert ecx in uses
                ignored = plans.setdefault(
                    tuple(u for u in uses if u != ecx), len(plans)
                )
                read = plans.setdefault(
                    tuple(("Reg", "ECX", "Read") if u == ecx else u for u in uses),
                    len(plans),
                )
                table[k] = leaves.cpuid(n, ignored, read)
            elif isinstance(n, int):
                table[k] = aliases(codes[name], existing[n], k[0])
                if name in opmasks:
                    full = unmasked[choices[name][k]]
                    table[k] = Switch(
                        "u8::from(i.has_mask())",
                        (((1,), table[k]),),
                        plans.setdefault(full, len(plans)),
                    )
    lookups = leaves.lookups(by_value, len(plans))
    count = len(plans) + len(lookups)
    ids, rules = effect_ids(names, count, resolved, axes, checks)
    environmental = {
        n
        for name, n in zip(names, ids, strict=True)
        if name in checks
        or any(isinstance(row, str) for row in resolved.get(name, {}).values())
    }
    ordinary = [(expr, n) for expr, n in rules.items() if n not in environmental]
    system = [(expr, n) for expr, n in rules.items() if n in environmental]
    order = {n: j for j, (_, n) in enumerate((*ordinary, *system), count)}
    ids = [order.get(n, n) for n in ids]
    first = next(i for i, name in enumerate(names) if name in lane_counts)
    counts = [lane_counts.get(name, 0) for name in names[first:]]
    used_guards = {}
    flat: list[Use] = []
    spans = []
    for plan in plans:
        has_bounds = plan[-1:] == (bounds_init,)
        body = plan[:-1] if has_bounds else plan
        start = len(flat)
        spans.append(f"({start},{len(body)},{str(has_bounds).lower()})")
        stack = ("Stack", None, "ReadWrite") in body
        for kind, arg, access in body:
            if stack:
                if kind == "Base":
                    kind = (
                        "CallBase"
                        if ("Reg", "RIP", "ReadWrite") in body
                        else "StackBase"
                    )
                elif kind == "Segment" and ("Reg", "SS", "Read") in body:
                    kind = "StackSegment"
                elif kind == "Operand":
                    kind = "StackOperand"
                elif kind == "Reg" and regs[arg].max_enclosing_reg == "RSP":
                    kind = "StackReg"
            if kind == "When":
                assert isinstance(arg, int)
                arg = used_guards.setdefault(templates[arg], len(used_guards))
            flat.append((kind, arg, access))
        if has_bounds:
            # Each outcome is one contiguous slice; the plain plan is the prefix of either.
            plain = flat[start:]
            flat.extend(("Reg", f"BND{j}", "ConditionalWrite") for j in range(4))
            flat.extend(plain)
            flat.extend(("Reg", f"BND{j}", "Write") for j in range(4))

    ranges: dict[tuple[str, int, int], int] = {}
    masked_parts: dict[str, int] = {}

    def render(kind: str, arg: Parameter) -> str:
        match arg:
            case (reg, first, end):
                index = ranges.setdefault((reg, first, end), len(ranges))
                src = f"{kind}({index})"
            case (row, part) if kind == "Masked":
                index = masked_parts.setdefault(part, len(masked_parts))
                src = f"Masked({row},{index})"
            case (row, piece):
                src = f"{kind}({row},Piece::{piece})"
            case str() if kind == "Permute":
                src = f"Permute(Permutation::{arg})"
            case str():
                src = f"{kind}(Fixed(R::{arg}))"
            case int():
                src = f"{kind}({arg})"
            case _:
                src = kind
        return src

    def span(value: Span) -> str:
        return (
            f"Span::{value}"
            if isinstance(value, str)
            else f"Span::{value[0]}({value[1]})"
        )

    layouts = [
        f"FieldLayout{{slot:{f.slot},member:{f.member},count:{f.count},bank:R::{f.bank},read:{span(f.read)},write:{span(f.write)},extension:Extension::{f.extension},merging:{str(f.merging).lower()}}}"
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
    registers_by_selector = defaultdict(list)
    for name, d in codes.items():
        if d.mnemonic == "SM2":
            continue
        if leaves.rows(d.mnemonic, 2) or d.mnemonic in {
            "CPUID",
            "GETSEC",
            "SEAMOPS",
            "RMPOPT",
        }:
            registers_by_selector[leaves.selector(d.mnemonic)].append("Code::" + name)
    output.write_text(
        "use crate::x86::{Access as A,Code,ComponentMask,Effects,MaskLayout as M,Mnemonic,Register as R,environment::When as W,memory::{Extent as E,Predicate as P},effects::{Fixed,MaskedPart,Mapping,Extension,FieldLayout,Inputs,Permutation,Piece,SavedRegister,Span,Source::{self,*}}};\n"
        "pub(crate) fn selector(e:Effects<'_>)->Option<R>{match e.instruction.code(){"
        "Code::SM2=>Some(crate::x86::memory::bank(R::DX,e.address_size())),"
        "Code::XSTORE if e.instruction.repeat_prefix()==0=>Option::None,"
        "Code::XSTORE|Code::REP_XRNG2|Code::REP_XMODEXP|Code::REP_MONTMUL2|Code::SM4=>Some(crate::x86::memory::bank(R::CX,e.address_size())),"
        + "".join(
            f"{'|'.join(sorted(group))}=>Some(R::{r}),"
            for r, group in registers_by_selector.items()
        )
        + "_=>Option::None}}\n"
        f"pub(crate) static GUARDED:[(Source,&[W]);{len(used_guards)}]=["
        + ",".join(
            f"({render(kind, param)},&[{','.join('W::' + w for w in tests)}])"
            for kind, param, tests in used_guards
        )
        + "];\n"
        f"pub(crate) static FIELDS:[FieldLayout;{len(fields)}]=[{','.join(layouts)}];\n"
        f"pub(crate) static MASKS:[u32;{len(masks)}]=[{','.join(map(str, masks))}];\n"
        f"pub(crate) static SAVED:[SavedRegister;{len(saved)}]=[{','.join(components)}];\n"
        f"pub(crate) fn saved(m:Mnemonic)->Option<(ComponentMask,A)>{{match m {{{save_arms}_=>None}}}}\n"
        f"static USES:[(Source,A);{len(flat)}]=[{','.join(f'({render(k, p)},A::{a})' for k, p, a in flat)}];\n"
        f"pub(crate) static PARTS:[MaskedPart;{len(masked_parts)}]=[{','.join('MaskedPart::' + p for p in masked_parts)}];\n"
        f"pub(crate) static RANGES:[(R,u8,u8);{len(ranges)}]=[{','.join(f'(R::{r},{a},{b})' for r, a, b in ranges)}];\n"
        f"static SPANS:[(u16,u8,bool);{len(plans)}]=[{','.join(spans)}];\n"
        f"pub(crate) fn lane_count(code:Code)->u8{{static COUNTS:[u8;{len(counts)}]={counts};COUNTS[code.0 as usize - {first}]}}\n"
        f"static RULES:[u16;{len(ids)}]={ids};\n"
        "fn system(e:Effects<'_>,id:u16)->usize{let i=e.instruction;let bits=e.env.code;match id{"
        + "".join(f"{order[n]}=>{expr}," for expr, n in system)
        + "_=>unreachable!()}}\n"
        + leaves.emit(lookups)
        + f"pub(crate) static EXTENTS:[E;{len(extents)}]=[{','.join('E::' + e for e in extents)}];\n"
        + f"pub(crate) static SOURCES:[(u8,u8,u8,u16);{len(sources)}]={list(sources)};\n"
        + f"pub(crate) static ELEMENTS:[(u8,u8,Option<core::ops::Range<u16>>);{len(elements)}]=["
        + ",".join(f"({slot},{active},{span})" for slot, active, span in elements)
        + "];\n"
        + "pub(crate) fn scalar(code:Code)->([u8;3],usize,u8){match code{"
        + ",".join(
            f"{'|'.join('Code::' + name for name in sorted(group))}=>([{a},{b},{c}],{upper},{low})"
            for (a, b, c, upper, low), group in scalars.items()
        )
        + ",_=>unreachable!()}}\n"
        + "use crate::x86::effects::{VectorInput,convert::Conversion,permute::{Shuffle,Scope}};\n"
        + f"pub(crate) static VECTORS:[VectorInput;{len(vectors)}]=["
        + ",".join("VectorInput::" + item for item in vectors)
        + "];\n"
        + "use crate::x86::effects::shift::{Direction,Count,Form};\n"
        + "pub(crate) fn shift(code:Code)->Form{match code{"
        + ",".join(
            f"{'|'.join('Code::' + name for name in sorted(group))}=>Form{{direction:Direction::{op},count:Count::{kind},unit:{unit},lanes:{count},data:{slot},fill:{fill}}}"
            for (op, kind, unit, count, slot, fill), group in shifts.items()
        )
        + ",_=>unreachable!()}}\n"
        + "pub(crate) fn permutation(code:Code)->(u8,u8,usize,Scope){match code{"
        + ",".join(
            f"{'|'.join('Code::' + name for name in sorted(group))}=>({unit},{count},{index},Scope::{scope})"
            for (unit, count, index, scope), group in permutations.items()
        )
        + ",_=>unreachable!()}}\n"
        + f"pub(crate) static MOVES:[(Mapping,u8,u8,u8);{len(moves)}]=["
        + ",".join(
            f"(Mapping::{kind},{unit},{count},{slot})"
            for kind, unit, count, slot in moves
        )
        + "];\n"
        "pub(crate) fn registers(e:Effects<'_>,input:Option<&Inputs<'_>>)-> &'static [(Source,A)] {"
        "let i=e.instruction;let bits=e.env.code;let id=RULES[i.code().0 as usize];"
        f"let id=match id{{..{count}=>usize::from(id),"
        + "".join(f"{order[n]}=>{expr}," for expr, n in ordinary)
        + "_=>system(e,id)};"
        f"let id=if id<{len(plans)}{{id}}else{{selected(id,input.and_then(|v|v.selector),e.env)}};"
        "&USES[e.register_span(SPANS[id],input)]}"
    )
