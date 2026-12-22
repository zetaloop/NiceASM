import importlib
import json
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

from ..names import lookup
from . import (
    cpu,
    effects,
    evex,
    layout,
    leaves,
    legacy,
    memory,
    vex,
)
from .encoding import Encodings, Form, Opcode, pattern_calls, register_fields
from .flags import flag_rules

type View = tuple[Form, int, int]


@dataclass(frozen=True)
class Operand:
    kind: str
    access: str
    bits: int
    element_bits: int
    registers: frozenset[str]
    constant: int | None
    count: int
    memory: Operand | None = None
    literal: tuple[int, ...] = ()
    masking: str = "None"
    zero_upper: bool = False


@dataclass
class Definition:
    mnemonic: str
    isa_set: str
    opcode: Opcode
    operands: tuple[Operand, ...]
    modes: int
    flow: str
    default_modes: int = 0
    undocumented: bool = True
    fmt_flags: int = 0
    plain_modes: int = 0


def flow_control(record: Any) -> str:
    match record.iclass:
        case "XBEGIN":
            return "TransactionBegin"
        case "XEND":
            return "TransactionEnd"
        case "XABORT":
            return "TransactionAbort"
        case (
            "VMCALL"
            | "VMMCALL"
            | "VMGEXIT"
            | "VMLAUNCH"
            | "VMRESUME"
            | "VMRUN"
            | "SEAMCALL"
            | "TDCALL"
        ):
            return "Call"
        case "ERETS" | "ERETU" | "UIRET" | "SEAMRET":
            return "Return"
        case "ENCLU" | "GETSEC" | "SKINIT":
            return "ContextSwitch"
        case "HLT":
            return "Halt"
        case "UD0" | "UD1" | "UD2" | "UDB":
            return "Exception"
        case "INTO" | "BOUND" | "BNDCL" | "BNDCN" | "BNDCU":
            return "ConditionalException"
    indirect = "INDIRECT_BRANCH" in (record.attributes or ())
    match record.category:
        case "CALL":
            return "IndirectCall" if indirect else "Call"
        case "UNCOND_BR":
            return "IndirectBranch" if indirect else "UnconditionalBranch"
        case "COND_BR":
            return "ConditionalBranch"
        case "SYSCALL":
            return "Call"
        case "RET" | "SYSRET":
            return "Return"
        case "INTERRUPT":
            return "Interrupt"
        case _:
            return "Next"


def matches(bits: Any, values: dict[str, int]) -> bool:
    for bit in bits:
        if bit.is_operand_decider() and bit.token in values:
            equal = values[bit.token] == bit.requirement
            if (bit.test == "eq" and not equal) or (bit.test == "ne" and equal):
                return False
    return True


def domain_matches(bits: Any, allowed: dict[str, tuple[int, ...]]) -> bool:
    for bit in bits:
        if bit.is_operand_decider() and bit.token in allowed:
            req = bit.requirement
            vals = allowed[bit.token]
            ok = (req in vals) if bit.test == "eq" else any(v != req for v in vals)
            if not ok:
                return False
    return True


def load(source: Path, output: Path) -> Any:
    generator = importlib.import_module("generator")
    map_info = importlib.import_module("map_info_rdr")
    inputs = source / "obj/dgen"
    options, _ = generator.setup_arg_parser().parse_args(
        ["--xeddir", str(source), "--gendir", str(output)]
    )
    for key, filename in {
        "input_fields": "all-fields.txt",
        "input_regs": "all-registers.txt",
        "input_widths": "all-widths.txt",
        "input_extra_widths": "all-extra-widths.txt",
        "input_element_type_base": "all-element-type-base.txt",
        "input_element_types": "all-element-types.txt",
        "input_pointer_names": "all-pointer-names.txt",
        "input_errors": "all-errors.txt",
    }.items():
        setattr(options, key, str(inputs / filename))
    agi = generator.all_generator_info_t(options)
    agi.map_info = map_info.read_file(inputs / "all-map-descriptions.txt")
    generator.gen_operand_storage_fields(options, agi)
    storage = importlib.import_module("operand_storage")
    agi.operand_storage.get_operands().update(
        storage.operands_storage_t(
            ["SEV_ES SCALAR xed_bits_t 1 SUPPRESSED NOPRINT PUBLIC DI EI"]
        ).get_operands()
    )
    generator.gen_regs(options, agi)
    generator.gen_widths(options, agi)
    generator.gen_extra_widths(agi)
    generator.gen_element_types_base(agi)
    generator.gen_element_types(agi)
    generator.gen_pointer_names(options, agi)
    generator.gen_errors_enum(agi)
    agi.common.state_bits = generator.read_state_spec(inputs / "all-state.txt")
    agi.common.state_space = generator.compute_state_space(agi.common.state_bits)
    lines = []
    for filename in (
        "all-dec-spine.txt",
        "all-dec-patterns.txt",
        "all-dec-instructions.txt",
    ):
        lines.extend((inputs / filename).read_text().splitlines())
    for filename in ("base.xed.txt", "amd.xed.txt", "padlock.xed.txt"):
        lines.extend(Path(__file__).with_name(filename).read_text().splitlines())
    lines = generator.process_continuations(lines)
    lines = [line for line in lines if generator.no_comments(line).strip()]
    while lines:
        lines = generator.read_input(agi, lines)
    generator.remove_instructions(agi)
    for info in agi.generator_list:
        generator.rewrite_state_operands(agi, agi.common.state_bits, info.parser_output)
        generator.mark_operands_internal(agi, info.parser_output)
        if hasattr(info.parser_output.instructions[0], "iclass"):
            generator.compute_iforms(options, info, agi.operand_storage.get_operands())
            for record in info.parser_output.instructions:
                if record.category == "VIA_PADLOCK":
                    # PadLock counts and pointers follow address size, not operand size.
                    if record.iclass == "XSTORE":
                        record.operands = [
                            o for o in record.operands if o.lookupfn_name != "OrCX"
                        ]
                    for n, operand in enumerate(record.operands):
                        binding = {
                            "OrCX": "ArCX()",
                            "OrBX": "ArBX()",
                            "OrDX": "ArDX()",
                            "OrAX": "XED_REG_EAX",
                            "FINAL_DSEG1": "FINAL_ESEG1()",
                        }.get(operand.lookupfn_name)
                        if binding:
                            record.operands[n] = generator.mk_opnd(
                                agi, f"{operand.name}={binding}:{operand.rw}:SUPP"
                            )
                if record.iform_enum == "MOV_SEG_GPR16":
                    # 8E /r reads a 16-bit selector from a GPR of the encoded operand size.
                    (slot,) = [
                        i
                        for i, operand in enumerate(record.operands)
                        if operand.name == "REG1"
                    ]
                    record.operands[slot] = generator.mk_opnd(agi, "REG1=GPRv_B():r:v")
    return agi


def identifier(name: str) -> str:
    name = name.upper()
    return "_" + name if name[0].isdigit() else name


def identifiers(name: str, names: list[str], displays: list[str]) -> str:
    bits = next(bits for bits in (8, 16, 32, 64) if len(names) <= 1 << bits)
    constants = "\n".join(
        f"pub const {identifier(value)}: Self = Self({index});"
        for index, value in enumerate(names)
    )
    if name in {"Mnemonic", "Register"}:
        storage = lookup(displays, "Self(i)", 1)
        get = "Self::NAMES.get(self.0 as usize)"
    else:
        joined = "".join(displays)
        offset_bits = 16 if len(joined.encode()) < (1 << 16) else 32
        offsets = [0]
        for value in displays:
            offsets.append(offsets[-1] + len(value.encode()))
        storage = ""
        get = f"""
        const TEXT: &str = {json.dumps(joined)};
        static OFFSETS: [u{offset_bits}; {len(offsets)}] = {offsets};
        let index = self.0 as usize;
        &TEXT[OFFSETS[index] as usize..OFFSETS[index + 1] as usize]
    """
    return f"""
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct {name}(pub(crate) u{bits});
impl {name} {{
    {constants}
    {storage}
    #[inline]
    pub fn name(self) -> &'static str {{
        {get}
    }}
    pub fn all() -> impl ExactSizeIterator<Item = Self> {{
        (0..{len(names)}).map(|index| Self(index as u{bits}))
    }}
}}
impl core::fmt::Debug for {name} {{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {{
        f.write_str(self.name())
    }}
}}
"""


def definitions(
    agi: Any,
    encodings: Encodings,
) -> tuple[
    dict[str, Definition],
    dict[int, dict[tuple[int, int], str]],
    dict[int, tuple[Any, ...]],
    dict[str, str],
]:
    generator = importlib.import_module("generator")
    ild_eosz = importlib.import_module("ild_eosz")
    ild_nt = importlib.import_module("ild_nt")
    widths = {
        width.name.lower(): tuple(int(value) for value in width.widths)
        for width in agi.widths_list
    }
    width_types = {width.name.lower(): width.dtype for width in agi.widths_list}
    scalable = sorted(
        (name for name, values in widths.items() if len(set(values[1:])) > 1),
        key=len,
        reverse=True,
    )
    binding_names = ild_eosz.get_eosz_binding_nts(agi)
    address_sizes: dict[int, list[dict[str, int]]] = defaultdict(list)
    for indices, value in ild_nt.gen_nt_seq_lookup(agi, ["ASZ_NONTERM"], "EASZ").values:
        address_sizes[indices["MODE"]].append(dict(indices, EASZ=int(value, 0)))
    mask_lookups = {
        name
        for name, info in agi.generator_dict.items()
        if info.parser_output.is_lookup_function()
        and "MASK"
        in ild_nt.generate_lookup_function_basis(info, agi.common.state_space)
    }
    specs = {
        record.inum: tuple(
            operand
            for operand in record.operands
            if not (
                operand.internal
                or operand.visibility in {"SUPPRESSED", "ECOND"}
                or operand.name == "BCAST"
                or operand.lookupfn_name in mask_lookups
                or (
                    operand.name == "IMM0"
                    and any(candidate.name == "PTR" for candidate in record.operands)
                )
                or (
                    operand.visibility == "IMPLICIT"
                    and operand.bits == "XED_REG_ST0"
                    and (
                        any(candidate.name == "MEM0" for candidate in record.operands)
                        or record.iclass
                        in {
                            "FCOM",
                            "FCOMP",
                            "FLD",
                            "FST",
                            "FSTP",
                            "FSTPNCE",
                            "FUCOM",
                            "FUCOMP",
                            "FXCH",
                        }
                    )
                )
            )
        )
        for info in agi.generator_list
        for record in info.parser_output.instructions
        if hasattr(record, "iclass")
    }
    spaces = {pattern.ii.inum: pattern.vv for pattern in encodings.patterns}
    no_rex = dict.fromkeys(
        ("REX", "REXW", "REX2", "REXR", "REXX", "REXB", "REXR4", "REXX4", "REXB4"), 0
    )

    @cache
    def size_table(sequence: tuple[str, ...]) -> list[tuple[dict[str, int], int]]:
        table = ild_nt.gen_nt_seq_lookup(agi, list(sequence), "EOSZ")
        return [(indices, int(value, 0)) for indices, value in table.values]

    def sizes(record: Any) -> list[tuple[dict[str, int], int]]:
        sequence = tuple(
            ild_eosz.get_eosz_nt_seq(record.ipattern_input.split(), binding_names)
        )
        return size_table(sequence)

    @cache
    def contexts(record: Any) -> tuple[tuple[dict[str, int], int], ...]:
        legacy = spaces.get(record.inum) == 0
        return tuple(
            (indices, eosz)
            for indices, eosz in sizes(record)
            if not (legacy and indices["MODE"] != 2 and indices.get("REXW"))
            and matches(
                record.ipattern.bits,
                (no_rex if legacy and indices["MODE"] != 2 else {})
                | indices
                | {"EOSZ": eosz},
            )
            and any(
                matches(record.ipattern.bits, address)
                for address in address_sizes[indices["MODE"]]
            )
        )

    form_sizes: dict[str, set[int]] = {}
    for info in agi.generator_list:
        for record in info.parser_output.instructions:
            if hasattr(record, "iclass"):
                if not contexts(record):
                    raise ValueError(f"No encoding context: {record.iform_enum}")
                form_sizes.setdefault(record.iform_enum, set()).update(
                    eosz for _, eosz in contexts(record)
                )

    reg_constraint_keys = (
        "SRM",
        "REG",
        "RM",
        "REXR",
        "REXR4",
        "REXB",
        "REXB4",
        "REXX",
        "VEXDEST210",
        "VEXDEST3",
        "VEXDEST4",
    )

    @cache
    def lookup_registers(
        name: str, env_items: tuple[tuple[str, tuple[int, ...]], ...]
    ) -> frozenset[str]:
        env = dict(env_items)
        result: set[str] = set()
        info = agi.generator_dict[name]
        for rule in info.parser_output.instructions:
            if not domain_matches(rule.ipattern.bits, env):
                continue
            for operand in rule.operands:
                if operand.name == "OUTREG":
                    if operand.type == "reg":
                        result.add(operand.bits.removeprefix("XED_REG_"))
                    elif operand.type == "nt_lookup_fn":
                        result.update(
                            lookup_registers(operand.lookupfn_name, env_items)
                        )
                elif operand.is_ntluf():
                    result.update(lookup_registers(operand.lookupfn_name, env_items))
            for bit in rule.ipattern.bits:
                if bit.is_nonterminal():
                    result.update(lookup_registers(bit.nonterminal_name(), env_items))
        return frozenset(result - {"INVALID", "ERROR"})

    def register_values(
        name: str,
        pred: dict[str, Any],
        indices: dict[str, int],
        eosz: int,
        mode: int,
        opcode: Opcode,
    ) -> frozenset[str]:
        easz_vals = tuple(
            sorted(set(pred.get("EASZ", (1, 2, 3))) & ({2, 3} if mode == 2 else {1, 2}))
        )
        if not easz_vals:
            return frozenset()
        base: dict[str, set[int]] = {
            "VEXVALID": {opcode.space},
            "MODE": {mode},
            "SMODE": {mode},
            "EOSZ": {eosz},
            "EASZ": set(easz_vals),
        }
        for k in reg_constraint_keys:
            if k in pred:
                base[k] = set(pred[k])

        regimes: list[dict[str, set[int]]] = []
        if mode != 2:
            regimes.append(
                {k: {0} for k in no_rex} | {"VEXDEST3": {1}, "VEXDEST4": {0}}
            )
        elif opcode.space != 0:
            r_env: dict[str, set[int]] = {"REX": {0}, "REX2": {0}}
            if opcode.space != 2:
                r_env.update({k: {0} for k in ("REXR4", "REXX4", "REXB4", "VEXDEST4")})
            regimes.append(r_env)
        else:
            w_set = (
                {indices["REXW"]}
                if "REXW" in indices
                else set(pred.get("REXW", (0, 1)))
            )
            if (
                0 in w_set
                and 0 in pred.get("REX", (0, 1))
                and 0 in pred.get("REX2", (0, 1))
            ):
                regimes.append({k: {0} for k in no_rex})
            if 1 in pred.get("REX", (0, 1)) and 0 in pred.get("REX2", (0, 1)):
                regimes.append(
                    {
                        "REX": {1},
                        "REX2": {0},
                        "REXR4": {0},
                        "REXX4": {0},
                        "REXB4": {0},
                    }
                )
            if opcode.map <= 1 and 1 in pred.get("REX2", (0, 1)):
                regimes.append({"REX": {0}, "REX2": {1}})

        out: set[str] = set()
        for reg_env in regimes:
            merged: dict[str, tuple[int, ...]] = {}
            possible = True
            for k in base.keys() | reg_env.keys():
                vals = base.get(k, reg_env.get(k, set())) & reg_env.get(
                    k, base.get(k, set())
                )
                if not vals:
                    possible = False
                    break
                merged[k] = tuple(sorted(vals))
            if possible:
                out.update(lookup_registers(name, tuple(sorted(merged.items()))))
        return frozenset(out)

    def width_code(operand: Any) -> str | None:
        if operand.oc2:
            return str(operand.oc2).lower()
        if operand.type == "nt_lookup_fn":
            return agi.extra_widths_nt.get(operand.lookupfn_name)
        if operand.type == "reg":
            return agi.extra_widths_reg.get(operand.bits.removeprefix("XED_REG_"))
        return agi.extra_widths_imm_const.get(operand.name)

    @cache
    def scalable_operands(record: Any) -> bool:
        for operand in record.operands:
            width = width_code(operand)
            if width in scalable and width not in {"asz", "ssz"}:
                return True
            if operand.is_ntluf() and generator.look_for_scalable_nt(
                agi, operand.lookupfn_name
            ):
                return True
        return False

    def operands(
        record: Any,
        pred: dict[str, Any],
        indices: dict[str, int],
        eosz: int,
        mode: int,
        opcode: Opcode,
    ) -> tuple[Operand, ...]:
        result: list[Operand] = []
        attrs = record.attributes or ()
        for operand in specs[record.inum]:
            code = width_code(operand)
            size = widths[code][eosz] if code and code not in {"asz", "ssz"} else 0
            xtype = agi.xtypes_dict.get(operand.xtype or width_types.get(code, ""))
            if operand.xtype == "INVALID":
                xtype = agi.xtypes_dict.get(width_types.get(code, ""))
            element_size = int(xtype.bits_per_element) if xtype else 0
            if not element_size and xtype and xtype.dtype in {"INT", "UINT"}:
                element_size = size
            constant = None
            literal = ()
            registers: frozenset[str] = frozenset()
            if operand.name.startswith("REG"):
                kind = "Register"
                if operand.type == "reg":
                    registers = frozenset([operand.bits.removeprefix("XED_REG_")])
                else:
                    registers = register_values(
                        operand.lookupfn_name, pred, indices, eosz, mode, opcode
                    )
                if not registers:
                    raise ValueError(f"Empty register set: {record.iform_enum}")
            else:
                if operand.name.startswith("MEM"):
                    kind = "Memory"
                    # XED's mprefetch width models a cache line; the encoded operand is m8.
                    if code == "mprefetch":
                        size = element_size = 8
                elif operand.name == "AGEN":
                    kind = "Address"
                elif operand.name.startswith("IMM"):
                    kind = "Immediate"
                    calls = pattern_calls(record)
                    if operand.name == "IMM0" and "SE_IMM8" in calls:
                        size = element_size = 4
                    if operand.name == "IMM0" and "ONE" in calls:
                        constant = 1
                    elif operand.bits.startswith("0x"):
                        constant = int(operand.bits, 0)
                    width = size
                    if operand.name == "IMM0" and {"SIMM8", "SIMMz"}.intersection(
                        calls
                    ):
                        if any(
                            width_code(op) in {"v", "spw"}
                            for op in record.operands
                            if op.name.startswith(("REG", "MEM"))
                        ):
                            width = 8 << eosz
                        width = -width
                    literal = tuple(width if m == mode else 0 for m in range(3))
                elif operand.name in {"RELBR", "ABSBR"}:
                    kind = "Branch"
                elif operand.name == "PTR":
                    kind = "FarBranch"
                else:
                    raise ValueError(f"Unexpected operand: {operand}")
            result.append(
                Operand(
                    kind,
                    "None" if "NOP" in attrs else effects.ACCESS[operand.rw],
                    size,
                    element_size,
                    registers,
                    constant,
                    max(1, operand.multireg) if kind == "Register" else 0,
                    literal=literal,
                    masking=("Element" if "SIMD_SCALAR" in attrs else "Packed")
                    if (
                        operand is record.operands[0]
                        and "MASKOP_EVEX" in attrs
                        and "MASK_AS_CONTROL" not in attrs
                        and operand.oc2 != "mskw"
                        and operand.rw in {"w", "rw"}
                    )
                    else "None",
                    zero_upper=(
                        operand is specs[record.inum][0]
                        and kind == "Register"
                        and (
                            (
                                opcode.space == 2
                                and opcode.map == 4
                                and (
                                    set(pred.get("ND", ())) == {1}
                                    or record.iclass.startswith("CFCMOV")
                                )
                            )
                            or (record.category == "CMOV" and size == 32)
                        )
                    ),
                )
            )
        return tuple(result)

    def code_name(
        record: Any,
        pred: dict[str, Any],
        indices: dict[str, int],
        eosz: int,
        mode: int,
        opcode: Opcode,
    ) -> str:
        name = record.iform_enum
        if not scalable_operands(record):
            return identifier(name)
        parts = name.split("_")
        changed = False
        for index, part in enumerate(parts):
            for operand in record.operands:
                if not operand.is_ntluf() or not generator.look_for_scalable_nt(
                    agi, operand.lookupfn_name
                ):
                    continue
                base = operand.lookupfn_name_base.replace("VGPR", "GPR")
                if part in {base, base + (operand.oc2 or "")}:
                    regs = register_values(
                        operand.lookupfn_name, {}, indices, eosz, mode, opcode
                    )
                    if len(regs) == 1:
                        parts[index] = next(iter(regs))
                        changed = True
                        break
                    for width in scalable:
                        if base.endswith(width):
                            parts[index] = (
                                f"{base.removesuffix(width)}{widths[width][eosz]}"
                            )
                            changed = True
                            break
                    if parts[index] != part:
                        break
            if parts[index] != part:
                continue
            for width in scalable:
                prefix = part.removesuffix(width)
                if (
                    prefix != part
                    and prefix
                    and (prefix[-1].isupper() or prefix[-1].isdigit())
                ):
                    parts[index] = f"{prefix}{widths[width][eosz]}"
                    changed = True
                    break
        if not changed and len(form_sizes[record.iform_enum]) > 1:
            parts.append(str(8 << eosz))
        return identifier("_".join(parts))

    fields = register_fields(
        agi, {o.lookupfn_name for ops in specs.values() for o in ops if o.is_ntluf()}
    )
    records = {p.ii.inum: p for p in encodings.patterns}
    members: dict[View, Definition] = {}
    views: dict[int, dict[tuple[int, int], Form]] = defaultdict(dict)
    pending_candidates: set[tuple[View, int, tuple[str, ...], bool, int]] = set()
    for i, pattern in records.items():
        record = pattern.ii
        opcode = encodings.opcodes[i]
        wiring = tuple(
            fields[o.lookupfn_name]
            if o.is_ntluf()
            else o.bits
            if o.type == "reg"
            else o.name
            for o in specs[i]
        )
        mnemonic = str(record.iclass)
        if "LOCKED" in (record.attributes or ()):
            mnemonic = mnemonic.removesuffix("_LOCK")
        optional = mnemonic != record.iclass or i in encodings.repeated
        if mnemonic.startswith(("REP_", "REPE_", "REPNE_")):
            mnemonic = mnemonic.split("_", 1)[1]
        elif record.iform_enum in {"SYSEXIT64", "SYSRET64"}:
            mnemonic = record.iform_enum.removesuffix("64") + "Q"
        elif record.iform_enum.endswith("_ZU") and (
            disasm := getattr(record, "disasm_intel", None)
        ):
            mnemonic = str(disasm).upper()
        else:
            mnemonic = {
                "BEXTR_XOP": "BEXTR",
                "CALL_NEAR": "CALL",
                "CMPSD_XMM": "CMPSD",
                "MOVSD_XMM": "MOVSD",
                "MOV_CR": "MOV",
                "MOV_DR": "MOV",
                "PEXTRW_SSE4": "PEXTRW",
                "PREFETCH_EXCLUSIVE": "PREFETCH",
                "RET_FAR": "RETF",
                "RET_NEAR": "RET",
                "SYSCALL_AMD": "SYSCALL",
                "SYSRET_AMD": "SYSRET",
                "VPEXTRW_C5": "VPEXTRW",
            }.get(mnemonic, mnemonic)
        flow = flow_control(record)
        mod = set(pattern.constraints.get("MOD", ()))
        rm_slot: tuple[bool, int] | None = None
        if mod == {3} and "RM" in wiring:
            rm_slot = (True, wiring.index("RM"))
        elif mod and mod <= {0, 1, 2} and "MEM0" in wiring:
            rm_slot = (False, wiring.index("MEM0"))
        ctxs = contexts(record)
        default_eosz = {
            idx["MODE"]: sz
            for idx, sz in sizes(record)
            if not idx.get("OSZ", 0) and not idx.get("REXW", 0)
        }
        if opcode.space:
            default_eosz = {
                m: min(
                    (idx.get("OSZ", 0), idx.get("REXW", 0), sz)
                    for idx, sz in ctxs
                    if idx["MODE"] == m
                )[2]
                for m in {idx["MODE"] for idx, _ in ctxs}
            }
        undoc = (
            "UNDOCUMENTED" in (record.attributes or ())
            or (mnemonic == "NOP" and opcode.map == 1 and opcode.byte == 0x18)
            or (
                mnemonic == "PREFETCHW"
                and set(pattern.constraints.get("REG", ())) == {3}
            )
        )
        calls = set(pattern_calls(record))
        no_ptr = any(o.name == "AGEN" for o in record.operands) or mnemonic in {
            "LGDT",
            "LIDT",
            "SGDT",
            "SIDT",
        }
        fmt_flags = (
            int(bool(calls & {"SIMM8", "SE_IMM8", "SIMMz"}))
            | (int("EVAPX_SCC" in calls) << 1)
            | (int(no_ptr) << 2)
            | (int("MEMDISPv" in calls) << 3)
            | (int(mnemonic in {"ENTER", "BOUND"}) << 4)
            | (int(mnemonic.startswith("FI")) << 5)
            | (
                int(
                    mnemonic
                    in {
                        "FADD",
                        "FMUL",
                        "FCOM",
                        "FCOMP",
                        "FSUB",
                        "FSUBR",
                        "FDIV",
                        "FDIVR",
                        "FLD",
                        "FST",
                        "FSTP",
                    }
                )
                << 6
            )
        )
        for indices, eosz in ctxs:
            mode = indices["MODE"]
            args = operands(record, pattern.constraints, indices, eosz, mode, opcode)
            label = code_name(record, pattern.constraints, indices, eosz, mode, opcode)
            if optional:
                label = mnemonic + label.removeprefix(record.iclass)
            form = Form(opcode, wiring, label)
            if views[i].setdefault((mode, eosz), form) != form:
                raise ValueError(f"Conflicting form label on {i}: {form}")
            view = (form, mode, eosz)
            def_mode = (1 << mode) if eosz == default_eosz[mode] else 0
            current = Definition(
                mnemonic,
                record.isa_set,
                opcode,
                args,
                1 << mode,
                flow,
                def_mode,
                undoc,
                fmt_flags,
                (1 << mode)
                if def_mode or not indices.get("OSZ") or indices.get("REXW")
                else 0,
            )
            if view not in members:
                members[view] = current
            else:
                prev = members[view]
                if (
                    replace(
                        prev,
                        operands=current.operands,
                        default_modes=current.default_modes,
                        undocumented=current.undocumented,
                        fmt_flags=current.fmt_flags,
                        plain_modes=current.plain_modes,
                    )
                    != current
                ):
                    raise ValueError(f"Conflicting instruction definitions: {view}")
                prev.operands = join_operands(prev.operands, current.operands)
                prev.default_modes |= current.default_modes
                prev.undocumented &= current.undocumented
                prev.fmt_flags |= current.fmt_flags
                prev.plain_modes |= current.plain_modes
            if rm_slot is not None:
                pending_candidates.add((view, i, wiring, rm_slot[0], rm_slot[1]))

    # A register and a memory view must be selected by the same non-address
    # fields, with all the other operands in the same positions.
    candidates: dict[tuple, dict[bool, set[tuple[View, int]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for view, i, wiring, is_reg, slot in pending_candidates:
        _, mode, eosz = view
        defn = members[view]
        args = defn.operands
        key = (
            defn.opcode,
            defn.mnemonic,
            defn.isa_set,
            defn.flow,
            mode,
            eosz,
            slot,
            wiring[:slot] + wiring[slot + 1 :],
            args[:slot] + args[slot + 1 :],
        )
        candidates[key][is_reg].add((view, i))

    pairs: dict[View, View] = {}
    for choices in candidates.values():
        for reg, i in choices.get(True, ()):
            a = records[i].constraints
            for mem, j in choices.get(False, ()):
                b = records[j].constraints
                if all(
                    a[k].keys() & b[k].keys() for k in (a.keys() & b.keys()) - {"MOD"}
                ):
                    if (
                        pairs.setdefault(reg, mem) != mem
                        or pairs.setdefault(mem, reg) != reg
                    ):
                        raise ValueError(f"Ambiguous r/m operand: {reg} / {mem}")
    groups: dict[tuple[Form, ...], Definition] = {}
    owner: dict[View, tuple[Form, ...]] = {}
    for view, member in members.items():
        if view in owner:
            continue
        form = view[0]
        other = pairs.get(view)
        if other is None:
            family = (form,)
            owner[view] = family
        else:
            reg, mem = (view, other) if "RM" in form.operands else (other, view)
            slot = reg[0].operands.index("RM")
            left, right = members[reg], members[mem]
            args = list(left.operands)
            args[slot] = replace(args[slot], memory=right.operands[slot])
            family = (reg[0], mem[0])
            member = replace(
                left,
                operands=tuple(args),
                default_modes=left.default_modes | right.default_modes,
                undocumented=left.undocumented and right.undocumented,
                fmt_flags=left.fmt_flags | right.fmt_flags,
                plain_modes=left.plain_modes | right.plain_modes,
            )
            owner[reg] = owner[mem] = family
        if family not in groups:
            groups[family] = replace(member)
        else:
            groups[family].operands = join_operands(
                groups[family].operands, member.operands
            )
            groups[family].modes |= member.modes
            groups[family].default_modes |= member.default_modes
            groups[family].undocumented &= member.undocumented
            groups[family].fmt_flags |= member.fmt_flags
            groups[family].plain_modes |= member.plain_modes

    labels = {}
    spellings: dict[str, list[tuple[Form, ...]]] = defaultdict(list)
    for family, member in groups.items():
        reg, *mem = family
        label = (
            rm_name(mem[0], member.operands[reg.operands.index("RM")])
            if mem
            else reg.name
        )
        labels[family] = label
        spellings[label].append(family)
    for label, forms in spellings.items():
        if len(forms) > 1:
            for form in forms:
                labels[form] = f"{label}_{form[0].opcode.byte:02X}"
    result = {labels[k]: v for k, v in groups.items()}
    if len(result) != len(groups):
        raise ValueError("Instruction names do not identify their encoding rules")
    variants = {
        i: {ctx: labels[owner[(f, *ctx)]] for ctx, f in vs.items()}
        for i, vs in views.items()
    }
    return result, variants, specs, fields


def join_operands(
    left: tuple[Operand, ...], right: tuple[Operand, ...]
) -> tuple[Operand, ...]:
    if left == right:
        return left
    merged = []
    for a, b in zip(left, right, strict=True):
        if replace(a, registers=b.registers, literal=b.literal) != b or any(
            x and y and x != y for x, y in zip(a.literal, b.literal, strict=True)
        ):
            raise ValueError(f"Conflicting operand definitions: {a} / {b}")
        literal = tuple(x or y for x, y in zip(a.literal, b.literal, strict=True))
        merged.append(replace(a, registers=a.registers | b.registers, literal=literal))
    return tuple(merged)


def rm_name(mem: Form, register: Operand) -> str:
    memory = register.memory
    assert memory is not None
    parts = mem.name.split("_")
    positions = [i for i, p in enumerate(parts) if p.startswith("MEM")]
    if len(positions) != 1:
        raise ValueError(f"Missing memory operand in encoding name: {mem}")
    (i,) = positions
    prefixes = {r.rstrip("0123456789") for r in register.registers}
    if len(prefixes) == 1 and all(r[-1].isdigit() for r in register.registers):
        bank = prefixes.pop() + "M"
    elif register.bits and register.bits != memory.bits:
        bank = f"R{register.bits}M"
    else:
        bank = "RM"
    parts[i] = bank + str(memory.bits) if memory.bits else bank
    return "_".join(parts)


def address_rules(
    encodings: Encodings, variants: dict, specs: dict, codes: dict[str, Definition]
) -> str:
    kinds = {}
    addr16: set[str] = set()
    for p in encodings.patterns:
        i = p.ii.inum
        ops = specs[i]
        mem = next((o for o in ops if o.name in {"MEM0", "AGEN"}), None)
        if mem is None:
            continue
        attrs = p.ii.attributes or ()
        slot = next(
            (j for j, o in enumerate(ops) if o.lookupfn_name == "A_GPR_R"), None
        )
        for (mode, _), code in variants[i].items():
            if mode == 0 and 1 in p.constraints.get("EASZ", (1, 2, 3)):
                addr16.add(code)
            if mem.name == "AGEN":
                kind = "Unsegmented"
            elif "INDEX_REG_IS_POINTER" in attrs:
                kind = "Base"
            elif "DWORD_INDICES" in attrs:
                kind = "Vector(4)"
            elif "QWORD_INDICES" in attrs:
                kind = "Vector(8)"
            elif "SPECIAL_AGEN_REQUIRED" in attrs and any(o.oc2 == "tv" for o in ops):
                kind = "Stride"
            elif "STACKPOP1" in attrs:
                dest = codes[code].operands[ops.index(mem)]
                kind = f"Pop({(dest.memory or dest).bits // 8})"
            else:
                kind = "Scalar"
            if kinds.setdefault(code, (kind, slot)) != (kind, slot):
                raise ValueError(f"Conflicting address rules: {code}")
    groups = defaultdict(list)
    for code, (kind, slot) in sorted(kinds.items()):
        addr32 = bool(codes[code].modes & 1) and code not in addr16
        if (kind, slot, addr32) != ("Scalar", None, False):
            groups[kind, slot, addr32].append(f"Code::{code}")
    arms = "\n".join(
        f"{' | '.join(group)} => (Kind::{kind},{'None' if slot is None else f'Some({slot})'},{str(addr32).lower()}),"
        for (kind, slot, addr32), group in groups.items()
    )
    return (
        "use super::address::Kind;\n"
        "pub(crate) fn address_rule(code: Code) -> (Kind, Option<usize>, bool) { match code {\n"
        + arms
        + "\n_ => (Kind::Scalar, None, false) } }"
    )


def assembly_sizes(
    encodings: Encodings, variants: dict, codes: dict[str, Definition]
) -> dict[tuple[str, int], int]:
    # Count the width of a stack item, independently of the immediate or displacement.
    widths: dict[tuple[str, int], int] = {}
    choices: dict[tuple[str, int], set[int]] = defaultdict(set)
    for pattern in encodings.patterns:
        r = pattern.ii
        if r.iclass != "LEAVE" and not any(
            a.startswith(("STACKPUSH", "STACKPOP")) for a in r.attributes or ()
        ):
            continue
        for (mode, eosz), name in variants[r.inum].items():
            if widths.setdefault((name, mode), eosz) != eosz:
                raise ValueError(f"Conflicting operand sizes: {name} {mode}")
            choices[codes[name].mnemonic, mode].add(eosz)
    variable = {op for (op, _), sizes in choices.items() if len(sizes) > 1}
    return {
        key: width
        for key, width in widths.items()
        if codes[key[0]].mnemonic in variable
    }


def stack_rules(
    agi: Any, encodings: Encodings, variants: dict, checks: dict[str, str]
) -> str:
    widths = {w.name.lower(): w.widths for w in agi.widths_list}
    rows = defaultdict(dict)
    for p in encodings.patterns:
        r = p.ii
        attrs = set(r.attributes or ())
        for (mode, eosz), code in variants[r.inum].items():
            rule = "Other"
            for o in r.operands:
                if o.name not in {"MEM0", "MEM1"}:
                    continue
                push, pop = "STACKPUSH" + o.name[-1], "STACKPOP" + o.name[-1]
                if not attrs.intersection((push, pop)):
                    continue
                size = int(widths[o.oc2.lower()][eosz]) // 8
                if r.iclass == "ENTER":
                    rule = f"Enter({size})"
                elif r.iclass == "RET_NEAR":
                    rule = f"Return({size})"
                elif r.iclass in {"CALL_FAR", "RET_FAR", "IRET", "IRETD", "IRETQ"}:
                    rule = f"Far({-size if r.iclass == 'CALL_FAR' else 3 * size // 5 if r.iclass.startswith('IRET') else size})"
                elif "FAR_XFER" in attrs or r.category == "RET":
                    rule = "Replace"
                else:
                    rule = f"Adjust({-size if push in attrs else size})"
            if (
                r.iclass
                in {
                    "LEAVE",
                    "UIRET",
                    "ERETS",
                    "ERETU",
                    "SYSENTER",
                    "SYSEXIT",
                }
                or r.category == "INTERRUPT"
            ):
                rule = "Replace"
            if r.iclass == "SYSCALL":
                rule = "SystemCall"
            elif r.iclass in {"INT", "INT1", "INT3"}:
                rule = "Interrupt"
            if rows[code].setdefault(mode, rule) != rule:
                raise ValueError(f"Conflicting stack sizes: {code} {mode}")
    groups = defaultdict(list)
    for code, modes in sorted(rows.items()):
        rule = next(iter(modes.values()))
        if len(set(modes.values())) > 1:
            cases = "".join(
                f"Bitness::Bits{16 << m}=>{v}," for m, v in modes.items() if v != rule
            )
            rule = f"match bitness {{{cases}_=>{rule}}}"
        if code in checks:
            rule = f"if e.permitted({checks[code]})==Some(false){{Unchanged}}else{{{rule}}}"
        if rule != "Other":
            groups[rule].append("Code::" + code)
    return (
        "pub(crate) fn stack_rule(e:super::Effects<'_>)->super::stack::StackRule {"
        "use super::{environment::When as W,stack::StackRule::*};let bitness=e.env.code;match e.instruction.code() {"
        + "".join(f"{'|'.join(group)}=>{rule}," for rule, group in groups.items())
        + "_=>Other}}"
    )


def write_tables(
    agi: Any,
    encodings: Encodings,
    codes: dict[str, Definition],
    variants: dict,
    specs: dict,
    fields: dict,
    cpuid: Path,
    output: Path,
) -> None:
    registers = sorted(
        agi.regs_info, key=lambda reg: (reg.rtype != "INVALID", reg.rtype, reg.ordinal)
    )
    register_names = [reg.name for reg in registers]
    register_ids = {name: index for index, name in enumerate(register_names)}
    classes = [
        "INVALID",
        *sorted({reg.rtype.upper() for reg in registers} - {"INVALID"}),
    ]
    mnemonics = [
        "INVALID",
        *sorted({code.mnemonic for code in codes.values()} - {"INVALID"}),
    ]
    mnemonic_ids = {name: index for index, name in enumerate(mnemonics)}
    documented_mnemonics = {
        code.mnemonic for code in codes.values() if not code.undocumented
    }

    def skip_code(code: Definition) -> bool:
        return code.undocumented and code.mnemonic in documented_mnemonics

    def code_tier(code: Definition) -> int:
        return (0, 1, 3, 2)[code.opcode.space]

    def imm_widths(code: Definition) -> tuple[int, ...]:
        return tuple(op.bits for op in code.operands if op.kind == "Immediate")

    names = [
        "INVALID",
        *sorted(
            codes,
            key=lambda name: (
                mnemonic_ids[codes[name].mnemonic],
                code_tier(codes[name]),
                int(skip_code(codes[name])),
                imm_widths(codes[name]),
                codes[name].opcode.map,
                codes[name].opcode.byte,
                name,
            ),
        ),
    ]
    targets = {
        c.mnemonic
        for c in codes.values()
        if any(o.kind == "Branch" for o in c.operands)
    }
    assert all(
        len(c.operands) == 1 and c.operands[0].kind != "Immediate"
        for c in codes.values()
        if c.mnemonic in targets
    )
    mnemonic_counts = [0] * len(mnemonics)
    for name in names[1:]:
        mnemonic_counts[mnemonic_ids[codes[name].mnemonic]] += 1
    mnemonic_offsets = [1]
    for cnt in mnemonic_counts:
        mnemonic_offsets.append(mnemonic_offsets[-1] + cnt)
    signatures = layout.signatures(codes)
    widths_by_name = {}
    for register in registers:
        if register.width == "NA":
            widths = [0, 0, 0]
        elif "/" in register.width:
            low, high = map(int, register.width.split("/"))
            widths = [low, low, high]
        else:
            widths = [int(register.width)] * 3
        widths_by_name[register.name] = widths
    output.mkdir(parents=True, exist_ok=True)
    checks = effects.entry_checks(encodings, variants)
    flags = flag_rules(encodings, variants, codes, names, checks, output / "flags.rs")
    predicates = memory.generate(
        agi, encodings, variants, specs, codes, names, checks, output / "memory.rs"
    )
    effects.registers(
        agi,
        encodings,
        variants,
        specs,
        codes,
        names,
        widths_by_name,
        flags,
        predicates,
        checks,
        output / "effects.rs",
    )
    dec_dyn = importlib.import_module("dec_dyn")

    @cache
    def table_for(name: str):
        return dec_dyn._gen_cdict(agi, name, encodings.state_space)

    code_ids = {name: index for index, name in enumerate(names)}
    vex_forms, vex_spelling = vex.generate(
        encodings,
        variants,
        specs,
        fields,
        register_ids,
        table_for,
        signatures,
        code_ids,
        output / "vex.rs",
    )
    legacy_forms, legacy_spelling = legacy.generate(
        agi,
        encodings,
        variants,
        specs,
        fields,
        register_ids,
        table_for,
        signatures,
        names,
        output / "legacy.rs",
    )
    evex_forms, tuple_sizes, evex_spelling = evex.generate(
        agi,
        encodings,
        variants,
        specs,
        fields,
        register_ids,
        table_for,
        signatures,
        code_ids,
        output / "evex.rs",
    )
    spellings = legacy_spelling | vex_spelling | evex_spelling
    vex_offset = max(legacy_forms.values())
    evex_offset = vex_offset + max(vex_forms.values())
    encoders = (
        legacy_forms
        | {code: vex_offset + index for code, index in vex_forms.items()}
        | {code: evex_offset + index for code, index in evex_forms.items()}
    )
    isa_sets = [
        "INVALID",
        *sorted({code.isa_set for code in codes.values()} - {"INVALID"}),
    ]
    cpu.generate(cpuid, isa_sets, codes, identifiers, output / "cpu.rs")
    mnemonic_set = set(mnemonics)
    cond_arms = []
    fcmov_conds = {
        "Overflow": (),
        "NoOverflow": (),
        "Below": ("FCMOVB",),
        "AboveOrEqual": ("FCMOVNB",),
        "Equal": ("FCMOVE",),
        "NotEqual": ("FCMOVNE",),
        "BelowOrEqual": ("FCMOVBE",),
        "Above": ("FCMOVNBE",),
        "Sign": (),
        "NoSign": (),
        "Parity": ("FCMOVU",),
        "NoParity": ("FCMOVNU",),
        "Less": (),
        "GreaterOrEqual": (),
        "LessOrEqual": (),
        "Greater": (),
    }
    for suffix, variant in (
        ("O", "Overflow"),
        ("NO", "NoOverflow"),
        ("B", "Below"),
        ("NB", "AboveOrEqual"),
        ("Z", "Equal"),
        ("NZ", "NotEqual"),
        ("BE", "BelowOrEqual"),
        ("NBE", "Above"),
        ("S", "Sign"),
        ("NS", "NoSign"),
        ("P", "Parity"),
        ("NP", "NoParity"),
        ("L", "Less"),
        ("NL", "GreaterOrEqual"),
        ("LE", "LessOrEqual"),
        ("NLE", "Greater"),
    ):
        group = [
            f"Self::{m}"
            for m in (
                *(
                    f"{p}{suffix}"
                    for p in ("J", "CMOV", "CFCMOV", "SET", "SETZU", "CCMP", "CTEST")
                ),
                f"CMP{suffix}XADD",
                *fcmov_conds[variant],
            )
            if m in mnemonic_set
        ]
        cond_arms.append(f"{' | '.join(group)} => Some(Condition::{variant}),")
    text = [
        "use super::metadata::{Access, Bitness, Condition, Encoding, FlowControl, Opcode, OperandLayout, OperandInfo, OperandKind, OperandSpec, Slot};",
        "use super::{Error, Instruction, Operand};",
        "pub(crate) mod cpu;",
        "pub(crate) mod evex;",
        "pub(crate) mod effects;",
        "pub(crate) mod flags;",
        "pub(crate) mod legacy;",
        "pub(crate) mod memory;",
        "pub(crate) mod vex;",
        identifiers("Code", names, names),
        layout.emit(names, signatures, mnemonic_offsets),
        address_rules(encodings, variants, specs, codes),
        stack_rules(agi, encodings, variants, checks),
        leaves.table_rules(codes, checks, effects.ACCESS),
        identifiers(
            "Register", register_names, [reg.display_str.lower() for reg in registers]
        ),
        identifiers("RegisterClass", classes, classes),
        identifiers("Mnemonic", mnemonics, [name.lower() for name in mnemonics]),
        "impl Mnemonic {pub const fn takes_target(self)->bool {matches!(self,"
        + "|".join(f"Self::{op}" for op in sorted(targets))
        + ")}}",
        "impl Mnemonic { pub const fn condition(self) -> Option<Condition> { match self { "
        + " ".join(cond_arms)
        + " _ => None } } }",
        identifiers("IsaSet", isa_sets, isa_sets),
    ]
    reg_classes = []
    reg_indices = []
    class_counts = defaultdict(int)
    reg_widths = []
    reg_enclosing = []
    for register in registers:
        enclosing32 = register.max_enclosing_reg_32 or register.max_enclosing_reg
        reg_classes.append(f"RegisterClass::{identifier(register.rtype)}")
        reg_indices.append(class_counts[register.rtype])
        class_counts[register.rtype] += 1
        reg_widths.append(str(widths_by_name[register.name]))
        reg_enclosing.append(
            f"[Register::{enclosing32}, Register::{register.max_enclosing_reg}]"
        )
    text.extend(
        [
            f"pub(crate) static REGISTER_CLASSES: [RegisterClass; {len(registers)}] = ["
            + ", ".join(reg_classes)
            + "];",
            f"pub(crate) static REGISTER_INDICES: [u8; {len(registers)}] = {reg_indices};",
            f"pub(crate) static REGISTER_WIDTHS: [[u16; 3]; {len(registers)}] = ["
            + ", ".join(reg_widths)
            + "];",
            f"pub(crate) static REGISTER_ENCLOSING: [[Register; 2]; {len(registers)}] = ["
            + ", ".join(reg_enclosing)
            + "];",
        ]
    )
    if len(classes) > 32:
        raise ValueError(f"RegisterClass mask overflow: {len(classes)}")
    class_ids = {name: i for i, name in enumerate(classes)}
    reg_class_bits = {
        reg.name: 1 << class_ids[identifier(reg.rtype)] for reg in registers
    }
    constants: list[int] = []
    literal_forms: dict[tuple, int] = {(): 0}
    register_sets: list[frozenset[str]] = [frozenset()]
    sequences: dict[tuple[Operand, ...], int] = {(): 0}
    spec_rows: list[str] = []
    alternatives: dict[tuple[Operand, ...], int] = {}
    operand_rows: list[str] = []
    mnemonic_rows = ["Mnemonic::INVALID"]
    isa_rows = ["IsaSet::INVALID"]
    flow_rows = ["FlowControl::Invalid"]
    opcode_rows = [
        "Opcode { encoding: Encoding::Legacy, map: 0, byte: 0, variable_bits: 0 }"
    ]
    sizes = assembly_sizes(encodings, variants, codes)
    size_groups = defaultdict(list)
    sized_names = defaultdict(set)
    for (name, mode), width in sizes.items():
        size_groups[width].append(f"(Code::{name},Bits{16 << mode})")
        sized_names[width].add(codes[name].mnemonic)
    text.append(
        "pub(crate) fn assembly_size(code:Code, bits:super::Bitness)->Option<super::Bitness>{use super::Bitness::*; match (code,bits){"
    )
    for width, group in sorted(size_groups.items()):
        text.append(f"{'|'.join(sorted(group))}=>Some(Bits{8 << width}),")
    text.append("_=>None}}")
    text.append(
        "impl Mnemonic {pub(super) const fn accepts_size(self,size:super::Bitness)->bool{match size{"
    )
    for width, group in sorted(sized_names.items()):
        choices = "|".join(f"Self::{op}" for op in sorted(group))
        text.append(f"super::Bitness::Bits{8 << width}=>matches!(self,{choices}),")
    text.append("}}}")
    mode_rows = ["0"]
    select_rows = ["1"]
    encoder_rows = ["0"]
    encoder_bits = max(encoders.values()).bit_length()
    operand_list_rows = ["(0, 0)"]
    value_slots = 0
    operand_slots = max(len(code.operands) for code in codes.values())
    register_slots = max(
        index + 1
        for code in codes.values()
        for index, operand in enumerate(code.operands)
        if operand.kind == "Register"
    )
    mem_pairs: dict[tuple[int, int], int] = {(0, 0): 0}
    memory_size_rows = ["0"]
    class_masks: dict[tuple[int, ...], int] = {(0,) * operand_slots: 0}
    reg_class_rows = ["0"]
    for name in names[1:]:
        code = codes[name]
        value_slots = max(
            value_slots,
            sum(
                operand.kind != "Register" or operand.memory is not None
                for operand in code.operands
            ),
        )
        literals = tuple(
            (op.bits, tuple(w or next(filter(None, op.literal)) for w in op.literal))
            for op in code.operands
            if op.literal
        )
        literal_form = literal_forms.setdefault(literals, len(literal_forms))
        operands = tuple(
            replace(op, literal=()) if op.literal else op for op in code.operands
        )
        if operands not in sequences:
            sequences[operands] = len(spec_rows)
            for operand in operands:
                forms = (
                    (operand,)
                    if operand.memory is None
                    else (replace(operand, memory=None), operand.memory)
                )
                if forms not in alternatives:
                    alternatives[forms] = len(operand_rows)
                    for form in forms:
                        if form.registers not in register_sets:
                            register_sets.append(form.registers)
                        constant = 0
                        if form.constant is not None:
                            if form.constant not in constants:
                                constants.append(form.constant)
                            constant = constants.index(form.constant) + 1
                        operand_rows.append(
                            f"OperandInfo {{ kind: OperandKind::{form.kind}, access: Access::{form.access}, "
                            f"bit_size: {form.bits}, element_size: {form.element_bits}, "
                            f"register_set: {register_sets.index(form.registers)}, constant: {constant}, "
                            f"register_count: {form.count}, merging: {str(form.masking != 'None').lower()} }}"
                        )
                spec_rows.append(
                    f"OperandSpec {{ first: {alternatives[forms]}, count: {len(forms)} }}"
                )
        base_mem = 0
        slot_masks = [0] * operand_slots
        for index, operand in enumerate(code.operands):
            if operand.kind == "Memory":
                base_mem = operand.bits // 8
            elif operand.memory is not None:
                base_mem = operand.memory.bits // 8
            if operand.kind == "Register":
                mask = 0
                for reg_name in operand.registers:
                    mask |= reg_class_bits[reg_name]
                slot_masks[index] = mask
        normal, broadcast = tuple_sizes.get(name, (0, 0))
        mem_pair = (base_mem or normal, broadcast)
        memory_size_rows.append(str(mem_pairs.setdefault(mem_pair, len(mem_pairs))))
        reg_class_rows.append(
            str(class_masks.setdefault(tuple(slot_masks), len(class_masks)))
        )
        encoding = ("Legacy", "Vex", "Evex", "Xop")[code.opcode.space]
        mnemonic_rows.append(f"Mnemonic::{identifier(code.mnemonic)}")
        isa_rows.append(f"IsaSet::{identifier(code.isa_set)}")
        flow_rows.append(f"FlowControl::{code.flow}")
        opcode_rows.append(
            f"Opcode {{ encoding: Encoding::{encoding}, map: {code.opcode.map}, "
            f"byte: {code.opcode.byte}, variable_bits: {code.opcode.variable_bits} }}"
        )
        # The upper mode bits exclude alternatives that change an implicit stack width.
        implicit = sum(1 << mode for mode in range(3) if (name, mode) in sizes)
        defaults = code.modes & (~implicit | code.default_modes)
        mode_rows.append(str(code.modes | (defaults << 3)))
        non_default = (code.modes & ~code.default_modes) & 7
        select_rows.append(
            str(int(skip_code(code)) | (non_default << 1) | (code_tier(code) << 4))
        )
        encoder_rows.append(str(encoders[name] | (literal_form << encoder_bits)))
        operand_list_rows.append(f"({sequences[operands]}, {len(operands)})")
    if len(mem_pairs) > 256 or len(class_masks) > 256:
        raise ValueError(
            f"Lookup palette overflow: mem_pairs={len(mem_pairs)} class_masks={len(class_masks)}"
        )
    mem_buckets: dict[tuple, set[int]] = defaultdict(set)
    mem_keys_by_code: dict[str, list[tuple]] = {}
    for name in names[1:]:
        code = codes[name]
        if not any(
            op.kind == "Memory" or op.memory is not None for op in code.operands
        ):
            continue
        base_mem = 0
        for op in code.operands:
            if op.kind == "Memory":
                base_mem = op.bits // 8
            elif op.memory is not None:
                base_mem = op.memory.bits // 8
        unb = base_mem or tuple_sizes.get(name, (0, 0))[0]
        mem_slots = tuple(
            "Memory" if (op.kind == "Memory" or op.memory is not None) else op.kind
            for op in code.operands
        )
        mem_rc = tuple(
            0
            if (op.kind != "Register" or op.memory is not None)
            else sum(reg_class_bits[r] for r in op.registers)
            for op in code.operands
        )
        tier = code_tier(code)
        for mode in range(3):
            if code.modes & (1 << mode):
                key = (code.mnemonic, tier, mode, mem_slots, mem_rc)
                mem_buckets[key].add(unb)
                mem_keys_by_code.setdefault(name, []).append(key)
    fmt_rows = ["0"]
    gpr_classes = sum(
        1 << index for cls, index in class_ids.items() if cls.startswith("GPR")
    )
    plain_modes: dict[tuple, int] = defaultdict(int)
    for code in codes.values():
        plain_modes[code.mnemonic, code.opcode] |= code.plain_modes
    implicit_sizes: dict[int, list[str]] = defaultdict(list)
    for name in names[1:]:
        code = codes[name]
        modes = code.modes & ~code.plain_modes if code.opcode.space == 0 else 0
        if code.mnemonic not in {"PUSHA", "POPA", "PUSHF", "POPF", "IRET"}:
            modes &= plain_modes[code.mnemonic, code.opcode]
        if modes and not any(
            (
                op.registers
                and any(reg_class_bits[r] & gpr_classes for r in op.registers)
            )
            or (
                op.kind == "Memory"
                and op.bits in {8, 16, 32, 48, 64, 80, 128, 256, 512}
            )
            for op in code.operands
        ):
            implicit_sizes[modes].append("Code::" + name)
        att_mem_suffix = (
            code.fmt_flags & 0x60 == 0
            and code.mnemonic not in {"MOVSX", "MOVZX", "MOVSXD", "CALL_FAR", "JMP_FAR"}
            and any(len(mem_buckets[k]) > 1 for k in mem_keys_by_code.get(name, ()))
        )
        fmt_rows.append(str(code.fmt_flags | (int(att_mem_suffix) << 7)))
    text.append(
        "pub(crate) fn implicit_osz(code:Code, bits:super::Bitness)->bool { let modes:u8=match code{"
    )
    for modes, group in implicit_sizes.items():
        text.append(f"{' | '.join(group)}=>{modes},")
    text.append("_=>0 }; modes & (1 << bits as u8) != 0 }")
    words = (len(registers) + 63) // 64
    bitmaps = []
    for group in register_sets:
        bitmap = [0] * words
        for register in group:
            index = register_ids[register]
            bitmap[index // 64] |= 1 << (index % 64)
        bitmaps.append(str(bitmap))
    count = len(names)
    encoder_type = next(
        w for w in (16, 32) if (len(literal_forms) - 1).bit_length() + encoder_bits <= w
    )
    literal_rows = [
        "["
        + ",".join(
            f"Literal {{ field:{field}, widths:{list(widths)} }}"
            for field, widths in form
        )
        + "]"
        for form in literal_forms
    ]
    text.extend(
        [
            f"pub(crate) const OPERAND_SLOTS: usize = {operand_slots};",
            f"pub(crate) const REGISTER_SLOTS: usize = {register_slots};",
            f"pub(crate) const VALUE_SLOTS: usize = {value_slots};",
            f"pub(crate) static FMT_FLAGS: [u8; {count}] = ["
            + ", ".join(fmt_rows)
            + "];",
            f"pub(crate) static MEMORY_SIZE_PAIRS: [(u16, u16); {len(mem_pairs)}] = ["
            + ", ".join(f"({a}, {b})" for a, b in mem_pairs)
            + "];",
            f"pub(crate) static MEMORY_SIZES: [u8; {count}] = ["
            + ", ".join(memory_size_rows)
            + "];",
            f"pub(crate) static REG_CLASS_MASKS: [[u32; {operand_slots}]; {len(class_masks)}] = ["
            + ", ".join(str(list(m)) for m in class_masks)
            + "];",
            f"pub(crate) static REG_CLASS_IDS: [u8; {count}] = ["
            + ", ".join(reg_class_rows)
            + "];",
            f"pub(crate) static REGISTER_SETS: [[u64; {words}]; {len(bitmaps)}] = ["
            + ",\n".join(bitmaps)
            + "];",
            f"pub(crate) static CONSTANTS: [u64; {len(constants)}] = {constants};",
            "use super::encoder::Literal;",
            f"pub(crate) const ENCODER_BITS: u32 = {encoder_bits};",
            f"pub(crate) static SPELLINGS:[u{8 if max(spellings.values()) < 256 else 16};{count}]={[spellings.get(name, 0) for name in names]};",
            f"pub(crate) static LITERALS: [&[Literal]; {len(literal_rows)}] = [&"
            + ",&".join(literal_rows)
            + "];",
            f"pub(crate) static OPERANDS: [OperandInfo; {len(operand_rows)}] = ["
            + ",\n".join(operand_rows)
            + "];",
            f"pub(crate) static OPERAND_SPECS: [OperandSpec; {len(spec_rows)}] = ["
            + ",\n".join(spec_rows)
            + "];",
            f"pub(crate) static MNEMONICS: [Mnemonic; {count}] = ["
            + ", ".join(mnemonic_rows)
            + "];",
            f"pub(crate) static ISA_SETS: [IsaSet; {count}] = ["
            + ", ".join(isa_rows)
            + "];",
            f"pub(crate) static FLOWS: [FlowControl; {count}] = ["
            + ", ".join(flow_rows)
            + "];",
            f"pub(crate) static OPCODES: [Opcode; {count}] = ["
            + ",\n".join(opcode_rows)
            + "];",
            f"pub(crate) static MNEMONIC_OFFSETS: [u16; {len(mnemonic_offsets)}] = ["
            + ", ".join(map(str, mnemonic_offsets))
            + "];",
            f"pub(crate) static SELECT_FLAGS: [u8; {count}] = ["
            + ", ".join(select_rows)
            + "];",
            f"pub(crate) static MODES: [u8; {count}] = [" + ", ".join(mode_rows) + "];",
            f"pub(crate) static ENCODERS: [u{encoder_type}; {count}] = ["
            + ", ".join(encoder_rows)
            + "];",
            f"pub(crate) static OPERAND_LISTS: [(u16, u8); {count}] = ["
            + ", ".join(operand_list_rows)
            + "];",
        ]
    )
    (output / "mod.rs").write_text("\n".join(text))
    print(f"Generated {len(codes)} instruction forms and {len(registers)} registers")


def generate(source: Path, mbuild: Path, output: Path) -> None:
    sys.path[:0] = [str(source / "pysrc"), str(mbuild)]
    with tempfile.TemporaryDirectory(prefix="niceasm-") as temporary:
        agi = load(source, Path(temporary))
        encodings = Encodings.read(agi)
        codes, variants, specs, fields = definitions(agi, encodings)
        write_tables(
            agi,
            encodings,
            codes,
            variants,
            specs,
            fields,
            source / "obj/dgen/all-cpuid.txt",
            output,
        )
