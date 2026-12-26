import importlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

from . import (
    effects,
)
from .encoding import Encodings, Form, Opcode, pattern_calls, register_fields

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


@dataclass(frozen=True)
class Flow:
    kind: str
    conditional: bool = False


@dataclass
class Definition:
    mnemonic: str
    isa_set: str
    opcode: Opcode
    operands: tuple[Operand, ...]
    modes: int
    flow: Flow
    default_modes: int = 0
    noncanonical: bool = True
    fmt_flags: int = 0
    plain_modes: int = 0


def flow_control(record: Any) -> Flow:
    match record.iclass:
        case "XBEGIN":
            return Flow("TransactionBegin")
        case "XEND":
            return Flow("TransactionEnd")
        case "XABORT":
            return Flow("TransactionAbort")
        case "VMCALL" | "VMMCALL" | "SEAMCALL" | "TDCALL":
            return Flow("SystemCall")
        case "SEAMRET":
            return Flow("SystemReturn")
        case "IRET" | "IRETD" | "IRETQ" | "UIRET" | "ERETS" | "ERETU":
            return Flow("ExceptionReturn")
        case (
            "VMGEXIT"
            | "VMLAUNCH"
            | "VMRESUME"
            | "VMRUN"
            | "ENCLU"
            | "GETSEC"
            | "SKINIT"
        ):
            return Flow("ContextSwitch")
        case "HLT":
            return Flow("Halt")
        case "UD0" | "UD1" | "UD2" | "UDB":
            return Flow("Exception")
        case "BOUND" | "BNDCL" | "BNDCN" | "BNDCU":
            return Flow("Exception", True)
    indirect = "INDIRECT_BRANCH" in (record.attributes or ())
    match record.category:
        case "CALL":
            return Flow("IndirectCall" if indirect else "DirectCall")
        case "UNCOND_BR":
            return Flow("IndirectJump" if indirect else "DirectJump")
        case "COND_BR":
            return Flow("DirectJump", True)
        case "SYSCALL":
            return Flow("SystemCall")
        case "SYSRET":
            return Flow("SystemReturn")
        case "RET":
            return Flow("Return")
        case "INTERRUPT":
            return Flow("Interrupt", record.iclass == "INTO")
        case _:
            return Flow("Next")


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


# KNL replaces these forms, which remain available by explicit Code.
REPLACED = {"PREFETCH_RESERVED_0F0Dr2"}


def load(source: Path, output: Path, data: Callable[[str], Path]) -> Any:
    generator = importlib.import_module("generator")
    map_info = importlib.import_module("map_info_rdr")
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
        setattr(options, key, str(data(filename)))
    agi = generator.all_generator_info_t(options)
    agi.map_info = map_info.read_file(data("all-map-descriptions.txt"))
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
    agi.common.state_bits = generator.read_state_spec(data("all-state.txt"))
    agi.common.state_space = generator.compute_state_space(agi.common.state_bits)
    lines = []
    for filename in (
        "all-dec-spine.txt",
        "all-dec-patterns.txt",
        "all-dec-instructions.txt",
    ):
        lines.extend(data(filename).read_text().splitlines())
    for filename in ("base.xed.txt", "amd.xed.txt", "padlock.xed.txt"):
        lines.extend(Path(__file__).with_name(filename).read_text().splitlines())
    lines = generator.process_continuations(lines)
    lines = [line for line in lines if generator.no_comments(line).strip()]
    while lines:
        lines = generator.read_input(agi, lines)
    for info in agi.generator_list:
        for name in REPLACED:
            info.parser_output.deleted_unames.pop(name, None)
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
        noncanonical = (
            record.uname in REPLACED
            or "UNDOCUMENTED" in (record.attributes or ())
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
            | (int("SCC" in pattern.constraints) << 1)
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
                noncanonical,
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
                        noncanonical=current.noncanonical,
                        fmt_flags=current.fmt_flags,
                        plain_modes=current.plain_modes,
                    )
                    != current
                ):
                    raise ValueError(f"Conflicting instruction definitions: {view}")
                prev.operands = join_operands(prev.operands, current.operands)
                prev.default_modes |= current.default_modes
                prev.noncanonical &= current.noncanonical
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
                noncanonical=left.noncanonical and right.noncanonical,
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
            groups[family].noncanonical &= member.noncanonical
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
