import importlib
import json
import sys
import tempfile
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

from .x86_decode import generate as generate_decoder


@dataclass(frozen=True)
class Operand:
    kind: str
    access: str
    bits: int
    element_bits: int
    registers: frozenset[str]
    constant: int | None
    count: int


@dataclass
class Definition:
    mnemonic: str
    isa_set: str
    encoding: str
    operands: tuple[Operand, ...]
    modes: int
    repeat: int


def matches(bits: Any, values: dict[str, int]) -> bool:
    for bit in bits:
        if bit.is_operand_decider() and bit.token in values:
            equal = values[bit.token] == bit.requirement
            if (bit.test == "eq" and not equal) or (bit.test == "ne" and equal):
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
    strings = ", ".join(json.dumps(value) for value in displays)
    return f"""
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct {name}(pub(crate) u{bits});
impl {name} {{
    {constants}
    pub fn name(self) -> &'static str {{
        static NAMES: [&str; {len(names)}] = [{strings}];
        NAMES[self.0 as usize]
    }}
    pub fn all() -> impl ExactSizeIterator<Item = Self> {{
        (0..{len(names)}).map(|index| Self(index as u{bits}))
    }}
}}
impl std::fmt::Debug for {name} {{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {{
        f.write_str(self.name())
    }}
}}
"""


def definitions(
    agi: Any,
) -> tuple[
    dict[str, Definition],
    dict[int, dict[tuple[int, int], str]],
    dict[int, tuple[Any, ...]],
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
            )
        )
        for info in agi.generator_list
        for record in info.parser_output.instructions
        if hasattr(record, "iclass")
    }
    access = {
        "r": "Read",
        "w": "Write",
        "rw": "ReadWrite",
        "cr": "ConditionalRead",
        "cw": "ConditionalWrite",
        "rcw": "ReadConditionalWrite",
        "crw": "ConditionalReadWrite",
    }

    @cache
    def size_table(sequence: tuple[str, ...]) -> list[tuple[dict[str, int], int]]:
        table = ild_nt.gen_nt_seq_lookup(agi, list(sequence), "EOSZ")
        return [(indices, int(value, 0)) for indices, value in table.values]

    @cache
    def contexts(record: Any) -> tuple[tuple[dict[str, int], int], ...]:
        sequence = tuple(
            ild_eosz.get_eosz_nt_seq(record.ipattern_input.split(), binding_names)
        )
        return tuple(
            (indices, eosz)
            for indices, eosz in size_table(sequence)
            if matches(record.ipattern.bits, dict(indices, EOSZ=eosz))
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

    @cache
    def register_values(name: str, eosz: int, mode: int) -> frozenset[str]:
        result: set[str] = set()
        info = agi.generator_dict[name]
        values = {"EOSZ": eosz, "MODE": mode}
        for rule in info.parser_output.instructions:
            if not matches(rule.ipattern.bits, values):
                continue
            for operand in rule.operands:
                if operand.name == "OUTREG":
                    if operand.type == "reg":
                        result.add(operand.bits.removeprefix("XED_REG_"))
                    elif operand.type == "nt_lookup_fn":
                        result.update(
                            register_values(operand.lookupfn_name, eosz, mode)
                        )
                elif operand.is_ntluf():
                    result.update(register_values(operand.lookupfn_name, eosz, mode))
            for bit in rule.ipattern.bits:
                if bit.is_nonterminal():
                    result.update(register_values(bit.nonterminal_name(), eosz, mode))
        return frozenset(result - {"INVALID", "ERROR"})

    def width_code(operand: Any) -> str | None:
        if operand.oc2:
            return str(operand.oc2).lower()
        if operand.type == "nt_lookup_fn":
            return agi.extra_widths_nt.get(operand.lookupfn_name)
        if operand.type == "reg":
            return agi.extra_widths_reg.get(operand.bits.removeprefix("XED_REG_"))
        return agi.extra_widths_imm_const.get(operand.name)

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

    def operands(record: Any, eosz: int, mode: int) -> tuple[Operand, ...]:
        result: list[Operand] = []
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
            registers: frozenset[str] = frozenset()
            if operand.name.startswith("REG"):
                kind = "Register"
                if operand.type == "reg":
                    registers = frozenset([operand.bits.removeprefix("XED_REG_")])
                else:
                    registers = register_values(operand.lookupfn_name, eosz, mode)
                if not registers:
                    raise ValueError(f"Empty register set: {record.iform_enum}")
            else:
                if operand.name.startswith("MEM"):
                    kind = "Memory"
                elif operand.name == "AGEN":
                    kind = "Address"
                elif operand.name.startswith("IMM"):
                    kind = "Immediate"
                    if operand.bits.startswith("0x"):
                        constant = int(operand.bits, 0)
                elif operand.name in {"RELBR", "ABSBR"}:
                    kind = "Branch"
                elif operand.name == "PTR":
                    kind = "FarBranch"
                else:
                    raise ValueError(f"Unexpected operand: {operand}")
            result.append(
                Operand(
                    kind,
                    access[operand.rw],
                    size,
                    element_size,
                    registers,
                    constant,
                    max(1, operand.multireg) if kind == "Register" else 0,
                )
            )
        return tuple(result)

    def code_name(record: Any, eosz: int, mode: int) -> str:
        name = record.iform_enum
        if not scalable_operands(record):
            return identifier(name)
        parts = name.split("_")
        changed = False
        for index, part in enumerate(parts):
            for operand in record.operands:
                if (
                    operand.is_ntluf()
                    and part == operand.lookupfn_name_base
                    and generator.look_for_scalable_nt(agi, operand.lookupfn_name)
                ):
                    registers = register_values(operand.lookupfn_name, eosz, mode)
                    if len(registers) == 1:
                        parts[index] = next(iter(registers))
                        changed = True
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

    result: dict[str, Definition] = {}
    variants: dict[int, dict[tuple[int, int], str]] = {}
    for info in agi.generator_list:
        for record in info.parser_output.instructions:
            if not hasattr(record, "iclass"):
                continue
            encoding = "Legacy"
            for bit in record.ipattern.bits:
                if (
                    bit.is_operand_decider()
                    and bit.token == "VEXVALID"
                    and bit.test == "eq"
                ):
                    encoding = {0: "Legacy", 1: "Vex", 2: "Evex", 3: "Xop"}[
                        bit.requirement
                    ]
            mnemonic = record.iclass
            repeat = 0
            for prefix, value in (("REP_", 1), ("REPE_", 1), ("REPNE_", 2)):
                if mnemonic.startswith(prefix):
                    mnemonic = mnemonic.removeprefix(prefix)
                    repeat = value
                    break
            for indices, eosz in contexts(record):
                current = Definition(
                    mnemonic,
                    record.isa_set,
                    encoding,
                    operands(record, eosz, indices["MODE"]),
                    1 << indices["MODE"],
                    repeat,
                )
                name = code_name(record, eosz, indices["MODE"])
                variants.setdefault(record.inum, {})[indices["MODE"], eosz] = name
                if name not in result:
                    result[name] = current
                    continue
                previous = result[name]
                if len(previous.operands) != len(current.operands):
                    raise ValueError(
                        f"Conflicting operand counts: {name}: {previous} / {current}"
                    )
                merged = tuple(
                    replace(left, registers=left.registers | right.registers)
                    for left, right in zip(
                        previous.operands, current.operands, strict=True
                    )
                )
                if replace(previous, operands=merged, modes=current.modes) != replace(
                    current, operands=merged
                ):
                    raise ValueError(f"Conflicting instruction definitions: {name}")
                for left, right in zip(
                    previous.operands, current.operands, strict=True
                ):
                    if replace(left, registers=right.registers) != right:
                        raise ValueError(
                            f"Conflicting operand definitions: {name}: {left} / {right}"
                        )
                previous.operands = merged
                previous.modes |= current.modes
    return result, variants, specs


def emit(
    agi: Any, codes: dict[str, Definition], output: Path
) -> tuple[list[str], dict[str, int]]:
    registers = sorted(
        agi.regs_info, key=lambda reg: (reg.rtype != "INVALID", reg.rtype, reg.ordinal)
    )
    register_names = [reg.name for reg in registers]
    register_ids = {name: index for index, name in enumerate(register_names)}
    classes = [
        "INVALID",
        *sorted({reg.rtype.upper() for reg in registers} - {"INVALID"}),
    ]
    names = ["INVALID", *sorted(codes)]
    mnemonics = [
        "INVALID",
        *sorted({code.mnemonic for code in codes.values()} - {"INVALID"}),
    ]
    isa_sets = [
        "INVALID",
        *sorted({code.isa_set for code in codes.values()} - {"INVALID"}),
    ]
    text = [
        "use super::metadata::{Access, CodeData, Encoding, OperandInfo, OperandKind, RegisterData};",
        "pub(crate) mod decode;",
        identifiers("Code", names, names),
        identifiers(
            "Register", register_names, [reg.display_str.lower() for reg in registers]
        ),
        identifiers("RegisterClass", classes, classes),
        identifiers("Mnemonic", mnemonics, [name.lower() for name in mnemonics]),
        identifiers("IsaSet", isa_sets, isa_sets),
    ]
    register_rows = []
    for register in registers:
        if register.width == "NA":
            widths = [0, 0, 0]
        elif "/" in register.width:
            low, high = map(int, register.width.split("/"))
            widths = [low, low, high]
        else:
            widths = [int(register.width)] * 3
        enclosing32 = register.max_enclosing_reg_32 or register.max_enclosing_reg
        register_rows.append(
            f"RegisterData {{ class: RegisterClass::{identifier(register.rtype)}, widths: {widths}, "
            f"enclosing: [Register::{enclosing32}, Register::{register.max_enclosing_reg}] }}"
        )
    text.append(
        f"pub(crate) static REGISTERS: [RegisterData; {len(register_rows)}] = ["
        + ",\n".join(register_rows)
        + "];"
    )
    constants: list[int] = []
    register_sets: list[frozenset[str]] = [frozenset()]
    sequences: dict[tuple[Operand, ...], int] = {(): 0}
    operand_rows: list[str] = []
    code_rows = [
        "CodeData { mnemonic: Mnemonic::INVALID, isa_set: IsaSet::INVALID, operands: 0, "
        "operand_count: 0, encoding: Encoding::Legacy, modes: 0, repeat: 0 }"
    ]
    value_slots = 0
    operand_slots = max(len(code.operands) for code in codes.values())
    register_slots = max(
        index + 1
        for code in codes.values()
        for index, operand in enumerate(code.operands)
        if operand.kind == "Register"
    )
    for name in names[1:]:
        code = codes[name]
        value_slots = max(
            value_slots,
            sum(operand.kind != "Register" for operand in code.operands),
        )
        if code.operands not in sequences:
            sequences[code.operands] = len(operand_rows)
            for operand in code.operands:
                if operand.registers not in register_sets:
                    register_sets.append(operand.registers)
                constant = 0
                if operand.constant is not None:
                    if operand.constant not in constants:
                        constants.append(operand.constant)
                    constant = constants.index(operand.constant) + 1
                operand_rows.append(
                    f"OperandInfo {{ kind: OperandKind::{operand.kind}, access: Access::{operand.access}, "
                    f"bit_size: {operand.bits}, element_size: {operand.element_bits}, "
                    f"register_set: {register_sets.index(operand.registers)}, constant: {constant}, "
                    f"register_count: {operand.count} }}"
                )
        code_rows.append(
            f"CodeData {{ mnemonic: Mnemonic::{identifier(code.mnemonic)}, "
            f"isa_set: IsaSet::{identifier(code.isa_set)}, operands: {sequences[code.operands]}, "
            f"operand_count: {len(code.operands)}, encoding: Encoding::{code.encoding}, "
            f"modes: {code.modes}, repeat: {code.repeat} }}"
        )
    words = (len(registers) + 63) // 64
    bitmaps = []
    for group in register_sets:
        bitmap = [0] * words
        for register in group:
            index = register_ids[register]
            bitmap[index // 64] |= 1 << (index % 64)
        bitmaps.append(str(bitmap))
    text.extend(
        [
            f"pub(crate) const OPERAND_SLOTS: usize = {operand_slots};",
            f"pub(crate) const REGISTER_SLOTS: usize = {register_slots};",
            f"pub(crate) const VALUE_SLOTS: usize = {value_slots};",
            f"pub(crate) static REGISTER_SETS: [[u64; {words}]; {len(bitmaps)}] = ["
            + ",\n".join(bitmaps)
            + "];",
            f"pub(crate) static CONSTANTS: [u64; {len(constants)}] = {constants};",
            f"pub(crate) static OPERANDS: [OperandInfo; {len(operand_rows)}] = ["
            + ",\n".join(operand_rows)
            + "];",
            f"pub(crate) static CODES: [CodeData; {len(code_rows)}] = ["
            + ",\n".join(code_rows)
            + "];",
        ]
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "mod.rs").write_text("\n".join(text))
    print(f"Generated {len(codes)} instruction forms and {len(registers)} registers")
    return names, register_ids


def generate(source: Path, mbuild: Path, output: Path) -> None:
    sys.path[:0] = [str(source / "pysrc"), str(mbuild)]
    with tempfile.TemporaryDirectory(prefix="niceasm-") as temporary:
        agi = load(source, Path(temporary))
        codes, variants, specs = definitions(agi)
        names, registers = emit(agi, codes, output)
        generate_decoder(agi, names, registers, variants, specs, output / "decode.rs")
