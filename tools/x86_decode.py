import importlib
from collections import defaultdict
from collections.abc import Iterable
from functools import cache
from itertools import groupby, product
from math import prod
from pathlib import Path
from typing import Any

from . import x86_forms, x86_operands, x86_vex
from .x86_encoding import PREFIX, Encodings
from .x86_operands import ADDRESS_INDEX, pattern_calls

OPTIONS = {
    "P4": "pause",
    "LZCNT": "lzcnt",
    "TZCNT": "tzcnt",
    "MPXMODE": "mpx",
    "CET": "cet",
    "CLDEMOTE": "cldemote",
    "PREFETCHIT": "prefetchit",
    "PREFETCHRST": "prefetchrst",
    "WBNOINVD": "wbnoinvd",
    "IBHF": "ibhf",
    "NO_APX": "apx",
    "MODEP5": "pentium",
    "MODE_SHORT_UD0": "short_ud0",
}

# XED numbers the low four bits in their encoded (inverted) polarity.
VECTOR_BITS = {"VEXDEST210": 7, "VEXDEST3": 8, "VEXDEST4": 16}


def field(name: str) -> str:
    return "r#mod" if name == "MOD" else name.lower()


def read_field(decoder: str, name: str) -> str:
    if name in OPTIONS:
        negate = "!" if name == "NO_APX" else ""
        return f"u8::from({negate}{decoder}.options.{OPTIONS[name]})"
    return f"{decoder}.state.{field(name)}"


def constraints(source: dict) -> tuple[tuple[str, tuple[int, ...]], ...]:
    tests = {}
    parts = []
    for name, values in source.items():
        if name in VECTOR_BITS:
            mask = VECTOR_BITS[name]
            parts.append((mask, mask & -mask, values))
        elif name == "VEX_PREFIX":
            tests["PP"] = tuple(sorted(PREFIX[v] for v in values))
        else:
            tests[name] = tuple(sorted(values))
    if parts:
        tests["VVVV"] = tuple(
            n
            for n in range(32)
            if all(((n ^ 15) & mask) // unit in values for mask, unit, values in parts)
        )
    return tuple(sorted(tests.items()))


def lookup_inputs(
    table: Any, widths: dict[str, int]
) -> tuple[list[tuple[str, int]], dict]:
    names = table.cnames
    parts = [(i, VECTOR_BITS[n]) for i, n in enumerate(names) if n in VECTOR_BITS]
    plain = [(i, n) for i, n in enumerate(names) if n not in VECTOR_BITS]
    inputs = [
        (read_field("self", "PP" if n == "VEX_PREFIX" else n), widths[n])
        for _, n in plain
    ]
    if not parts and "VEX_PREFIX" not in names:
        return inputs, table.tuple2rule
    mask = sum(bits for _, bits in parts)
    unit = mask & -mask
    if mask:
        shift = unit.bit_length() - 1
        expr = "self.state.vvvv"
        if shift:
            expr = f"{expr} >> {shift}"
        if mask >> shift != 31 >> shift:
            expr = f"{expr} & {mask >> shift}"
        inputs.append((expr, (mask // unit).bit_length()))
    rows = {}
    for raw, rule in table.tuple2rule.items():
        key = tuple(PREFIX[raw[i]] if n == "VEX_PREFIX" else raw[i] for i, n in plain)
        if mask:
            bits = sum(raw[i] * (b & -b) for i, b in parts)
            key = (*key, ((bits ^ 15) & mask) // unit)
        rows[key] = rule
    return inputs, rows


def assign(decoder: str, name: str, value: str) -> str:
    if name in VECTOR_BITS:
        mask = VECTOR_BITS[name]
        bits = ((int(value) * (mask & -mask)) ^ 15) & mask
        target = f"{decoder}.state.vvvv"
        if not bits:
            return f"{target} &= {31 ^ mask};"
        if bits == mask:
            return f"{target} |= {mask};"
        return f"{target} = ({target} & {31 ^ mask}) | {bits};"
    if name == "VEX_PREFIX":
        return f"{decoder}.state.pp = {PREFIX[int(value)]};"
    return f"{decoder}.state.{field(name)} = {value};"


def alternatives(values: Iterable[int]) -> str:
    parts = []
    for _, group in groupby(enumerate(sorted(values)), lambda item: item[1] - item[0]):
        items = [value for _, value in group]
        parts.append(str(items[0]) if len(items) == 1 else f"{items[0]}..={items[-1]}")
    return " | ".join(parts)


def code_choice(
    choices: dict[tuple[int, int], int],
    starts: dict[tuple[int, ...], int],
    offsets: list[int],
) -> tuple[list[str], int]:
    if set(choices.values()) == {1}:
        return ["let code = entry.code;"], 0
    # Inputs outside the selector's domain do not require a variant or a test.
    for axis, index, length in (
        (1, "decoder.state.eosz", 4),
        (0, "decoder.state.mode", 3),
        (2, "decoder.state.mode * 4 + decoder.state.eosz", 12),
    ):
        row: dict[int, int] = {}
        for (mode, size), value in choices.items():
            key = (mode, size, 4 * mode + size)[axis]
            if row.setdefault(key, value) != value:
                break
        else:
            invalid = [k for k, v in row.items() if not v]
            if set(row.values()) == {0, 1}:
                return [
                    f"if matches!({index}, {alternatives(invalid)}) {{ return Err(DecodeError::InvalidInstruction); }}",
                    "let code = entry.code;",
                ], 0
            bias = 0 if invalid else 1
            table = tuple(row.get(k, bias) - bias for k in range(length))
            if table not in starts:
                starts[table] = len(offsets)
                offsets.extend(table)
            lines = [
                f"let offset = CODE_OFFSETS[usize::from(entry.variants) + usize::from({index})];"
            ]
            if invalid:
                lines.append(
                    "let offset = offset.checked_sub(1).ok_or(DecodeError::InvalidInstruction)?;"
                )
            lines.append("let code = Code(entry.code.0 + offset);")
            return lines, starts[table]
    raise AssertionError("Context does not determine the encoding")


def register_range(
    inputs: list[tuple[str, int]],
    rows: dict[tuple[int, ...], str],
    ids: dict[str, int],
) -> list[str] | None:
    if not rows:
        return None
    limits = [max(column) for column in zip(*rows, strict=True)]
    if len(rows) != prod(limit + 1 for limit in limits):
        return None
    first = min(rows.values(), key=ids.__getitem__)
    offsets = {k: ids[v] - ids[first] for k, v in rows.items()}
    zero = (0,) * len(inputs)
    invert = offsets[zero]
    # Unit inputs give the register bit position; every row must agree with it.
    strides = []
    for i, limit in enumerate(limits):
        one = (*zero[:i], int(limit > 0), *zero[i + 1 :])
        change = offsets[one] ^ invert
        if change.bit_count() > 1:
            return None
        strides.append(change)
    if any(
        (sum(n * step for n, step in zip(key, strides, strict=True)) ^ invert) != value
        for key, value in offsets.items()
    ):
        return None
    checks = []
    terms = []
    for (source, width), limit, stride in zip(inputs, limits, strides, strict=True):
        if limit < (1 << width) - 1:
            checks.append(f"{source} > {limit}")
        if stride:
            value = f"u16::from({source})"
            terms.append(
                f"({value} << {stride.bit_length() - 1})" if stride != 1 else value
            )
    index = " + ".join(terms) or "0"
    if invert:
        index = f"({index}) ^ {invert}"
    body = []
    if checks:
        body.append(
            f"if {' || '.join(checks)} {{ return Err(DecodeError::InvalidInstruction); }}"
        )
    register = (
        f"Register(Register::{first}.0 + ({index}))" if terms else f"Register::{first}"
    )
    body.append(f"Ok({register})")
    return body


def generate(
    agi: Any,
    encodings: Encodings,
    names: list[str],
    register_ids: dict[str, int],
    variants: dict[int, dict[tuple[int, int], str]],
    specs: dict[int, tuple[Any, ...]],
    register_fields: dict[str, str],
    output: Path,
) -> None:
    ild_info = importlib.import_module("ild_info")
    dec_dyn = importlib.import_module("dec_dyn")
    state_space = encodings.state_space

    @cache
    def table_for(name: str):
        return dec_dyn._gen_cdict(agi, name, state_space)

    x86_vex.generate(
        encodings,
        variants,
        specs,
        register_fields,
        register_ids,
        names,
        table_for,
        output.with_name("vex.rs"),
    )
    patterns = [p for p in encodings.patterns if p.vv not in (1, 3)]
    records = {pattern.ii.inum: pattern.ii for pattern in patterns}
    groups: dict[tuple[int, int, int], list[Any]] = defaultdict(list)
    for pattern in patterns:
        groups[pattern.vv, pattern.map_info.map_id, int(pattern.opcode, 0)].append(
            pattern
        )

    @cache
    def total_register(name: str) -> bool:
        # A discarded lookup can still reject a register, e.g. MASKNOT0.
        domains = {
            "MODE": range(3),
            "SMODE": range(3),
            "EASZ": range(1, 4),
            "SEG_OVD": range(7),
            "MASK": range(8),
            "EOSZ": range(1, 4),
        }
        lookup = table_for(name)
        if not set(lookup.cnames) <= domains.keys():
            return False
        for key in product(*(domains[k] for k in lookup.cnames)):
            rule = lookup.tuple2rule.get(key)
            if rule is None or pattern_calls(rule):
                return False
            outputs = [
                o
                for o in rule.operands
                if o.type != "imm" and o.name != "ENCODER_PREFERRED"
            ]
            if len(outputs) != 1 or outputs[0].name != "OUTREG":
                return False
            out = outputs[0]
            if out.is_ntluf():
                if not total_register(out.lookupfn_name):
                    return False
            elif out.type != "reg" or out.bits == "XED_REG_ERROR":
                return False
        return True

    def required_lookup(op: Any) -> bool:
        return op.type == "nt_lookup_fn" and not (
            op.name in {"BASE0", "BASE1", "SEG0", "SEG1"}
            and total_register(op.lookupfn_name)
        )

    def reachable(instructions: Iterable[Any]) -> dict[str, Any]:
        pending = {"OSZ_NONTERM", "ASZ_NONTERM"}
        result = {}

        def calls(record: Any) -> None:
            pending.update(
                n
                for n in pattern_calls(record)
                if n not in ADDRESS_INDEX and n != "MEMDISPv"
            )
            pending.update(
                o.lookupfn_name for o in record.operands if required_lookup(o)
            )

        for record in instructions:
            calls(record)
        while pending:
            name = pending.pop()
            if name not in result:
                info = agi.generator_dict[name]
                result[name] = info
                for rule in info.parser_output.instructions:
                    calls(rule)
        return result

    nonterminals = reachable(records.values())

    fields = {
        "MODE",
        "OSZ",
        "ASZ",
        "EOSZ",
        "EASZ",
        "REX",
        "REXW",
        "REXR",
        "REXX",
        "REXB",
        "REXR4",
        "REXX4",
        "REXB4",
        "REX2",
        "REP",
        "LOCK",
        "SEG_OVD",
        "HINT",
        "PREFIX66",
        "VEXVALID",
        "MAP",
        "MOD",
        "REG",
        "RM",
        "SRM",
        "VEX_PREFIX",
        "VEXDEST210",
        "VEXDEST3",
        "VEXDEST4",
        "VL",
        "LLRC",
        "MASK",
        "ZEROING",
        "BCRC",
        "UBIT",
        "ND",
        "NF",
        "SCC",
        "DFV",
        "EVVSPACE",
        "IMM_WIDTH",
        "IMM0SIGNED",
        "BRDISP_WIDTH",
        "UIMM0",
        "UIMM1",
        "DISP",
        "ESRC",
        "ELEMENT_SIZE",
        "NELEM",
        "BCAST",
        "ROUNDC",
        "SAE",
    }
    for pattern in patterns:
        fields.update(pattern.constraints)
    tables = {}
    for name in nonterminals:
        table = table_for(name)
        tables[name] = table
        fields.update(table.cnames)
    fields.discard("OUTREG")
    constants: dict[str, int] = defaultdict(int)
    for info in nonterminals.values():
        for rule in info.parser_output.instructions:
            for operand in rule.operands:
                if operand.type == "imm_const":
                    constants[operand.name] = max(
                        constants[operand.name], int(operand.bits, 0)
                    )
    storage = agi.operand_storage.get_operands()
    types = {}
    field_widths = {}
    for name in sorted(fields):
        entry = storage[name]
        if name == "DISP":
            types[name] = "i64"
        elif entry.ctype == "xed_reg_enum_t":
            types[name] = "Register"
        else:
            bits = max(
                int(entry.bitwidth),
                max(state_space.get(name, ()), default=0).bit_length(),
                constants[name].bit_length(),
            )
            field_widths[name] = bits
            types[name] = next(
                f"u{width}" for width in (8, 16, 32, 64) if width >= bits
            )

    text = [
        "use super::{Code, Register};",
        "use crate::x86::{Instruction, OperandKind};",
        "use crate::x86::instruction::{Layout, VectorControl};",
        "use crate::x86::decoder::{Decoder, Entry, Opcode, DecodeError, FormTable, IntegerForm, VectorForm};",
        "#[derive(Default)]",
        "pub(crate) struct State {",
        "pub pp: u8,",
        "pub vvvv: u8,",
        "pub sib: u8,",
        *(
            f"pub {field(name)}: {kind},"
            for name, kind in types.items()
            if name not in OPTIONS and name not in VECTOR_BITS and name != "VEX_PREFIX"
        ),
        "}",
        "impl Decoder<'_> {",
    ]

    def call(name: str) -> str:
        return f"self.{name.lower()}()?"

    def assignments(rule: Any) -> list[Any]:
        return [
            op
            for op in rule.operands
            if op.type != "imm"
            and op.name != "ENCODER_PREFERRED"
            and (
                op.name == "OUTREG"
                or op.name in fields
                or op.type == "error"
                or required_lookup(op)
            )
        ]

    def statements(rule: Any, lookup: bool) -> list[str]:
        if any(operand.type == "error" for operand in rule.operands):
            return ["Err(DecodeError::InvalidInstruction)"]
        result = [f"{call(name)};" for name in pattern_calls(rule)]
        for operand in assignments(rule):
            name = operand.name
            if operand.type == "nt_lookup_fn":
                value = call(operand.lookupfn_name)
            elif operand.type == "reg":
                value = f"Register::{operand.bits.removeprefix('XED_REG_')}"
                if value == "Register::ERROR":
                    return [
                        *result,
                        "Err(DecodeError::InvalidInstruction)",
                    ]
            elif operand.type == "imm_const":
                value = str(int(operand.bits, 0))
            else:
                raise ValueError(f"Unexpected decoder assignment: {operand}")
            if name == "OUTREG":
                value = (
                    value.removesuffix("?")
                    if operand.type == "nt_lookup_fn"
                    else f"Ok({value})"
                )
                result.append(value)
            elif name in fields:
                result.append(assign("self", name, value))
            elif operand.type == "nt_lookup_fn":
                result.append(f"let _ = {value};")
        if not lookup:
            result.append("Ok(())")
        return result

    forms = x86_operands.families(
        patterns, specs, variants, nonterminals, tables, fields, total_register
    )
    form_tables = x86_operands.FormTables(forms)
    runtime = reachable(record for inum, record in records.items() if inum not in forms)
    for name, info in sorted(runtime.items()):
        lookup = info.parser_output.is_lookup_function()
        result_type = "Register" if lookup else "()"
        text.append(
            f"pub(crate) fn {name.lower()}(&mut self) -> Result<{result_type}, DecodeError> {{"
        )
        rules = info.parser_output.instructions
        if not dec_dyn.get_ii_constraints(rules[0], state_space):
            text.extend(statements(rules[0], lookup))
            text.append("}")
            continue
        table = tables[name]
        inputs, rows = lookup_inputs(table, field_widths)
        parts = []
        shifts = []
        shift = 0
        for expr, width in inputs:
            value = f"u64::from({expr})"
            parts.append(f"({value} << {shift})" if shift else value)
            shifts.append(shift)
            shift += width
        cases: dict[Any, list[int]] = defaultdict(list)
        for key, rule in rows.items():
            cases[rule].append(sum(v << s for v, s in zip(key, shifts, strict=True)))
        bank = None
        if lookup:
            results = {}
            for rule in cases:
                outputs = assignments(rule)
                if pattern_calls(rule) or len(outputs) != 1:
                    break
                (out,) = outputs
                if (
                    out.type != "reg"
                    or out.name != "OUTREG"
                    or out.bits == "XED_REG_ERROR"
                ):
                    break
                results[rule] = out.bits.removeprefix("XED_REG_")
            else:
                register_rows = {k: results[r] for k, r in rows.items()}
                bank = register_range(inputs, register_rows, register_ids)
        if bank is not None:
            text.extend(bank)
            text.append("}")
            continue
        text.append(f"match {' | '.join(parts)} {{")
        for rule, values in cases.items():
            text.append(f"{alternatives(values)} => {{")
            text.extend(statements(rule, lookup))
            text.append("},")
        if info.parser_output.otherwise_ok and not lookup:
            text.append("_ => Ok(()),")
        else:
            text.append("_ => Err(DecodeError::InvalidInstruction),")
        text.extend(["}", "}"])
    text.append("}")

    @cache
    def writes(name: str) -> frozenset[str]:
        result = set()
        for rule in nonterminals[name].parser_output.instructions:
            for operand in rule.operands:
                if operand.type not in {"imm", "error"}:
                    result.add(operand.name)
                if required_lookup(operand):
                    result.update(writes(operand.lookupfn_name))
            for child in pattern_calls(rule):
                result.update(writes(child))
        return frozenset(result)

    trailing = {
        pattern.ii.inum
        for pattern in patterns
        if pattern.vv == 0 and pattern.map_info.map_id == 4
    }
    handlers: dict[tuple[str, ...], int] = {}
    writers: dict[str, int] = {}
    entries: dict[int, str] = {}
    starts: dict[tuple[int, ...], int] = {}
    offsets: list[int] = []
    code_ids = {name: index for index, name in enumerate(names)}
    initial = writes("OSZ_NONTERM") | writes("ASZ_NONTERM")
    size_rules = tables["OSZ_NONTERM"]
    prefix_sizes = [
        dict(
            zip(size_rules.cnames, key, strict=True),
            EOSZ=next(int(o.bits, 0) for o in rule.operands if o.name == "EOSZ"),
        )
        for key, rule in size_rules.tuple2rule.items()
    ]
    contexts: dict[int, set[tuple[int, int]]] = defaultdict(set)
    evex = {pattern.ii.inum for pattern in patterns if pattern.vv == 2}
    for pattern in patterns:
        for ctx in prefix_sizes:
            if all(
                k not in pattern.constraints or v in pattern.constraints[k]
                for k, v in ctx.items()
            ):
                contexts[pattern.ii.inum].add((ctx["MODE"], ctx["EOSZ"]))
    for inum, record in records.items():
        if inum in forms:
            continue
        record_attributes = record.attributes or ()
        source = pattern_calls(record)
        (address,) = [ADDRESS_INDEX[n] for n in source if n in ADDRESS_INDEX] or [None]
        absolute = "MEMDISPv" in source
        chain = tuple(n for n in source if n not in ADDRESS_INDEX and n != "MEMDISPv")
        body = [f"decoder.{name.lower()}()?;" for name in chain]
        bound = frozenset[str]().union(*(writes(name) for name in chain))
        assigned = initial | bound
        immediate = "IMM_WIDTH" in assigned and "IMPLICIT_ONE" not in record_attributes
        second = any(operand.name == "IMM1" for operand in record.operands)
        if address is not None and inum not in trailing:
            scale = "decoder.state.disp8_scale()" if "NELEM" in bound else "1"
            tail = "decoder.state.imm_width / 8" if immediate else "0"
            if second:
                tail = f"{tail} + 1" if immediate else "1"
            body.append(
                f"decoder.read_address(instruction, {scale}, Register::{address}, {tail})?;"
            )
        elif absolute:
            body.append("decoder.read_moffs(instruction)?;")
        elif "BRDISP_WIDTH" in assigned:
            body.append(
                "decoder.state.disp = decoder.read_displacement(decoder.state.brdisp_width / 8)?;"
            )
        if immediate:
            explicit = any(operand.name == "IMM0" for operand in record.operands)
            body.append(f"decoder.immediate::<{str(explicit).lower()}>()?;")
        if second:
            body.append("decoder.second_immediate()?;")
        if "LOCKED" not in record_attributes:
            body.append(
                "if decoder.state.lock != 0 { return Err(DecodeError::InvalidInstruction); }"
            )
        if "NO_RIP_REL" in record_attributes:
            body.append(
                "if decoder.state.mode == 2 && decoder.state.r#mod == 0 && decoder.state.rm == 5 { return Err(DecodeError::InvalidInstruction); }"
            )
        flags = x86_operands.flags(record)
        if flags & x86_operands.MANDATORY_REP:
            body.append("decoder.state.rep = 0;")
        domain = contexts[inum]
        if "EOSZ" in bound:
            domain = {(mode, size) for mode, _ in domain for size in range(4)}
        row = variants[inum]
        base = min(code_ids[row[k]] for k in domain if k in row)
        choice, variant_index = code_choice(
            {k: code_ids[row[k]] - base + 1 if k in row else 0 for k in domain},
            starts,
            offsets,
        )
        body.extend(choice)
        for operand in record.operands:
            if operand in specs[inum]:
                continue
            if required_lookup(operand):
                value = f"decoder.{operand.lookupfn_name.lower()}()?"
            elif operand.type == "reg":
                value = f"Register::{operand.bits.removeprefix('XED_REG_')}"
            elif operand.type == "imm_const":
                value = str(int(operand.bits, 0))
            else:
                continue
            if operand.name in fields:
                body.append(assign("decoder", operand.name, value))
            elif operand.type == "nt_lookup_fn":
                body.append(f"let _ = {value};")
        kinds = []
        registers = []
        value_slot = 0
        memory = False
        for i, operand in enumerate(specs[inum]):
            if operand.name.startswith("REG"):
                registers.append(i)
                if operand.type == "reg":
                    value = f"Register::{operand.bits.removeprefix('XED_REG_')}"
                else:
                    value = f"decoder.{operand.lookupfn_name.lower()}()?"
                body.append(f"instruction.registers[{i}] = {value};")
                kinds.append("Register")
                continue
            if operand.name.startswith("MEM") or operand.name == "AGEN":
                kind, value = "Memory", None
                if memory:
                    raise ValueError(
                        f"Multiple explicit memory operands: {record.iform_enum}"
                    )
                memory = True
            elif operand.name.startswith("IMM"):
                kind = "Immediate"
                value = (
                    "decoder.state.uimm0"
                    if operand.name == "IMM0"
                    else "u64::from(decoder.state.uimm1)"
                )
            elif operand.name == "RELBR":
                size = (
                    "if decoder.state.mode == 2 { 3 } else { 2 }"
                    if record.iclass == "XBEGIN"
                    else "decoder.state.eosz"
                )
                kind, value = (
                    "Branch",
                    f"decoder.state.target(decoder.next_ip(), {size})",
                )
            elif operand.name == "ABSBR":
                kind, value = "Branch", "decoder.state.disp as u64"
            elif operand.name == "PTR":
                kind = "FarBranch"
                value = "(u64::from(decoder.state.uimm0 as u16) << 32) | u64::from(decoder.state.disp as u32)"
            else:
                raise ValueError(f"Unexpected decoded operand: {operand}")
            if value is not None:
                body.append(f"instruction.values[{value_slot}] = {value};")
                value_slot += 1
            kinds.append(kind)
        if {"GATHER", "NO_REG_MATCH", "NO_SRC_DEST_MATCH"}.intersection(
            record_attributes
        ):
            body.append(
                f"decoder.validate_registers({flags}, instruction, &{registers[:3]})?;"
            )
        written = bound.union(
            (o.name for o in record.operands),
            *(writes(o.lookupfn_name) for o in record.operands if required_lookup(o)),
        )
        modifiers = ["decoder.state.prefix_flags(decoder.state.rep)"]
        if inum in evex or {"MASK", "ZEROING"} & written:
            modifiers.append("decoder.state.mask_flags()")
        if "BCAST" in written and (inum in evex or "BCRC" in written):
            modifiers.append("decoder.state.broadcast_flag()")
        if {"SAE", "ROUNDC"} & written:
            modifiers.append("decoder.state.rounding_flags()")
        if {"EVVSPACE", "DFV"} & written:
            modifiers.append("decoder.state.apx_flags()")
        if memory != (absolute or address is not None):
            raise ValueError(f"Missing memory encoding in {record.iform_enum}")
        operands = ", ".join(f"OperandKind::{kind}" for kind in kinds)
        store = f"instruction.decoded(code, const {{ Layout::new(&[{operands}]) }}, {' | '.join(modifiers)});"
        if store not in writers:
            writers[store] = len(writers)
            text.append(
                f"#[inline(never)] fn write_{writers[store]}(decoder: &Decoder<'_>, instruction: &mut Instruction, code: Code) {{"
            )
            text.append(store)
            text.append("}")
        body.append(f"write_{writers[store]}(decoder, instruction, code);")
        body.append("Ok(())")
        shape = tuple(body)
        if shape not in handlers:
            handlers[shape] = len(handlers)
            text.append(
                f"fn decode_{handlers[shape]}(decoder: &mut Decoder<'_>, entry: &Entry, "
                "instruction: &mut Instruction) -> Result<(), DecodeError> {"
            )
            text.extend(body)
            text.append("}")
        entries[inum] = (
            f"Entry {{ code: Code::{names[base]}, variants: {variant_index}, decode: decode_{handlers[shape]} }}"
        )
    text.append(f"static CODE_OFFSETS: [u16; {len(offsets)}] = {offsets};")

    nodes: list[str] = []
    ordered: list[str] = []

    @cache
    def block(inums: tuple[int, ...]) -> int:
        first = len(ordered) + 1
        ordered.extend(entries[inum] for inum in inums)
        return first

    @cache
    def select(
        rows: tuple[tuple[int, tuple], ...],
    ) -> tuple[str, tuple[int, ...] | None]:
        keys = sorted({name for _, tests in rows for name, _ in tests})
        if not keys:
            ids = {inum for inum, _ in rows}
            if len(ids) != 1:
                raise ValueError(f"Overlapping decode patterns: {ids}")
            return "None", None
        index = len(nodes)
        if x86_forms.FIELDS.keys() == set(keys) and (form := x86_forms.select(rows)):
            expression, order = form
            nodes.append(
                f"fn select_{index}(decoder: &Decoder<'_>, first: u16) -> u16 {{ let state = &decoder.state; {expression} }}"
            )
            return f"Some(select_{index})", order
        body = [
            f"fn select_{index}(decoder: &Decoder<'_>, first: u16) -> u16 {{",
            f"match ({', '.join(read_field('decoder', key) for key in keys)},) {{",
        ]
        for slot, tests in rows:
            conditions = dict(tests)
            values = [
                alternatives(conditions[key]) if key in conditions else "_"
                for key in keys
            ]
            result = f"first + {slot}" if slot else "first"
            body.append(f"({', '.join(values)},) => {result},")
        body.extend(["_ => 0,", "}", "}"])
        nodes.append("\n".join(body))
        return f"Some(select_{index})", None

    selectors: dict[tuple[int, int, int], tuple[tuple[str, int], str]] = {}
    for key, group in sorted(groups.items()):
        inums = tuple(dict.fromkeys(pattern.ii.inum for pattern in group))
        slots_by_inum = {inum: i for i, inum in enumerate(inums)}
        rows = tuple(
            (
                slots_by_inum[pattern.ii.inum],
                constraints(pattern.constraints),
            )
            for pattern in group
        )
        selector, order = select(rows)
        selectors[key] = (
            form_tables.route(
                inums if order is None else tuple(inums[i] for i in order), block
            ),
            selector,
        )
    text.extend(nodes)
    text.extend(form_tables.emit())
    text.append(f"pub(crate) static ENTRIES: [Entry; {len(ordered)}] = [")
    text.extend(f"{entry}," for entry in ordered)
    text.append("];")

    opcodes = {}
    maps: dict[int, list[int]] = defaultdict(list)
    for mapping in agi.map_info:
        space = ild_info.encoding_space_to_vexvalid(mapping.space)
        maps[space].append(mapping.map_id)
        if space in (1, 3):
            continue
        name = f"MAP_{space}_{mapping.map_id}"
        opcodes[space, mapping.map_id] = name
        modrm = [0] * 256
        if mapping.modrm == "yes":
            modrm = [1] * 256
        elif mapping.modrm == "var":
            for opcode, kind in encodings.modrm[mapping.map_name].items():
                modrm[int(opcode, 0)] = {
                    "XED_ILD_HASMODRM_FALSE": 0,
                    "XED_ILD_HASMODRM_TRUE": 1,
                    "XED_ILD_HASMODRM_IGNORE_MOD": 2,
                    "XED_ILD_HASMODRM_UD0": 3,
                    "XED_ILD_HASMODRM_UNDEF": 0,
                }[kind]
        text.append(f"static {name}: [Opcode; 256] = [")
        for opcode in range(256):
            (kind, index), selector = selectors.get(
                (space, mapping.map_id, opcode), (("General", 0), "None")
            )
            text.append(
                f"Opcode {{ forms: FormTable::{kind}, modrm: {modrm[opcode]}, index: {index}, select: {selector} }},"
            )
        text.append("];")
    text.append(
        "pub(crate) fn table(space: u8, mapping: u8) -> Option<&'static [Opcode; 256]> {"
    )
    text.append("match (space, mapping) {")
    text.extend(
        f"({space}, {mapping}) => Some(&{name}),"
        for (space, mapping), name in opcodes.items()
    )
    text.extend(["_ => None,", "}", "}"])
    text.append("pub(crate) fn valid_map(space: u8, mapping: u8) -> bool {")
    text.append("matches!((space, mapping),")
    text.append(
        " | ".join(
            f"({space}, {alternatives(values)})"
            for space, values in sorted(maps.items())
        )
    )
    text.extend([")", "}"])
    output.write_text("\n".join(text))
