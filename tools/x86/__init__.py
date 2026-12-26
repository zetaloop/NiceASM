import importlib
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

from ..names import lookup, storage
from . import cpu, effects, emit, evex, layout, leaves, legacy, memory, vex
from .encoding import Encodings
from .flags import flag_rules
from .forms import Definition, Operand, definitions, identifier, load


def identifiers(name: str, names: list[str], displays: list[str]) -> str:
    bits = next(bits for bits in (8, 16, 32, 64) if len(names) <= 1 << bits)
    constants = "\n".join(
        f"pub const {identifier(value)}: Self = Self({index});"
        for index, value in enumerate(names)
    )
    table = (
        lookup(displays, "Self(i)", 1, uppercase=name == "Code")
        if name in {"Code", "Mnemonic", "Register"}
        else storage(displays)
    )
    return f"""
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct {name}(pub(crate) u{bits});
impl {name} {{
    {constants}
    {table}
    #[inline]
    pub const fn name(self) -> &'static str {{
        Self::spelling_at(self.0 as usize)
    }}
    pub fn all() -> impl ExactSizeIterator<Item = Self> {{
        ({int(names[0] == "INVALID")}..{len(names)}).map(|index| Self(index as u{bits}))
    }}
}}
impl core::fmt::Debug for {name} {{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {{
        f.write_str(self.name())
    }}
}}
"""


def address_rules(
    encodings: Encodings, variants: dict, specs: dict, codes: dict[str, Definition]
) -> dict[str, tuple[str, int | None, bool]]:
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
    return {
        code: (kind, slot, bool(codes[code].modes & 1) and code not in addr16)
        for code, (kind, slot) in kinds.items()
    }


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
) -> tuple[int, int]:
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
    canonical_mnemonics = {
        code.mnemonic for code in codes.values() if not code.noncanonical
    }

    def skip_code(code: Definition) -> bool:
        return code.noncanonical and code.mnemonic in canonical_mnemonics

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
        "use super::metadata::{Access, Bitness, Condition, Encoding, Opcode, OperandLayout, OperandInfo, OperandKind, OperandSpec, Slot};",
        "use super::{Error, FlowKind, Instruction, Operand};",
        "pub(crate) mod cpu;",
        "pub(crate) mod evex;",
        "pub(crate) mod effects;",
        "pub(crate) mod flags;",
        "pub(crate) mod legacy;",
        "pub(crate) mod memory;",
        "pub(crate) mod vex;",
        identifiers("Code", names, names),
        layout.emit(names, signatures),
        "use super::address::Kind;",
        stack_rules(agi, encodings, variants, checks),
        leaves.table_rules(codes, checks, effects.ACCESS),
        identifiers(
            "Register", register_names, [reg.display_str.lower() for reg in registers]
        ),
        identifiers("RegisterClass", classes, classes),
        identifiers("Mnemonic", mnemonics, [name.lower() for name in mnemonics]),
        "impl Mnemonic {#[doc(hidden)] pub const fn takes_target(self)->bool {matches!(self,"
        + "|".join(f"Self::{op}" for op in sorted(targets))
        + ")}}",
        '#[cfg(feature="alloc")] impl Mnemonic { pub(super) fn branch_template(self, bits: Bitness) -> Option<&\'static super::assembler::BranchTemplate> { let plans = match self {'
        + "".join(
            f"Self::{op} => &const {{ Self::{op}.branch_templates() }},"
            for op in sorted(targets)
        )
        + "_ => return None, }; plans[bits as usize].as_ref() }}",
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
    by_register = {reg.name: class_ids[identifier(reg.rtype)] for reg in registers}
    text.append(
        layout.candidates(
            names, signatures, mnemonic_offsets, codes, by_register, len(classes)
        )
    )
    reg_class_bits = {name: 1 << index for name, index in by_register.items()}
    constants: list[int] = []
    literal_forms: dict[tuple, int] = {(): 0}
    register_sets: list[frozenset[str]] = [frozenset()]
    sequences: dict[tuple[Operand, ...], int] = {(): 0}
    spec_rows: list[str] = []
    alternatives: dict[tuple[Operand, ...], int] = {}
    operand_rows: list[str] = []
    mnemonic_rows = ["Mnemonic::INVALID"]
    isa_rows = ["IsaSet::INVALID"]
    flow_kinds = ["FlowKind::Invalid"]
    conditional = [0] * ((len(names) + 63) // 64)
    opcode_rows = [
        "Opcode { encoding: Encoding::Legacy, map: 0, byte: 0, variable_bits: 0 }"
    ]
    text.extend(emit.absolute_forms(codes))
    sizes = assembly_sizes(encodings, variants, codes)
    size_groups = defaultdict(list)
    sized_names = defaultdict(set)
    for (name, mode), width in sizes.items():
        size_groups[width].append(f"(Code::{name},Bits{16 << mode})")
        sized_names[width].add(codes[name].mnemonic)
    text.append(
        "pub(crate) const fn assembly_size(code:Code, bits:super::Bitness)->Option<super::Bitness>{use super::Bitness::*; match (code,bits){"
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
    addresses = address_rules(encodings, variants, specs, codes)
    scalar = ("Scalar", None, False)
    memory_forms: dict[tuple[int, int, tuple[str, int | None, bool]], int] = {
        (0, 0, scalar): 0
    }
    memory_rows = ["0"]
    for index, name in enumerate(names[1:], 1):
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
        for operand in code.operands:
            if operand.kind == "Memory":
                base_mem = operand.bits // 8
            elif operand.memory is not None:
                base_mem = operand.memory.bits // 8
        normal, broadcast = tuple_sizes.get(name, (0, 0))
        memory_form = (base_mem or normal, broadcast, addresses.get(name, scalar))
        memory_rows.append(str(memory_forms.setdefault(memory_form, len(memory_forms))))
        encoding = ("Legacy", "Vex", "Evex", "Xop")[code.opcode.space]
        mnemonic_rows.append(f"Mnemonic::{identifier(code.mnemonic)}")
        isa_rows.append(f"IsaSet::{identifier(code.isa_set)}")
        flow_kinds.append(f"FlowKind::{code.flow.kind}")
        if code.flow.conditional:
            conditional[index // 64] |= 1 << (index % 64)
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
    if len(memory_forms) > 256:
        raise ValueError(f"Memory form table overflow: {len(memory_forms)}")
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
            f"pub(crate) static MEMORY_SIZE_PAIRS: [(u16, u16); {len(memory_forms)}] = ["
            + ", ".join(f"({a}, {b})" for a, b, _ in memory_forms)
            + "];",
            f"pub(crate) static ADDRESS_RULES: [(Kind, Option<u8>, bool); {len(memory_forms)}] = ["
            + ", ".join(
                f"(Kind::{kind},{'None' if slot is None else f'Some({slot})'},{str(addr32).lower()})"
                for _, _, (kind, slot, addr32) in memory_forms
            )
            + "];",
            f"pub(crate) static MEMORY_FORMS: [u8; {count}] = ["
            + ", ".join(memory_rows)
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
            f"pub(crate) static FLOW_KINDS: [FlowKind; {count}] = ["
            + ", ".join(flow_kinds)
            + "];",
            f"pub(crate) static CONDITIONAL: [u64; {len(conditional)}] = {conditional};",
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
    return len(codes), len(mnemonics) - 1


def generate(source: Path, mbuild: Path, output: Path) -> tuple[int, int]:
    sys.path[:0] = [str(source / "pysrc"), str(mbuild)]
    notices = set()

    def data(name: str) -> Path:
        path = source / "obj/dgen" / name
        notices.update(
            re.findall(r"^#\s*(Copyright .+)", path.read_text(), re.MULTILINE)
        )
        return path

    with tempfile.TemporaryDirectory(prefix="niceasm-") as temporary:
        agi = load(source, Path(temporary), data)
        encodings = Encodings.read(agi)
        codes, variants, specs, fields = definitions(agi, encodings)
        counts = write_tables(
            agi,
            encodings,
            codes,
            variants,
            specs,
            fields,
            data("all-cpuid.txt"),
            output,
        )
    version = (source / "VERSION").read_text().strip()
    (output / "LICENSE").write_text(
        f"NiceASM generated these x86 tables from Intel XED {version} instruction definitions.\n"
        "https://github.com/intelxed/xed\n\n"
        + "\n".join(sorted(notices))
        + "\n\n"
        + (source / "LICENSE").read_text()
    )
    return counts
