from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from . import x86_layout
from .x86_encoding import (
    ADDRESS_INDEX,
    PREFIX,
    Encodings,
    Target,
    Tests,
    free_bits,
    ignored_bits,
    opcode_pages,
    pattern_calls,
)

type Reader = tuple[tuple[str, ...], x86_layout.Shape, bool]

DOMAINS = {
    "Mode": 3,
    "Reg": 8,
    "Memory": 2,
    "Vl": 4,
    "B": 2,
    "Nf": 2,
    "Scc": 16,
}

IMM_TAILS = {
    "UImm8": 1,
    "SImm8": 1,
    "SImm16": 2,
    "SImm32": 4,
    "UImm32": 4,
    "ImmOne": 0,
}


@dataclass
class View:
    slots: list[dict[int, tuple[str, str]]]
    memory_slot: int | None = None
    has_reg: bool = False
    has_mem: bool = False
    index: str = "INVALID"
    space: int = 0
    mask_modes: set[tuple[bool, int]] = field(default_factory=set)
    vls: set[int] = field(default_factory=set)
    b1_mode: int = 0
    sizes: list[int | None] = field(default_factory=lambda: [None, None])
    nd: int = 0
    nfs: set[int] = field(default_factory=set)
    apx_nf: bool = False
    scc: int = 0
    fixed_regs: set[int] = field(default_factory=set)
    vvvv_mode: str = "zero"
    ubit_one: bool = True
    sib: bool = False
    no_addr16: bool = False
    r_ext_zero: bool = False
    r4_apx: bool = False
    apx: bool = False
    gather: bool = False
    distinct: bool = False
    prefixes: dict[tuple[int, bool], set[int]] = field(default_factory=dict)


def generate(
    agi: Any,
    enc: Encodings,
    variants: dict[int, dict[tuple[int, int], str]],
    specs: dict[int, tuple[Any, ...]],
    fields: dict[str, str],
    ids: dict[str, int],
    table: Callable[[str], Any],
    signatures: dict[str, x86_layout.Shape],
    output: Path,
) -> tuple[dict[str, int], dict[str, tuple[int, int]], dict[str, int]]:
    def apply(name: str, state: dict[str, int]) -> bool:
        info = agi.generator_dict[name].parser_output
        t = table(name)
        if t.cnames:
            rule = t.tuple2rule.get(tuple(state[k] for k in t.cnames))
            if rule is None:
                return bool(info.otherwise_ok)
        else:
            rule = info.instructions[0]
        if any(o.type == "error" for o in rule.operands):
            return False
        for child in pattern_calls(rule):
            if not apply(child, state):
                return False
        for op in rule.operands:
            if op.type == "imm_const":
                state[op.name] = int(op.bits, 0)
            elif op.type != "imm":
                raise ValueError(f"Unexpected {name} assignment: {op}")
        return True

    @cache
    def evaluate(
        chain: tuple[str, ...], mode: int, osz: int, w: int, vl: int, b: int
    ) -> tuple[int, bool, bool]:
        state = {
            "MODE": mode,
            "OSZ": osz,
            "REXW": w,
            "REX": 0,
            "VL": vl,
            "LLRC": vl,
            "BCRC": b,
        }
        if not apply("OSZ_NONTERM", state):
            raise ValueError(f"Invalid operand size: {state}")
        for name in chain:
            if not apply(name, state):
                raise ValueError(f"Unreachable EVEX tuple rule: {chain} {state}")
        width = (
            (state["NELEM"] * state["ELEMENT_SIZE"]) // 8 if state.get("NELEM") else 0
        )
        rounding = state.get("ROUNDC", 0)
        if not 0 <= width <= 64 or rounding not in (0, vl + 1):
            raise ValueError(f"Unexpected EVEX tuple: {state}")
        return width, bool(state.get("SAE")), bool(rounding)

    @cache
    def size(mode: int, osz: int, w: int, force64: bool) -> int:
        if force64 and mode == 2:
            return 3
        state = {"MODE": mode, "OSZ": osz, "REXW": w, "REX": 0}
        if not apply("OSZ_NONTERM", state):
            raise ValueError(f"Invalid EVEX operand size: {state}")
        return state["EOSZ"]

    @cache
    def binding(name: str, eosz: int) -> tuple[str, str]:
        if name == "A_GPR_R":
            return "AddrR", "INVALID"
        if name == "MASK_B":
            return "MaskB", "K0"
        if name == "MASK_R":
            return "RCheck", "K0"
        if name == "TMM_R3":
            return "RCheck", "TMM0"
        if name == "TMM_B3":
            return "VecBCheck", "TMM0"
        if name == "GPR64_N_NORSP":
            return "NNoRsp", "RAX"
        if name == "GPR64_B_NORSP":
            return "GprBNoRsp", "RAX"
        role = fields[name]
        env = {
            "MODE": 2,
            "EOSZ": eosz,
            "EASZ": 3,
            "VEXVALID": 2,
            "REX": 0,
            "REX2": 0,
            "REG": 0,
            "REXR": 0,
            "REXR4": 0,
            "RM": 0,
            "REXB": 0,
            "REXB4": 0,
            "REXX": 0,
            "VEXDEST210": 7,
            "VEXDEST3": 1,
            "VEXDEST4": 0,
        }
        cur = name
        while True:
            t = table(cur)
            rule = t.tuple2rule[tuple(env[k] for k in t.cnames)]
            (op,) = [
                o
                for o in rule.operands
                if o.type != "imm" and o.name not in {"ENCODER_PREFERRED", "HAS_EGPR"}
            ]
            if op.is_ntluf():
                cur = op.lookupfn_name
                continue
            bank = op.bits.removeprefix("XED_REG_")
            break
        if bank not in ids:
            raise ValueError(f"Unknown EVEX register bank: {name} -> {bank}")
        if role == "REG":
            return "R", bank
        if role == "VEXDEST210":
            return "N", bank
        if role == "RM":
            return ("VecB" if name.endswith("_B3") else "GprB"), bank
        raise ValueError(f"Unknown EVEX register field: {name} -> {role}")

    views: dict[str, View] = {}
    pages: dict[tuple[int, int], dict[int, set[tuple[str, Tests]]]] = defaultdict(
        lambda: defaultdict(set)
    )

    for p in enc.patterns:
        if p.vv != 2:
            continue
        rec, pred = p.ii, p.constraints
        i = rec.inum
        calls = pattern_calls(rec)
        addr = [n for n in calls if n in ADDRESS_INDEX]
        index = ADDRESS_INDEX[addr[0]] if addr else "INVALID"
        ops = specs[i]
        memory = any(o.name == "MEM0" for o in ops)
        if memory != bool(addr):
            raise ValueError(f"EVEX address mismatch: {rec.iform_enum}")
        attrs = set(rec.attributes or ())
        is_apx = "EVAPX" in calls
        is_scc = "EVAPX_SCC" in calls
        space = 2 if is_scc else (1 if is_apx else 0)
        imm_calls = [
            c for c in calls if c in {"UIMM8", "SIMM8", "SIMMz", "UIMM32", "ONE"}
        ]
        if len(imm_calls) > 1:
            raise ValueError(f"Multiple EVEX immediates: {rec.iform_enum}")
        imm_nt = imm_calls[0] if imm_calls else None
        tup_calls = tuple(
            c
            for c in calls
            if c not in ADDRESS_INDEX
            and c
            not in {
                "UIMM8",
                "SIMM8",
                "SIMMz",
                "UIMM32",
                "ONE",
                "EVAPX",
                "EVAPX_SCC",
                "EVEXR4_ONE",
                "FORCE64",
            }
        )
        fix_ign = any("FIX_ROUND" in c for c in tup_calls)
        has_r = any(o.is_ntluf() and fields[o.lookupfn_name] == "REG" for o in ops)
        has_n = any(
            o.is_ntluf() and fields[o.lookupfn_name] == "VEXDEST210" for o in ops
        )
        vvvv_mode = (
            "used"
            if has_n or is_scc
            else "zero"
            if set(pred.get("VEXDEST4", (0, 1))) == {0}
            else "vsib"
        )
        mops = [
            o.lookupfn_name
            for o in rec.operands
            if o not in ops
            and o.is_ntluf()
            and o.lookupfn_name in {"MASK1", "MASKNOT0"}
        ]
        z_ok = 1 in pred.get("ZEROING", (0, 1)) and set(pred.get("MASK", range(8))) != {
            0
        }
        mask_kind = (
            0 if not mops else 4 if mops[0] == "MASKNOT0" else (3 if z_ok else 1)
        )

        rest: dict[str, tuple[int, ...]] = {}
        if "MOD" in pred:
            rest["Memory"] = {(3,): (0,), (0, 1, 2): (1,)}[tuple(sorted(pred["MOD"]))]
        if "VL" in pred:
            rest["Vl"] = tuple(sorted(pred["VL"]))
        b_set = set(pred.get("BCRC", (0, 1))) & set(pred.get("ND", (0, 1)))
        if len(b_set) < 2:
            rest["B"] = tuple(sorted(b_set))
        if "REG" in pred:
            rest["Reg"] = tuple(sorted(pred["REG"]))
        if "NF" in pred:
            rest["Nf"] = tuple(sorted(pred["NF"]))
        if "SCC" in pred:
            rest["Scc"] = tuple(sorted(pred["SCC"]))

        pp = PREFIX[next(iter(pred["VEX_PREFIX"]))]
        force64 = "FORCE64" in calls
        for w in pred.get("REXW", range(2)):
            by_code: dict[str, list[int]] = defaultdict(list)
            for mode in pred.get("MODE", range(3)):
                if mode != 2 and (
                    is_apx
                    or is_scc
                    or any(
                        0 not in pred.get(k, (0,))
                        for k in ("REXR", "REXR4", "ND", "NF", "VEXDEST4")
                    )
                ):
                    continue
                eosz = size(mode, int(pp == 1), w, force64)
                code = variants[i][mode, eosz]
                by_code[code].append(mode)
                if code not in views:
                    views[code] = View([{} for _ in ops], index=index, space=space)
                v = views[code]
                if v.index != index or v.space != space or len(v.slots) != len(ops):
                    raise ValueError(f"Inconsistent EVEX view: {code}")
                v.prefixes.setdefault((mode, memory), set()).add((w << 7) | pp)
                v.vvvv_mode = vvvv_mode
                v.apx = rec.isa_set.startswith("APX_F")
                if "REXR" in pred or "REXR4" in pred:
                    v.r_ext_zero = True
                if mode == 2 and "EVEXR4_ONE" in calls:
                    v.r4_apx = True
                if "GATHER" in attrs:
                    v.gather = True
                if attrs & {"NO_SRC_DEST_MATCH", "NO_REG_MATCH"}:
                    v.distinct = True
                if not has_r:
                    v.fixed_regs.update(pred.get("REG", range(8)))
                if memory:
                    v.has_mem = True
                    if space == 0 and 0 in pred.get("UBIT", (0, 1)):
                        v.ubit_one = False
                    if set(pred.get("RM", range(8))) == {4}:
                        v.sib = True
                    if "EASZ" in pred:
                        v.no_addr16 = True
                else:
                    v.has_reg = True

                if space == 0:
                    v.mask_modes.add((memory, mask_kind))
                    for b in pred.get("BCRC", (0, 1)):
                        if not memory and b == 0:
                            v.vls.add(3 if fix_ign else next(iter(pred["VL"])))
                        elif not memory and b == 1:
                            _, sae, rnd = evaluate(
                                tup_calls, mode, int(pp == 1), w, 0, 1
                            )
                            v.b1_mode = 3 if rnd else (2 if sae else 1)
                        else:
                            vl_val = 3 if fix_ign else next(iter(pred["VL"]))
                            v.vls.add(vl_val)
                            width, _, _ = evaluate(
                                tup_calls,
                                mode,
                                int(pp == 1),
                                w,
                                0 if fix_ign else vl_val,
                                b,
                            )
                            v.sizes[b] = width
                elif space == 1:
                    v.nd = next(iter(pred["ND"]))
                    v.nfs.update(pred.get("NF", (0, 1)))
                    if "APX_NF" in attrs:
                        v.apx_nf = True
                    if memory:
                        v.sizes[v.nd] = 0
                else:
                    v.nd = next(iter(pred["ND"]))
                    v.scc = next(iter(pred["SCC"]))
                    if memory:
                        v.sizes[v.nd] = 0

                for slot, o in enumerate(ops):
                    if o.name == "MEM0":
                        v.memory_slot = slot
                        continue
                    if o.name == "IMM0":
                        if imm_nt is None:
                            raise ValueError(f"Missing EVEX immediate rule: {code}")
                        imm_kind = {
                            "UIMM8": "UImm8",
                            "SIMM8": "SImm8",
                            "SIMMz": "SImm16" if eosz == 1 else "SImm32",
                            "UIMM32": "UImm32",
                            "ONE": "ImmOne",
                        }[imm_nt]
                        desc = (imm_kind, "INVALID")
                    elif o.is_ntluf():
                        desc = binding(o.lookupfn_name, eosz)
                    else:
                        desc = ("Fixed", o.bits.removeprefix("XED_REG_"))
                    if v.slots[slot].setdefault(mode, desc) != desc:
                        raise ValueError(f"Inconsistent EVEX slot: {code} {slot}")

            for code, modes in by_code.items():
                tests = dict(rest)
                if len(modes) != 3:
                    tests["Mode"] = tuple(sorted(modes))
                pages[p.map_info.map_id, int(p.opcode, 0)][(pp << 1) | w].add(
                    (code, tuple(sorted(tests.items())))
                )

    text = [
        "use crate::x86::{Code, Register, DecodeError, Instruction};",
        "use crate::x86::metadata::OperandLayout;",
        "use crate::x86::evex::{Field, Form, Decision, Axis, Head, no_rsp};",
        "use crate::x86::vex::low;",
        "use crate::x86::decoder::{Decoder, handler::{Decode, Read}};",
        "struct Layout<const N: usize>;",
    ]
    shapes: dict[Reader, int] = {}
    bank_pool: dict[str, int] = {"INVALID": 0}
    form_pool: dict[str, int] = {}
    leaf_codes: list[str] = []
    leaf_forms: list[int] = []
    encoder_forms: dict[str, int] = {}
    tuple_sizes: dict[str, tuple[int, int]] = {}
    targets: dict[str, Target[int, int]] = {}

    def scale_code(width: int | None) -> int:
        if width is None:
            return 0
        scale = width or 1
        assert scale <= 64 and scale & (scale - 1) == 0, scale
        return scale.bit_length()

    gprs = {r.name for r in agi.regs_info if r.rtype.startswith("GPR")}
    for code in sorted(views):
        v = views[code]
        props = []
        banks = ["INVALID"] * 4
        for slot, options in enumerate(v.slots):
            if not options:
                assert slot == v.memory_slot
                props.append("Memory")
                continue
            ((role, bank),) = set(options.values())
            if bank != "INVALID":
                banks[slot] = bank
            if slot == v.memory_slot:
                role = {"VecB": "VecRm", "GprB": "GprRm", "MaskB": "MaskRm"}[role]
            props.append(role)

        shape_id = shapes.setdefault(
            (tuple(props), signatures[code], v.gather or v.distinct), len(shapes)
        )
        targets[code] = Target(shape_id, len(leaf_codes) + 1)

        common_pw = set.intersection(*v.prefixes.values())
        if not common_pw:
            raise ValueError(f"Missing common EVEX prefix: {code}")
        prefix = min(common_pw)
        reg_digit = min(v.fixed_regs) if v.fixed_regs else 0
        group = (reg_digit << 4) | v.scc

        if v.space == 0:
            vl_bits = next(iter(v.vls), 0)
            b1_bits = v.b1_mode
            if v.mask_modes == {(False, 3), (True, 1)}:
                mask_bits = 2
            else:
                (mask_bits,) = {m for _, m in v.mask_modes}
        elif v.space == 1:
            vl_bits = 0
            b1_bits = (
                3 if v.nfs == {0, 1} else (2 if v.apx_nf else 1) if v.nfs == {1} else 0
            )
            mask_bits = 0
        else:
            vl_bits = 0
            b1_bits = 0
            mask_bits = 0

        ctrl = (
            v.space
            | (vl_bits << 2)
            | (b1_bits << 4)
            | (int(v.has_reg) << 6)
            | (v.nd << 7)
        )
        flag_parts = [str(mask_bits)] if mask_bits else []
        for name, enabled in (
            ("VVVV_ZERO", v.vvvv_mode == "zero"),
            ("VVVV_VSIB", v.vvvv_mode == "vsib"),
            ("UBIT_ONE", v.ubit_one),
            ("SIB", v.sib),
            ("NO_ADDR16", v.no_addr16),
            ("R_EXT_ZERO", v.r_ext_zero),
            ("R4_APX", v.r4_apx),
            ("APX", v.space == 0 and v.apx),
            (
                "V4_APX",
                v.space == 0
                and any(
                    role == "N" and banks[i] in gprs for i, role in enumerate(props)
                ),
            ),
            ("GATHER", v.gather),
            ("DISTINCT", v.distinct),
        ):
            if enabled:
                flag_parts.append(f"Form::{name}")
        flags_rs = " | ".join(flag_parts) or "0"
        bank_ids = [bank_pool.setdefault(b, len(bank_pool)) for b in banks]
        banks_bits = sum(b << (i * 4) for i, b in enumerate(bank_ids))
        idx_id = bank_pool.setdefault(v.index, len(bank_pool))
        scales_byte = scale_code(v.sizes[0]) | (scale_code(v.sizes[1]) << 4)
        form_str = (
            f"Form {{ flags: {flags_rs}, banks: {banks_bits}, index: {idx_id}, "
            f"scales: {scales_byte}, shape: {shape_id}, "
            f"prefix: {prefix}, group: {group}, ctrl: {ctrl} }}"
        )
        form_id = form_pool.setdefault(form_str, len(form_pool))
        leaf_codes.append(f"Code::{code}")
        leaf_forms.append(form_id)
        encoder_forms[code] = form_id + 1
        if v.space == 0:
            tuple_sizes[code] = (v.sizes[0] or 0, v.sizes[1] or 0)

    if len(bank_pool) > 16 or len(shapes) > 256 or len(form_pool) > 65535:
        raise ValueError(
            f"EVEX pool overflow: banks={len(bank_pool)} shapes={len(shapes)} forms={len(form_pool)}"
        )
    padded_banks = list(bank_pool) + ["INVALID"] * (16 - len(bank_pool))
    banks_rs = ",".join(f"Register::{b}" for b in padded_banks)
    text.extend(
        [
            f"pub(crate) static BANKS: [Register; 16] = [{banks_rs}];",
            f"pub(crate) static FORMS: [Form; {len(form_pool)}] = [{','.join(form_pool)}];",
            f"pub(crate) static LEAF_CODES: [Code; {len(leaf_codes)}] = [{','.join(leaf_codes)}];",
            f"pub(crate) static LEAF_FORMS: [u16; {len(leaf_forms)}] = {leaf_forms};",
        ]
    )
    emit_shapes(text, shapes)
    emit_dispatch(text, pages, targets)
    spellings = ignored_bits(
        text,
        {
            c: {
                (m, int(mem)): (
                    free_bits(p),
                    free_bits(v.fixed_regs) << 3 if v.fixed_regs else 0,
                )
                for (m, mem), p in v.prefixes.items()
            }
            for c, v in views.items()
        },
    )
    output.write_text("\n".join(text))
    return encoder_forms, tuple_sizes, spellings


def emit_shapes(text: list[str], shapes: dict[Reader, int]) -> None:
    bindings = []
    readers = []
    for (slots, signature, check_distinct), s in shapes.items():
        fields = ("Imm" if IMM_TAILS.get(role) else role for role in slots)
        bindings.append("&[" + ",".join(f"Field::{r}" for r in fields) + "]")
        tail = sum(IMM_TAILS.get(role, 0) for role in slots)
        has_rm = any(role.endswith("Rm") for role in slots)
        has_mem = "Memory" in slots
        body = ["let memory = d.state.r#mod != 3;"]
        if has_mem or has_rm:
            addr = f"d.read_address(instruction, i64::from(form.scale((d.state.p2 >> 4) & 1)), form.index_bank(), {tail})?;"
            body.append(f"if memory {{ {addr} }}" if has_rm else addr)

        regs = []
        for i, role in enumerate(slots):
            if role == "Memory":
                continue
            if role in IMM_TAILS:
                imm_expr = {
                    "UImm8": "u64::from(u8::from_le_bytes(d.legacy_immediate()?))",
                    "SImm8": "i8::from_le_bytes(d.legacy_immediate()?) as i64 as u64",
                    "SImm16": "i16::from_le_bytes(d.legacy_immediate()?) as i64 as u64",
                    "SImm32": "i32::from_le_bytes(d.legacy_immediate()?) as i64 as u64",
                    "UImm32": "u64::from(u32::from_le_bytes(d.legacy_immediate()?))",
                    "ImmOne": "1",
                }[role]
                body.append(f"instruction.values[0] = {imm_expr};")
                continue
            if role == "Fixed":
                regs.append(f"instruction.registers[{i}] = form.bank({i});")
                continue
            if role == "AddrR":
                regs.append(
                    f"let bank = if d.state.easz == 2 {{ Register::EAX }} else {{ Register::RAX }};"
                    f"instruction.registers[{i}] = Register(bank.0 + u16::from(d.state.reg | d.state.reg_ext));"
                )
                continue
            val = {
                "R": "d.state.reg | d.state.reg_ext",
                "RCheck": "low(d.state.reg | d.state.reg_ext)?",
                "N": "if d.state.mode == 2 { d.state.vvvv } else { d.state.vvvv & 7 }",
                "NNoRsp": "no_rsp(d.state.vvvv)?",
                "VecB": "d.state.rm | d.state.vector_rm_ext",
                "VecRm": "d.state.rm | d.state.vector_rm_ext",
                "VecBCheck": "low(d.state.rm | d.state.vector_rm_ext)?",
                "GprB": "d.state.rm | d.state.base_ext",
                "GprRm": "d.state.rm | d.state.base_ext",
                "GprBNoRsp": "no_rsp(d.state.rm | d.state.base_ext)?",
                "MaskB": "d.state.rm",
                "MaskRm": "d.state.rm",
            }[role]
            line = f"instruction.registers[{i}] = Register(form.bank({i}).0 + u16::from({val}));"
            regs.append(f"if !memory {{ {line} }}" if role.endswith("Rm") else line)

        body.append("let mods = form.check(&d.state, d.apx(), memory)?;")
        body.extend(regs)

        layout = x86_layout.layout(signature, "memory" if has_rm else has_mem)
        body.append(f"instruction.decoded(code, {layout}, mods);")
        if check_distinct:
            body.append(
                "if !form.distinct(instruction, d.bitness()) { return Err(DecodeError::InvalidInstruction); }"
            )
        readers.append(
            f"impl Decode<Code> for Layout<{s}> {{ type Params = Form; #[inline(always)] "
            f"fn read(form: &Form, d: &mut Decoder<'_>, code: Code, instruction: &mut Instruction) "
            f"-> Result<(), DecodeError> {{ {' '.join(body)} Ok(()) }} }}"
        )

    text.append(
        f"pub(crate) static FIELDS: [&[Field]; {len(bindings)}] = [{','.join(bindings)}];"
    )
    text.append(
        f"pub(crate) static READERS: [Read<Code, Form>; {len(shapes)}] = ["
        + ",".join(f"Layout::<{s}>::read" for s in shapes.values())
        + "];"
    )
    text.extend(readers)


def emit_dispatch(
    text: list[str],
    pages: dict[tuple[int, int], dict[int, set[tuple[str, Tests]]]],
    targets: dict[str, Target[int, int]],
) -> None:
    nodes: dict[tuple[str, tuple[int, ...]], int] = {}
    decisions = []
    edges = []

    @cache
    def choose(rules: frozenset[tuple[Target[int, int], Tests]]) -> int:
        if not rules:
            return 0
        distinct = {v for v, _ in rules}
        keys = {k for _, ts in rules for k, _ in ts}
        if len(distinct) == 1:
            keys &= {"Mode", "Reg"}
        if not keys:
            (value,) = distinct
            return value.params
        name = next(k for k in DOMAINS if k in keys)
        branches = tuple(
            choose(
                frozenset(
                    (v, tuple((k, a) for k, a in ts if k != name))
                    for v, ts in rules
                    if n in dict(ts).get(name, range(DOMAINS[name]))
                )
            )
            for n in range(DOMAINS[name])
        )
        if len(set(branches)) == 1:
            return branches[0]
        if (name, branches) not in nodes:
            nodes[name, branches] = len(targets) + 1 + len(decisions)
            decisions.append((name, len(edges)))
            edges.extend(branches)
        return nodes[name, branches]

    maps = {}
    for mp in sorted({m for m, _ in pages}):
        rows = [[] for _ in range(8)]
        for op in range(256):
            for key, row in enumerate(rows):
                rules = frozenset(
                    (targets[c], ts) for c, ts in pages[mp, op].get(key, ())
                )
                row.append(f"Head({choose(rules)})")
        maps[2, mp] = rows

    opcode_pages(text, "Head", maps)
    text.append(
        f"pub(crate) static DECISIONS: [Decision; {len(decisions)}] = ["
        + ",".join(f"Decision {{ axis: Axis::{k}, start: {s} }}" for k, s in decisions)
        + "];"
    )
    text.append(f"pub(crate) static EDGES: [u16; {len(edges)}] = {edges};")
