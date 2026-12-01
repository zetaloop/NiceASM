from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .x86 import Definition

type Shape = tuple[str, ...]

KINDS = {
    "Register": "R",
    "Memory": "M",
    "Immediate": "I",
    "Immediate2": "I2",
    "Branch": "B",
    "FarBranch": "F",
}


def resolved(shape: Shape, memory: bool) -> Shape:
    return tuple(
        ("Memory" if memory else "Register") if s == "Rm" else s for s in shape
    )


def name(slots: Shape) -> str:
    return "".join(KINDS[s] for s in slots) or "EMPTY"


def layout(shape: Shape, memory: bool | str) -> str:
    reg = "OperandLayout::" + name(resolved(shape, False))
    mem = "OperandLayout::" + name(resolved(shape, True))
    if reg == mem or memory is False:
        return reg
    if memory is True:
        return mem
    return f"if {memory} {{ {mem} }} else {{ {reg} }}"


def signatures(codes: dict[str, Definition]) -> dict[str, Shape]:
    shapes: dict[str, Shape] = {"INVALID": ()}
    for code, definition in codes.items():
        slots = []
        literals = 0
        for op in definition.operands:
            slot = "Memory" if op.kind == "Address" else op.kind
            if op.memory is not None:
                slot = "Rm"
            elif slot in {"Immediate", "Branch", "FarBranch"}:
                if literals:
                    if slot != "Immediate" or literals != 1:
                        raise ValueError(f"Unknown literal slot in {code}")
                    slot = "Immediate2"
                literals += 1
            slots.append(slot)
        shapes[code] = tuple(slots)
    return shapes


def emit(names: list[str], signatures: dict[str, Shape]) -> str:
    groups = {}
    ids = [groups.setdefault(signatures[n], len(groups)) for n in names]
    options = defaultdict(list)
    rows = []
    for shape, group in groups.items():
        reg, mem = (resolved(shape, m) for m in (False, True))
        for slots in dict.fromkeys((reg, mem)):
            options[slots].append(str(group))
        rows.append(f"[OperandLayout::{name(reg)},OperandLayout::{name(mem)}]")

    capacity = max(map(len, options))
    text = ["impl OperandLayout {"]
    for slots in options:
        padded = slots + ("Register",) * (capacity - len(slots))
        values = ",".join("Slot::" + s for s in padded)
        text.append(
            f"pub(crate) const {name(slots)}:Self=Self{{slots:[{values}],count:{len(slots)}}};"
        )
    text.extend(
        [
            "}",
            f"pub(crate) static OPERAND_FORMS:[[OperandLayout;2];{len(rows)}]=[{','.join(rows)}];",
            f"pub(crate) static FORM_IDS:[u8;{len(ids)}]={ids};",
            "pub(super) fn construct(code:Code, operands:&[Operand],flags:u32)->Result<Instruction,Error>{",
            "let sig=FORM_IDS[usize::from(code.0)]; let mut inst=Instruction::default();",
            "inst.decoded(code,OperandLayout::EMPTY,flags);",
            "let layout=match (sig,operands) {",
        ]
    )
    for slots, accepted in options.items():
        pattern = []
        body = []
        for i, s in enumerate(slots):
            if s == "FarBranch":
                pattern.append("Operand::FarBranch{segment,offset}")
                body.append(
                    "inst.values[0]=u64::from(*offset) | (u64::from(*segment)<<32);"
                )
            else:
                kind = "Immediate" if s == "Immediate2" else s
                pattern.append(f"Operand::{kind}(v{i})")
                if s == "Register":
                    body.append(f"inst.registers[{i}]=*v{i};")
                elif s == "Memory":
                    body.append(f"inst.set_sized_memory(*v{i})?;")
                elif s in {"Immediate", "Immediate2"}:
                    body.append(f"inst.set_literal({int(s == 'Immediate2')},*v{i});")
                else:
                    body.append(f"inst.values[0]=*v{i};")
        text.append(
            f"({' | '.join(accepted)},[{','.join(pattern)}])=>{{{''.join(body)}OperandLayout::{name(slots)}}},"
        )
    text.extend(
        [
            "_=>return Err(if usize::from(OPERAND_FORMS[usize::from(sig)][0].count)==operands.len(){Error::OperandKind}else{Error::OperandCount}),",
            "}; inst.header.layout=layout; Ok(inst) }",
        ]
    )
    return "\n".join(text)
