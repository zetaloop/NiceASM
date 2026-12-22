from collections import defaultdict
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import Definition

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


def candidates(
    ids: list[int], options: dict[Shape, list[int]], offsets: list[int]
) -> str:
    # Relative Code indices let mnemonics with the same layouts share candidate lists.
    lists: dict[tuple[int, ...], int] = {(): 0}
    rows = {}
    groups = []
    for start, end in pairwise(offsets):
        forms = ids[start:end]
        row = []
        for accepted in options.values():
            matches = tuple(i for i, form in enumerate(forms) if form in accepted)
            row.append(lists.setdefault(matches, len(lists)))
        groups.append(rows.setdefault(tuple(row), len(rows)))

    codes = [i for matches in lists for i in matches]
    starts = list(accumulate(map(len, lists), initial=0))
    text = [
        "pub(super) fn candidates(mnemonic:usize, slots:&[Slot])->&'static [u8]{",
        f"static GROUPS:[u8;{len(groups)}]={groups};",
        f"static ROWS:[[u8;{len(options)}];{len(rows)}]=[",
        *(f"{list(row)}," for row in rows),
        "];",
        f"static STARTS:[u16;{len(starts)}]={starts};",
        f"static CODES:[u8;{len(codes)}]={codes};",
        "let column=match slots {",
    ]
    for i, shape in enumerate(options):
        pattern = ",".join(f"Slot::{s}" for s in shape)
        text.append(f"[{pattern}]=>{i},")
    text.append("""
        _=>return &[],};
        let list=ROWS[GROUPS[mnemonic] as usize][column] as usize;
        &CODES[STARTS[list] as usize..STARTS[list+1] as usize]
    }""")
    return "\n".join(text)


def emit(names: list[str], signatures: dict[str, Shape], offsets: list[int]) -> str:
    groups = {}
    ids = [groups.setdefault(signatures[n], len(groups)) for n in names]
    options = defaultdict(list)
    rows = []
    for shape, group in groups.items():
        reg, mem = (resolved(shape, m) for m in (False, True))
        for slots in dict.fromkeys((reg, mem)):
            options[slots].append(group)
        rows.append(f"[OperandLayout::{name(reg)},OperandLayout::{name(mem)}]")

    capacity = max(map(len, options))
    positions = {slots.index("Memory") for slots in options if "Memory" in slots}
    text = [
        "impl OperandLayout {",
        "#[inline] pub(crate) fn memory_index(&self)->Option<usize>{match self.slots{",
        *(f"[{'_,' * i}Slot::Memory,..]=>Some({i})," for i in sorted(positions)),
        "_=>None,}}",
    ]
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
            "pub(super) fn construct(code:Code, operands:&[Operand])->Result<Instruction,Error>{",
            "let sig=FORM_IDS[usize::from(code.0)]; let mut inst=Instruction::default();",
            "inst.decoded(code,OperandLayout::EMPTY,0);",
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
            f"({' | '.join(map(str, accepted))},[{','.join(pattern)}])=>{{{''.join(body)}OperandLayout::{name(slots)}}},"
        )
    text.extend(
        [
            "_=>return Err(if usize::from(OPERAND_FORMS[usize::from(sig)][0].count)==operands.len(){Error::OperandKind}else{Error::OperandCount}),",
            "}; inst.header.layout=layout; Ok(inst) }",
            candidates(ids, options, offsets),
        ]
    )
    return "\n".join(text)
