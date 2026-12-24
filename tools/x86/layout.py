from collections import defaultdict
from itertools import accumulate, pairwise, product
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .forms import Definition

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
    names: list[str],
    shapes: dict[str, Shape],
    offsets: list[int],
    codes: dict[str, Definition],
    classes: dict[str, int],
    count: int,
) -> str:
    kinds = ("Memory", "Immediate", "Branch", "FarBranch")
    tags = {kind: count + i for i, kind in enumerate(kinds)}
    tags["Immediate2"] = tags["Immediate"]
    bits = max(tags.values()).bit_length()
    # The leading one distinguishes an empty request from a register of class zero.
    assert 1 + bits * max(map(len, shapes.values())) <= 32
    lists: dict[tuple[int, ...], int] = {}
    groups: dict[tuple[tuple[int, int], ...], int] = {}
    rows = []
    for start, end in pairwise(offsets):
        row: dict[int, list[int]] = defaultdict(list)
        for delta, code in enumerate(names[start:end]):
            shape = shapes[code]
            for form in dict.fromkeys(resolved(shape, m) for m in (False, True)):
                digits = [
                    sorted({classes[r] for r in op.registers})
                    if slot == "Register"
                    else [tags[slot]]
                    for slot, op in zip(form, codes[code].operands, strict=True)
                ]
                for values in product(*digits):
                    key = 1
                    for value in values:
                        key = key << bits | value
                    row[key].append(delta)
        # A mnemonic only needs the relative order of its matching encodings.
        group = tuple(
            (key, lists.setdefault(tuple(matches), len(lists)))
            for key, matches in sorted(row.items())
        )
        rows.append(groups.setdefault(group, len(groups)))

    positions = []
    keys = []
    indices = []
    for group in groups:
        shift = 32 - max(1, (len(group) - 1).bit_length())
        while True:
            for k in range(1, 1 << 16):
                factor = k * 0x9E3779B9 & 0xFFFFFFFF
                slots = [(key * factor & 0xFFFFFFFF) >> shift for key, _ in group]
                if len(set(slots)) == len(group):
                    break
            else:
                shift -= 1
                continue
            break
        start = len(keys)
        positions.append((start, shift, factor))
        size = 1 << (32 - shift)
        keys.extend([0] * size)
        indices.extend([0] * size)
        for slot, (key, index) in zip(slots, group, strict=True):
            keys[start + slot] = key
            indices[start + slot] = index

    deltas = [i for matches in lists for i in matches]
    starts = list(accumulate(map(len, lists), initial=0))
    return f"""
        pub(super) const fn signature(key:u32,op:&Operand)->u32{{
            (key<<{bits}) | match op{{
                Operand::Register(r)=>r.class().0 as u32,
                Operand::Memory(_)=>{tags["Memory"]},
                Operand::Immediate(_)=>{tags["Immediate"]},
                Operand::Branch(_)=>{tags["Branch"]},
                Operand::FarBranch{{..}}=>{tags["FarBranch"]},
            }}
        }}
        pub(super) const fn candidates(mnemonic:usize,key:u32)->&'static [u8]{{
            static ROWS:[u16;{len(rows)}]={rows};
            static GROUPS:[(u16,u8,u32);{len(positions)}]={positions};
            static KEYS:[u32;{len(keys)}]={keys};
            static LISTS:[u16;{len(indices)}]={indices};
            static STARTS:[u16;{len(starts)}]={starts};
            static CODES:[u8;{len(deltas)}]={deltas};
            let (start,shift,factor)=GROUPS[ROWS[mnemonic] as usize];
            let i=start as usize+(key.wrapping_mul(factor)>>shift) as usize;
            if KEYS[i]!=key{{return &[];}}
            let list=LISTS[i] as usize;
            CODES.split_at(STARTS[list+1] as usize).0.split_at(STARTS[list] as usize).1
        }}
    """


def emit(names: list[str], signatures: dict[str, Shape]) -> str:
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
        "#[inline] pub(crate) const fn memory_index(&self)->Option<usize>{match self.slots{",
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
            "#[inline] pub(super) fn construct(code:Code, operands:&[Operand])->Result<Instruction,Error>{",
            "let sig=FORM_IDS[usize::from(code.0)]; let mut inst=Instruction::default();",
            "inst.decoded(code,OperandLayout::EMPTY,0);",
            "let layout=match operands {",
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
            f"[{','.join(pattern)}] if matches!(sig,{' | '.join(map(str, accepted))})=>{{{''.join(body)}OperandLayout::{name(slots)}}},"
        )
    text.extend(
        [
            "_=>return Err(if usize::from(OPERAND_FORMS[usize::from(sig)][0].count)==operands.len(){Error::OperandKind}else{Error::OperandCount}),",
            "}; inst.header.layout=layout; Ok(inst) }",
        ]
    )
    return "\n".join(text)
