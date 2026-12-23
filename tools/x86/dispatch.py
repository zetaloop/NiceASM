from collections.abc import Sequence
from itertools import batched, product
from math import prod
from typing import TYPE_CHECKING, NamedTuple

from .encoding import Target, Tests, alternatives, target_rows

if TYPE_CHECKING:
    from .legacy import Reader


class Params(NamedTuple):
    code: str
    layout: str
    banks: tuple[str, ...]

    def fields(self, banks: int, shared_layout: bool) -> tuple[str, ...]:
        code = f"Code::{self.code}"
        return (
            code if shared_layout else header(code, self.layout),
            *(f"Register::{b}" for b in self.banks),
            *("Register::INVALID",) * (banks - len(self.banks)),
        )


def header(code: str, layout: str) -> str:
    return f"Header{{code:{code},layout:OperandLayout::{layout}}}"


class Family(NamedTuple):
    guard: str
    key: str
    slots: tuple[int, ...]
    readers: tuple[int, ...]
    decoder: bool
    context: bool


def column(source: str, mapping: list[int], columns: dict[bytes, int]) -> str:
    if mapping == list(range(len(mapping))):
        return f"usize::from({source})"
    if max(mapping) == 1:
        ones = [i for i, v in enumerate(mapping) if v]
        return f"usize::from(matches!({source},{alternatives(ones)}))"
    index = columns.setdefault(bytes(mapping), len(columns))
    return f"usize::from(COLUMN_{index}[usize::from({source})])"


def select(
    rules: tuple[tuple[int, Tests], ...],
    domains: dict[str, Sequence[int]],
    expr: dict[str, str],
    columns: dict[bytes, int],
) -> tuple[str, str, list[int], set[str]]:
    keys = {k for _, tests in rules for k, _ in tests}
    axes = [k for k in domains if k in keys]
    valid = {}
    for slot, tests in rules:
        conditions = dict(tests)
        for point in product(*(conditions.get(k, domains[k]) for k in axes)):
            if valid.setdefault(point, slot) != slot:
                raise ValueError(
                    f"Overlapping forms for {dict(zip(axes, point, strict=True))}"
                )

    # Remove independently illegal field values before comparing slices of the table.
    used = [sorted(set(values)) for values in zip(*valid, strict=True)]
    rows = [valid.get(point, -1) for point in product(*used)]
    sizes = list(map(len, used))
    guards, fields = [], set()
    terms = []
    for i, (k, values) in enumerate(zip(axes, used, strict=True)):
        if invalid := sorted(set(domains[k]) - set(values)):
            guards.append(f"matches!({expr[k]},{alternatives(invalid)})")
            fields.add(k)
        step = prod(sizes[i + 1 :])
        width = sizes[i] * step
        groups = {}
        mapping = [0] * (max(domains[k]) + 1)
        for j, value in enumerate(values):
            part = tuple(
                n
                for start in range(j * step, len(rows), width)
                for n in rows[start : start + step]
            )
            mapping[value] = groups.setdefault(part, len(groups))
        rows = [
            n
            for start in range(0, len(rows) // sizes[i], step)
            for part in groups
            for n in part[start : start + step]
        ]
        sizes[i] = len(groups)
        if len(groups) > 1:
            terms.append((column(expr[k], mapping, columns), len(groups)))
            fields.add(k)

    index = ""
    stride = len(rows)
    for term, size in terms:
        if index and stride == 8:
            # Share whole rows so the trailing fields can be evaluated during the lookup.
            blocks = {}
            ids = [
                blocks.setdefault(row, len(blocks))
                for row in batched(rows, stride, strict=True)
            ]
            # Account for the directory load and bounds checks in the generated handler.
            if len(blocks) <= 256 and len(ids) + stride * len(blocks) + 128 < len(rows):
                directory = columns.setdefault(bytes(ids), len(columns))
                index = f"usize::from(COLUMN_{directory}[{index}])"
                rows = [v for block in blocks for v in block]
        index = f"({index})*{size}+{term}" if index else term
        stride //= size
    return " || ".join(guards), index, rows, fields


def emit_family(
    text: list[str],
    number: int,
    family: Family,
    rows: list[tuple[Params, ...]],
    readers: list[Reader],
) -> None:
    if len(rows) > 256:
        raise ValueError(f"Family {number} exceeds u8 row index: {len(rows)}")
    name = f"Family{number}"
    variants = rows[0]
    banks = max(len(p.banks) for p in variants)
    layout = variants[0].layout
    shared = all(p.layout == layout for row in rows for p in row)
    names = ["codes" if shared else "headers", *(f"bank{i}" for i in range(banks))]
    types = ["Code" if shared else "Header", *["Register"] * banks]
    values = [[p.fields(banks, shared) for p in row] for row in rows]
    fields, access, local_consts = [], [], []
    objects: list[list[str]] = [[] for _ in rows]
    indexed = False
    single = len(rows) == 1
    for i, (field, ty) in enumerate(zip(names, types, strict=True)):
        groups = [[variant[i] for variant in row] for row in values]
        if all(v == groups[0][0] for group in groups for v in group):
            access.append(groups[0][0])
            continue
        varies = any(len(set(group)) != 1 for group in groups)
        indexed |= varies
        if single:
            const_name = field.upper()
            local_consts.append(
                f"const {const_name}:[{ty};{len(variants)}]=[{','.join(groups[0])}];"
            )
            access.append(f"{const_name}[j]")
        else:
            fields.append(f"{field}:" + (f"[{ty};{len(variants)}]" if varies else ty))
            access.append(f"p.{field}" + ("[j]" if varies else ""))
            for obj, group in zip(objects, groups, strict=True):
                obj.append(
                    f"{field}:" + (f"[{','.join(group)}]" if varies else group[0])
                )
    if fields:
        text.append(f"struct {name}{{{','.join(fields)}}}")
        params = ",".join(f"{name}{{{','.join(obj)}}}" for obj in objects)
        text.append(f"static PARAMS_{number}:[{name};{len(rows)}]=[{params}];")

    if shared:
        access[0] = header(access[0], layout)
    calls = {}
    for idx, p in zip(family.readers, variants, strict=True):
        reader = readers[idx]
        args = ["d"] if reader.decoder else []
        args.extend(["inst", *access[: 1 + len(p.banks)]])
        if reader.opcode:
            args.append("input as u8")
        calls[idx] = f"read_{idx}({','.join(args)})"
    decoder = "d" if family.decoder or any(readers[i].decoder for i in calls) else "_"
    input_arg = (
        "input"
        if fields or family.context or any(readers[i].opcode for i in calls)
        else "_"
    )
    text.append(
        f"fn family_{number}({decoder}:&mut Decoder<'_>,"
        f"{input_arg}:u32,inst:&mut Instruction)->Result<(),DecodeError>{{"
    )
    text.extend(local_consts)
    if fields:
        text.append(
            f"let p=PARAMS_{number}.get(usize::from((input>>16)as u8))"
            f".ok_or(DecodeError::InvalidInstruction)?;"
        )
    invalid = "return Err(DecodeError::InvalidInstruction);"
    if family.guard:
        text.append(f"if {family.guard}{{{invalid}}}")
    index = family.key or "0"
    missing = len(variants)
    if family.slots != tuple(range(missing)):
        if missing == 1:
            bad = alternatives(i for i, n in enumerate(family.slots) if n == missing)
            text.append(f"if matches!({index},{bad}){{{invalid}}}")
            index = "0"
        else:
            ty = "u8" if max(family.slots) < 256 else "u16"
            text.append(f"const IDS:[{ty};{len(family.slots)}]={list(family.slots)};")
            text.append(f"let ix=usize::from(IDS[{index}]);")
            if missing in family.slots:
                text.append(f"if ix=={missing}{{{invalid}}}")
            index = "ix"
    if indexed or len(calls) > 1:
        text.append(f"let j={index};")
    if len(calls) == 1:
        text.extend(calls.values())
    else:
        text.append("match j{")
        last = next(reversed(calls))
        for idx, call in calls.items():
            pattern = (
                "_"
                if idx == last
                else alternatives(i for i, n in enumerate(family.readers) if n == idx)
            )
            text.append(f"{pattern}=>{call},")
        text.append("}")
    text.append("}")


PREFIXES = {
    0x0F: ("escape", 0),
    0x26: ("prefix", 3),
    0x2E: ("prefix", 1),
    0x36: ("prefix", 6),
    0x3E: ("prefix", 2),
    **dict.fromkeys(range(0x40, 0x50), ("rex", 0)),
    0x64: ("prefix", 4),
    0x65: ("prefix", 5),
    **dict.fromkeys((0x66, 0x67, 0xF2, 0xF3), ("prefix", 0)),
    0xF0: ("lock", 0),
    0x62: ("vector_prefix::<true>", 0),
    **dict.fromkeys((0x8F, 0xC4, 0xC5), ("vector_prefix::<false>", 0)),
    0xD5: ("rex2", 0),
}


def emit(
    text: list[str],
    pages: dict,
    specs: list[Target[Reader, Params]],
    kinds: list[list[int]],
    domains: dict,
    expr: dict,
) -> dict[Reader, int]:
    shapes, columns = {}, {}
    families: dict[Family, tuple[int, dict[tuple[Params, ...], int]]] = {}
    handler_ids: dict[str, int] = {"legacy::invalid": 0}
    tables: dict[tuple[int, ...], int] = {}
    by_mode = []
    alternate = []
    for mode in range(3):
        contexts = [
            (mode * 2 + osz + w * 2, rex)
            for rex in (range(3) if mode == 2 else (0,))
            for w in range(1 + bool(rex))
            for osz in range(2)
        ]
        domain = {**domains, "Context": range(len(contexts))}
        rows = []
        raw = []
        for mp in range(len(kinds)):
            page = []
            for op in range(256):
                rules = []
                for ctx, (lane, rex) in enumerate(contexts):
                    known = {"Rex": rex}
                    if not rex:
                        known["B"] = 0
                    if rex != 2:
                        known["B4"] = 0
                    for n, tests in pages.get((mp, op), {}).get(lane, ()):
                        if all(k not in known or known[k] in vs for k, vs in tests):
                            remaining = tuple(
                                (k, vs) for k, vs in tests if k not in known
                            )
                            rules.append(
                                (specs[n - 1], (*remaining, ("Context", (ctx,))))
                            )
                modrm = 0 if mp == 4 else kinds[mp][op]
                entry = modrm << 24
                if rules:
                    targets, numbered = target_rows(rules)
                    guard, key, grid, used = select(
                        numbered,
                        domain,
                        expr,
                        columns,
                    )
                    available = list(dict.fromkeys(v for v in grid if v != -1))
                    positions = {v: i for i, v in enumerate(available)}
                    slots = tuple(positions.get(v, len(available)) for v in grid)
                    group = [targets[v] for v in available]
                    reads = tuple(
                        shapes.setdefault(t.operation, len(shapes)) for t in group
                    )
                    family = Family(
                        guard,
                        key,
                        slots,
                        reads,
                        any("d." in expr[k] for k in used),
                        "Context" in used,
                    )
                    number, objects = families.setdefault(family, (len(families), {}))
                    row = objects.setdefault(
                        tuple(t.params for t in group), len(objects)
                    )
                    hid = handler_ids.setdefault(f"family_{number}", len(handler_ids))
                    entry = (modrm << 24) | (row << 16) | hid
                if mp == 0 and op in PREFIXES:
                    raw.append(entry)
                    prefix, segment = PREFIXES[op]
                    if mode == 2 or prefix != "rex":
                        hid = handler_ids.setdefault(
                            f"legacy::{prefix}", len(handler_ids)
                        )
                        entry = (segment << 16) | hid
                page.append(entry)
            rows.append(tables.setdefault(tuple(page), len(tables)))
        by_mode.append(rows)
        alternate.append(raw)

    readers = list(shapes)
    for family, (number, objects) in families.items():
        emit_family(text, number, family, list(objects), readers)
    text.append(
        f"pub(crate) static HANDLERS:[Handler;{len(handler_ids)}]=[{','.join(handler_ids)}];"
    )
    # The primary and 0F maps dispatch directly. Sparse extension maps share their bindings.
    pages_by_id = list(tables)
    for n in dict.fromkeys(n for mode in by_mode for n in mode[:2]):
        entries = ",".join(f"Entry({v})" for v in pages_by_id[n])
        text.append(f"static MAP_{n}:[Entry;256]=[{entries}];")
    for mp, name in enumerate(("PRIMARY", "SECONDARY")):
        rows = ",".join(f"&MAP_{mode[mp]}" for mode in by_mode)
        text.append(f"pub(crate) static {name}:[&[Entry;256];3]=[{rows}];")
    sparse = dict.fromkeys(n for mode in by_mode for n in mode[2:])
    pool = dict.fromkeys(entry for n in sparse for entry in pages_by_id[n])
    indices = {value: i for i, value in enumerate(pool)}
    ty = "u8" if len(pool) <= 256 else "u16"
    ext_entries = ",".join(f"Entry({v})" for v in pool)
    text.append(f"static EXTENDED:[Entry;{len(pool)}]=[{ext_entries}];")
    for n in sparse:
        text.append(
            f"static EXT_{n}:[{ty};256]={[indices[v] for v in pages_by_id[n]]};"
        )
    rows = ",".join(
        "[" + ",".join(f"&EXT_{n}" for n in mode[2:]) + "]" for mode in by_mode
    )
    text.append(f"static EXT_MAPS:[[&[{ty};256];{len(kinds) - 2}];3]=[{rows}];")
    text.append(
        "#[inline(always)]pub(crate)fn extended(bitness:usize,map:usize,op:u8)->Entry{"
        "EXTENDED[usize::from(EXT_MAPS[bitness][map-2][usize::from(op)])]}"
    )
    groups: dict[tuple[int, ...], list[int]] = {}
    for op, variants in zip(
        sorted(PREFIXES), zip(*alternate, strict=True), strict=True
    ):
        groups.setdefault(variants, []).append(op)
    text.append("pub(crate) fn raw(bitness:usize,op:u8)->Entry{")
    rows = ",".join(
        "[" + ",".join(f"Entry({v})" for v in row) + "]"
        for row in zip(*groups, strict=True)
    )
    text.append(f"static ALT:[[Entry;{len(groups)}];3]=[{rows}];")
    text.append("let ix=match op{")
    text.extend(f"{alternatives(ops)}=>{i}," for i, ops in enumerate(groups.values()))
    text.append("_=>return PRIMARY[bitness][usize::from(op)]};ALT[bitness][ix]}")
    single = alternatives(
        op for op, (kind, _) in PREFIXES.items() if kind in {"prefix", "lock"}
    )
    rex = alternatives(op for op, (kind, _) in PREFIXES.items() if kind == "rex")
    text.append(
        f"pub(crate) const fn is_prefix(op:u8,long:bool)->bool{{matches!(op,{single}) || (long && matches!(op,{rex}))}}"
    )
    text.extend(
        f"static COLUMN_{i}:[u8;{len(v)}]={list(v)};" for v, i in columns.items()
    )
    return shapes
