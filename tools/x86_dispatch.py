from collections.abc import Sequence
from itertools import product
from math import prod
from typing import TYPE_CHECKING, NamedTuple

from .x86_encoding import Target, Tests, alternatives, target_rows

if TYPE_CHECKING:
    from .x86_legacy import Reader


class Params(NamedTuple):
    code: str
    layout: str
    banks: tuple[str, ...]

    def fields(self, banks: int) -> tuple[str, ...]:
        return (
            f"Header{{code:Code::{self.code},layout:OperandLayout::{self.layout}}}",
            *(f"Register::{b}" for b in self.banks),
            *("Register::INVALID",) * (banks - len(self.banks)),
        )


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
    index = ""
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
            term = column(expr[k], mapping, columns)
            index = f"({index})*{len(groups)}+{term}" if index else term
            fields.add(k)
    return " || ".join(guards), index, rows, fields


def emit_family(
    text: list[str],
    number: int,
    family: Family,
    rows: list[tuple[Params, ...]],
    readers: list[Reader],
) -> None:
    name = f"Family{number}"
    variants = rows[0]
    banks = max(len(p.banks) for p in variants)
    names = ["headers", *(f"bank{i}" for i in range(banks))]
    types = ["Header", *["Register"] * banks]
    values = [[p.fields(banks) for p in row] for row in rows]
    fields, access = [], []
    objects: list[list[str]] = [[] for _ in rows]
    indexed = False
    for i, (field, ty) in enumerate(zip(names, types, strict=True)):
        groups = [[variant[i] for variant in row] for row in values]
        if all(v == groups[0][0] for group in groups for v in group):
            access.append(groups[0][0])
            continue
        varies = any(len(set(group)) != 1 for group in groups)
        indexed |= varies
        fields.append(f"{field}:" + (f"[{ty};{len(variants)}]" if varies else ty))
        access.append(f"p.{field}" + ("[j]" if varies else ""))
        for obj, group in zip(objects, groups, strict=True):
            obj.append(f"{field}:" + (f"[{','.join(group)}]" if varies else group[0]))
    text.append(f"struct {name}{{{','.join(fields)}}}")
    params = ",".join(f"{name}{{{','.join(obj)}}}" for obj in objects)
    text.append(f"static PARAMS_{number}:[{name};{len(rows)}]=[{params}];")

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
        "input" if family.context or any(readers[i].opcode for i in calls) else "_"
    )
    text.append(
        f"impl Decode<u16> for {name}{{type Params=Self;#[inline(always)]"
        f"fn read({'p' if fields else '_'}:&Self,{decoder}:&mut Decoder<'_>,"
        f"{input_arg}:u16,inst:&mut Instruction)->Result<(),DecodeError>{{"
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
    text.append("}}")


PREFIXES = {
    0x0F: ("Escape", None),
    0x26: ("Prefix", 3),
    0x2E: ("Prefix", 1),
    0x36: ("Prefix", 6),
    0x3E: ("Prefix", 2),
    **dict.fromkeys(range(0x40, 0x50), ("Rex", None)),
    0x64: ("Prefix", 4),
    0x65: ("Prefix", 5),
    **dict.fromkeys((0x66, 0x67, 0xF2, 0xF3), ("Prefix", 0)),
    0xF0: ("Lock", None),
    **dict.fromkeys((0x62, 0x8F, 0xC4, 0xC5), ("VectorPrefix", None)),
    0xD5: ("Rex2", None),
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
    tables: dict[tuple[str, ...], int] = {}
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
                binding = "Handler::bind::<legacy::Invalid>(&())"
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
                        bool(used - {"Context", "Lock", "Repeat"}),
                        "Context" in used,
                    )
                    number, objects = families.setdefault(family, (len(families), {}))
                    i = objects.setdefault(tuple(t.params for t in group), len(objects))
                    binding = f"Handler::bind::<Family{number}>(&PARAMS_{number}[{i}])"
                if mp == 0 and op in PREFIXES:
                    raw.append(binding)
                    prefix, segment = PREFIXES[op]
                    if mode == 2 or prefix != "Rex":
                        binding = f"Handler::bind::<legacy::{prefix}>(&{segment if segment is not None else '()'})"
                page.append(binding)
            rows.append(tables.setdefault(tuple(page), len(tables)))
        by_mode.append(rows)
        alternate.append(raw)

    readers = list(shapes)
    for family, (number, objects) in families.items():
        emit_family(text, number, family, list(objects), readers)
    # The primary and 0F maps dispatch directly. Sparse extension maps share their bindings.
    pages_by_id = list(tables)
    for n in dict.fromkeys(n for mode in by_mode for n in mode[:2]):
        text.append(f"static MAP_{n}:[Handler<u16>;256]=[{','.join(pages_by_id[n])}];")
    for mp, name in enumerate(("PRIMARY", "SECONDARY")):
        rows = ",".join(f"&MAP_{mode[mp]}" for mode in by_mode)
        text.append(f"pub(crate) static {name}:[&[Handler<u16>;256];3]=[{rows}];")
    sparse = dict.fromkeys(n for mode in by_mode for n in mode[2:])
    pool = dict.fromkeys(binding for n in sparse for binding in pages_by_id[n])
    indices = {value: i for i, value in enumerate(pool)}
    ty = "u8" if len(pool) <= 256 else "u16"
    text.append(f"static EXTENDED:[Handler<u16>;{len(pool)}]=[{','.join(pool)}];")
    for n in sparse:
        text.append(
            f"static EXT_{n}:[{ty};256]={[indices[v] for v in pages_by_id[n]]};"
        )
    rows = ",".join(
        "[" + ",".join(f"&EXT_{n}" for n in mode[2:]) + "]" for mode in by_mode
    )
    text.append(f"static EXT_MAPS:[[&[{ty};256];{len(kinds) - 2}];3]=[{rows}];")
    text.append(
        "#[inline(always)]pub(crate)fn extended(mode:usize,map:usize,op:u8)->&'static Handler<u16>{"
        "&EXTENDED[usize::from(EXT_MAPS[mode][map-2][usize::from(op)])]}"
    )
    groups: dict[tuple[int, tuple[str, ...]], list[int]] = {}
    for op, variants in zip(
        sorted(PREFIXES), zip(*alternate, strict=True), strict=True
    ):
        groups.setdefault((kinds[0][op], variants), []).append(op)
    raw_kinds = [kind for kind, _ in groups]
    primary = [0 if op in PREFIXES else kind for op, kind in enumerate(kinds[0])]
    text.append(
        "#[inline(always)]pub(crate)fn modrm_kind(map:usize,op:u8)->u8{match map{"
    )
    for mp, row in enumerate([primary, *kinds[1:]]):
        values = set(row)
        if len(values) == 1:
            text.append(f"{mp}=>{row[0]},")
        elif values == {0, 1}:
            flags = ",".join("true" if kind else "false" for kind in row)
            text.append(
                f"{mp}=>{{static PRESENT:[bool;256]=[{flags}];u8::from(PRESENT[usize::from(op)])}},"
            )
        else:
            text.append(
                f"{mp}=>{{static KINDS:[u8;256]={row};KINDS[usize::from(op)]}},"
            )
    text.append("_=>unreachable!(),}}")
    text.append("pub(crate) fn raw(mode:usize,op:u8)->(u8,&'static Handler<u16>){")
    rows = ",".join(
        "[" + ",".join(row) + "]" for row in zip(*(v for _, v in groups), strict=True)
    )
    text.append(f"static ALT:[[Handler<u16>;{len(groups)}];3]=[{rows}];")
    text.append(f"static KINDS:[u8;{len(groups)}]={raw_kinds};let ix=match op{{")
    text.extend(f"{alternatives(ops)}=>{i}," for i, ops in enumerate(groups.values()))
    text.append(
        "_=>return(modrm_kind(0,op),&PRIMARY[mode][usize::from(op)])};(KINDS[ix],&ALT[mode][ix])}"
    )
    text.extend(
        f"static COLUMN_{i}:[u8;{len(v)}]={list(v)};" for v, i in columns.items()
    )
    return shapes
