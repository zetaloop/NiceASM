import importlib
from collections import defaultdict
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

from .x86_encoding import Encodings, select

if TYPE_CHECKING:
    from .x86 import Definition

# Hardware inputs to XED's chip-mode controls, including the two independent model behaviours.
CONTROLS = {
    "P4": ("pause", "PAUSE"),
    "LZCNT": ("lzcnt", "LZCNT"),
    "TZCNT": ("tzcnt", "BMI1"),
    "MPXMODE": ("mpx", "MPX"),
    "CET": ("cet", "CET"),
    "CLDEMOTE": ("cldemote", "CLDEMOTE"),
    "PREFETCHIT": ("prefetchit", "ICACHE_PREFETCH"),
    "PREFETCHRST": ("prefetchrst", "MOVRS"),
    "WBNOINVD": ("wbnoinvd", "WBNOINVD"),
    "IBHF": ("ibhf", "BHI_CTRL"),
    "NO_APX": ("apx", "APX_F"),
    "MODE_FIRST_PREFIX": ("first_repeat", "FIRST_REPEAT"),
    "MODEP5": ("repeat_loop_condition", "REPEAT_LOOP_CONDITION"),
    "MODE_SHORT_UD0": ("short_ud0", "PPRO_UD0_SHORT"),
}
OPTIONS = {k: opt for k, (opt, _) in CONTROLS.items()}

# The SDM enumerates ENDBR with CPUID.07H.00H:EDX[20], independently of shadow stacks.
IBT = ("ENDBR32", "ENDBR64")


def selectors(enc: Encodings) -> tuple[str, int]:
    pages = defaultdict(lambda: defaultdict(set))
    ibt = set()
    for p in enc.patterns:
        if p.vv:
            continue
        tests = p.constraints
        controls = tests.keys() & OPTIONS.keys()
        if not controls:
            continue
        page = p.map_info.map_id, int(p.opcode, 0)
        for point in product(
            tests.get("REP", (0, 2, 3)),
            tests.get("MOD", range(4)),
            tests.get("REG", range(8)),
            tests.get("RM", range(8)),
        ):
            pages[page][point].update(controls)
            if p.ii.iclass in IBT:
                ibt.add((page, point))
    rows = []
    widest = 0
    for (mp, op), grid in sorted(pages.items()):
        points = {}
        by_modrm: dict[tuple[int, ...], set[str]] = defaultdict(set)
        for p in product((0, 2, 3), range(4), range(8), range(8)):
            fs = sorted(
                "CET_IBT" if k == "CET" and ((mp, op), p) in ibt else CONTROLS[k][1]
                for k in grid.get(p, ())
            )
            points[p] = "&[" + ",".join(f"Feature::{f}" for f in fs) + "]"
            by_modrm[p[1:]].update(fs)
        widest = max(widest, *(len(fs) for fs in by_modrm.values()))
        rule = select(points, ("rep", "mr>>6", "(mr>>3)&7", "mr&7"))
        rows.append(f"({mp},{op})=>{rule},")
    return (
        "pub(crate) fn selectors(map:u8,op:u8,rep:u8,mr:u8)->&'static [Feature]{match (map,op){"
        + "".join(rows)
        + "_=>&[],}}",
        widest,
    )


def generate(
    source: Path,
    encodings: Encodings,
    isa_sets: list[str],
    codes: dict[str, Definition],
    identifiers: Callable[[str, list[str], list[str]], str],
    output: Path,
) -> None:
    reader = importlib.import_module("cpuid_rdr")
    sets = reader.read_file(str(source))
    records = {}
    alternatives = {}
    for name in isa_sets[1:]:
        groups = []
        for group in sets.get("XED_ISA_SET_" + name.upper(), ()):
            terms = []
            for record in group.get_records():
                data = record.to_serializable()
                if records.setdefault(record.fname, data) != data:
                    raise ValueError(f"Inconsistent CPUID field {record.fname}")
                terms.append(record.fname)
            groups.append(tuple(terms))
        alternatives[name] = groups or [(name.upper(),)]

    records["CET_IBT"] = dict(
        leaf=7, subleaf=0, reg="EDX", bit_start=20, bit_end=20, value=1
    )
    alternatives["CET_IBT"] = [("CET_IBT",)]
    opaque = (
        {a for groups in alternatives.values() for g in groups for a in g}
        | {f for _, f in CONTROLS.values()}
    ) - records.keys()
    features = ["INVALID", *sorted(records), *sorted(opaque)]
    ids = {f: i for i, f in enumerate(features)}
    text = [
        identifiers("Feature", features, features),
        f"pub(crate) const WORDS:usize={(len(features) + 63) // 64};",
    ]
    tests = []
    intervals = defaultdict(list)
    # AVX10 (SDM Vol. 1, AVX10 enumeration) and ACE (ACE specification, CPUID enumeration) are inclusive versions.
    versions = {(0x24, 0, "EBX", 0, 7), (0x1D, 2, "EAX", 0, 7)}
    for f in features[1 : 1 + len(records)]:
        r = records[f]
        first, last = r["bit_start"], r["bit_end"]
        mask = ((1 << (last - first + 1)) - 1) << first
        minimum = r["value"] << first
        field = (r["leaf"], r["subleaf"], r["reg"], first, last)
        maximum = mask if field in versions else minimum
        intervals[field].append((f, minimum, maximum))
        tests.append(
            f"Cpuid{{leaf:{r['leaf']},subleaf:{r['subleaf']},register:Register::{r['reg']},mask:{mask},values:{minimum}..={maximum}}}"
        )
    text.extend(
        [
            "use crate::x86::{Register,cpu::Cpuid};",
            f"pub(crate) static CPUID:[Cpuid;{len(tests)}]=[{','.join(tests)}];",
        ]
    )
    lookup, width = selectors(encodings)
    # One prefix-order choice and one physical encoding requirement can accompany an opcode.
    text.extend([lookup, f"pub(crate) const AXES:usize={width + 2};"])
    text.append(
        "pub(crate) fn configure(f:Feature,o:&mut crate::x86::DecoderOptions,v:bool){match f{"
    )
    for k, (name, feature) in CONTROLS.items():
        test = f"Feature::{feature}" + ("|Feature::CET_IBT" if k == "CET" else "")
        text.append(f"{test}=>o.{name}=v,")
    text.append('_=>unreachable!("invalid decode control"),}}')
    # XED groups the escaped near Jcc, MOV CR/DR, FS/GS stack and two-operand IMUL with I86.
    escaped = sorted(
        c
        for c, d in codes.items()
        if d.isa_set == "I86" and d.opcode.space == 0 and d.opcode.map == 1
    )
    overrides = [(len(isa_sets), IBT), (isa_sets.index("I386"), escaped)]
    arms = "".join(
        "|".join(f"crate::x86::Code::{c}" for c in names) + f"=>{i},"
        for i, names in overrides
    )
    text.append(
        f"pub(crate) fn basis(code:crate::x86::Code)->usize{{match code{{{arms}_=>usize::from(code.isa_set().0)}}}}"
    )
    text.append("pub(crate) fn implied(f:Feature)->&'static [Feature]{match f{")
    for values in intervals.values():
        for f, lo, hi in values:
            implied = [
                f"Feature({ids[other]})"
                for other, a, b in values
                if other != f and a <= lo <= hi <= b
            ]
            if implied:
                text.append(f"Feature({ids[f]})=>&[{','.join(implied)}],")
    text.append("_=>&[],}}")
    groups = {}
    group_ids = []
    set_offsets = [0]
    for name in [*isa_sets, "CET_IBT"]:
        for g in alternatives.get(name, ()):
            group_ids.append(groups.setdefault(g, len(groups)))
        set_offsets.append(len(group_ids))
    terms = []
    group_offsets = [0]
    for g in groups:
        terms.extend(f"Feature({ids[a]})" for a in g)
        group_offsets.append(len(terms))
    for name, values in (
        ("SETS", set_offsets),
        ("ALTERNATIVES", group_ids),
        ("GROUPS", group_offsets),
    ):
        bits = next(b for b in (8, 16, 32) if max(values) < 1 << b)
        text.append(f"pub(crate) static {name}:[u{bits};{len(values)}]={values};")
    text.append(f"pub(crate) static TERMS:[Feature;{len(terms)}]=[{','.join(terms)}];")
    output.write_text("\n".join(text))
