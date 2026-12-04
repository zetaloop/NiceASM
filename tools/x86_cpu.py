import importlib
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path


def generate(
    source: Path,
    isa_sets: list[str],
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

    opaque = {
        a for groups in alternatives.values() for g in groups for a in g
    } - records.keys()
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
    for name in isa_sets:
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
