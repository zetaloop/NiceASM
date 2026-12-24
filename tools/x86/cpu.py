import importlib
from collections import defaultdict
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

from .encoding import select

if TYPE_CHECKING:
    from .forms import Definition

# Hardware inputs to XED's chip-mode controls, including the two independent model behaviours.
CONTROLS = {
    "P4": ("pause", "PAUSE"),
    "LZCNT": ("lzcnt", "LZCNT"),
    "TZCNT": ("tzcnt", "BMI1"),
    "MPXMODE": ("mpx", "MPX"),
    "CET": ("cet_ss", "CET"),
    "CET_IBT": ("cet_ibt", "CET_IBT"),
    "CLDEMOTE": ("cldemote", "CLDEMOTE"),
    "PREFETCH": ("prefetch_aliases", "PREFETCH"),
    "PREFETCHWT1": ("prefetch_wt1", "PREFETCHWT1"),
    "PREFETCHIT": ("prefetchit", "ICACHE_PREFETCH"),
    "PREFETCHRST": ("prefetchrst", "MOVRS"),
    "WBNOINVD": ("wbnoinvd", "WBNOINVD"),
    "SEV_ES": ("sev_es", "SEV_ES"),
    "IBHF": ("ibhf", "BHI_CTRL"),
    "NO_APX": ("apx", "APX_F"),
    "MODE_FIRST_PREFIX": ("first_repeat", "FIRST_REPEAT"),
    "MODEP5": ("repeat_loop_condition", "REPEAT_LOOP_CONDITION"),
    "MODE_SHORT_UD0": ("short_ud0", "PPRO_UD0_SHORT"),
}
OPTIONS = {k: opt for k, (opt, _) in CONTROLS.items()}

# The SDM enumerates ENDBR with CPUID.07H.00H:EDX[20], independently of shadow stacks.
IBT = ("ENDBR32", "ENDBR64")


PREFETCH_MODES = {
    "Reserved": (False, False),
    "PrefetchWt1": (False, True),
    "Aliases": (True, False),
}


def option(name: str, obj: str) -> str:
    match name:
        case "cet_ss":
            return f"{obj}.cet.shadow_stack()"
        case "cet_ibt":
            return f"{obj}.cet.ibt()"
        case "prefetch_aliases":
            return f"({obj}.prefetch == crate::x86::PrefetchMode::Aliases)"
        case "prefetch_wt1":
            return f"({obj}.prefetch == crate::x86::PrefetchMode::PrefetchWt1)"
        case _:
            return f"{obj}.{name}"


def controls(patterns: list):
    # NOP and the instruction it aliases must consult the same feature.
    def key(p):
        return (
            p.map_info.map_id,
            p.opcode,
            tuple(
                tuple(sorted(p.constraints.get(k, ()))) for k in ("MOD", "REG", "RM")
            ),
        )

    ibt = {key(p) for p in patterns if p.ii.iclass in IBT}
    wt1 = {key(p) for p in patterns if p.ii.iclass == "PREFETCHWT1"}
    for p in patterns:
        pred = p.constraints
        if "CET" in pred and key(p) in ibt:
            pred = dict(pred)
            pred["CET_IBT"] = pred.pop("CET")
        if p.map_info.map_id == 1 and int(p.opcode, 0) == 0x0D:
            if p.ii.iclass == "PREFETCHWT1":
                pred = dict(pred, PREFETCHWT1=(1,))
            elif p.ii.iclass in {"PREFETCH_RESERVED", "NOP"}:
                pred = dict(pred, PREFETCH=(0,))
                if key(p) in wt1:
                    pred["PREFETCHWT1"] = (0,)
        yield p, pred


def recognition(text: list[str], pages: dict, specs: list, domains: dict) -> None:
    features = {name.title().replace("_", ""): f for name, f in CONTROLS.values()}
    domains = {**domains, "Rex": range(3)}
    expr = {
        "Lane": "lane",
        "Repeat": "rep",
        "Mod": "mr>>6",
        "Reg": "(mr>>3)&7",
        "Rm": "mr&7",
    }
    groups = defaultdict(set)
    widest = 0
    for lanes in pages.values():
        rows = defaultdict(list)
        for lane, rules in lanes.items():
            for idx, tests in rules:
                code = specs[idx - 1].params.code
                d = dict(tests)
                rows[code].append((lane, idx, d))
        for code, rs in rows.items():
            keys = set().union(*(d.keys() for _, _, d in rs))
            switches = sorted(keys & features.keys())
            if not switches:
                continue
            fields = sorted(keys - features.keys())
            grid = defaultdict(dict)
            for lane, idx, d in rs:
                for point in product((lane,), *(d.get(k, domains[k]) for k in fields)):
                    choices = grid[point]
                    for setting in product(*(d.get(k, (0, 1)) for k in switches)):
                        choices[setting] = idx
            values = {}
            for point, choices in grid.items():
                if len(set(choices.values())) != 1:
                    raise ValueError(f"CPU selection changes the fields of {code}")
                selectors = [features[k] for k in switches]
                axes = [
                    j
                    for j in range(len(switches))
                    if any(
                        (*s[:j], 1 - s[j], *s[j + 1 :]) not in choices for s in choices
                    )
                ]
                accepted = {sum(s[j] << k for k, j in enumerate(axes)) for s in choices}
                mask = sum(1 << s for s in accepted)
                selected = [selectors[j] for j in axes]
                if selected == ["ICACHE_PREFETCH"]:
                    # The instruction's ISA set accepts either flag; a NOP needs both absent.
                    selected = [] if mask == 2 else ["ICACHE_PREFETCH", "PREFETCHI"]
                    mask = 1
                terms = ",".join(f"Feature::{f}" for f in selected)
                values[point] = f"(&[{terms}],{mask})"
                widest = max(widest, len(selected))
            used = set()
            body = select(
                values, tuple(expr.get(k, k) for k in ("Lane", *fields)), used
            )
            if used - set(expr.values()):
                raise ValueError(f"Missing CPU selection inputs for {code}: {used}")
            groups[str(body)].add(code)
    text.extend(
        [
            "use crate::x86::Feature;",
            f"pub(crate) const AXES:usize={2 * widest + 2};",
            "pub(crate) fn recognition(code:Code,lane:u8,rep:u8,mr:u8)->(&'static [Feature],usize){match code{",
            *(
                "|".join(f"Code::{c}" for c in sorted(cs)) + f"=>{r},"
                for r, cs in sorted(groups.items())
            ),
            "_=>(&[],1),}}",
        ]
    )


def generate(
    source: Path,
    isa_sets: list[str],
    codes: dict[str, Definition],
    identifiers: Callable[[str, list[str], list[str]], str],
    output: Path,
) -> None:
    reader = importlib.import_module("cpuid_rdr")
    cpuid = reader.read_file(str(source))
    records = {}
    alternatives = {}
    for name in [*isa_sets[1:], "PREFETCHW"]:
        groups = []
        for group in cpuid.get("XED_ISA_SET_" + name.upper(), ()):
            terms = []
            for record in group.get_records():
                data = record.to_serializable()
                if records.setdefault(record.fname, data) != data:
                    raise ValueError(f"Inconsistent CPUID field {record.fname}")
                terms.append(record.fname)
            groups.append(tuple(terms))
        alternatives[name] = groups or [(name.upper(),)]

    # Intel SDM Vol. 1 and AMD APM Vol. 3, CPUID feature enumeration.
    for field in (
        "CET_IBT.7.0.EDX[20]",
        "SVM.80000001.0.ECX[2]",
        "XOP.80000001.0.ECX[11]",
        "SKINIT.80000001.0.ECX[12]",
        "LWP.80000001.0.ECX[15]",
        "FMA4.80000001.0.ECX[16]",
        "TBM.80000001.0.ECX[21]",
        "SYSCALL.80000001.0.EDX[11]",
        "MMXEXT.80000001.0.EDX[22]",
        "3DNOWEXT.80000001.0.EDX[30]",
        "3DNOW.80000001.0.EDX[31]",
        "LWPVAL.8000001C.0.EDX[1]",
        "SVML.8000000A.0.EDX[2]",
        "CLZERO.80000008.0.EBX[0]",
        "AMD_INVLPGB.80000008.0.EBX[3]",
        "INVLPGB_NESTED_PAGES.80000008.0.EBX[21]",
        "ENHANCED_TLBI.8000000A.0.ECX[5]",
        "SEV_ES.8000001F.0.EAX[3]",
        "VMGEXIT_PARAMETER.8000001F.0.EAX[17]",
        "RMPQUERY.8000001F.0.EAX[6]",
        "RMPREAD.8000001F.0.EAX[21]",
        "PREFETCHI.80000021.0.EAX[20]",
        "RMPOPT.80000025.0.EDX[0]",
        "RMPCHKD.80000025.0.EDX[2]",
    ):
        record = reader.cpuid_record_t(field)
        records[record.fname] = record.to_serializable()
    # Zhaoxin PadLock and GMI instruction set references, CPUID flags.
    for feature, bit in (
        ("SM2", 0),
        ("CCS", 4),
        ("RNG2", 22),
        ("PHE2", 25),
        ("RSA", 27),
    ):
        for suffix, n in (("", bit), ("_EN", bit + 1)):
            record = reader.cpuid_record_t(f"{feature}{suffix}.C0000001.0.EDX[{n}]")
            records[record.fname] = record.to_serializable()
    alternatives["CET_IBT"] = [("CET_IBT",)]
    alternatives["SEV_ES"] = [("SVM", "SEV_ES")]
    # VIA PadLock Programming Guide §1: the enable bits reflect MSR state.
    for group, feature in (
        ("RNG", "RNG"),
        ("AES", "AES"),
        ("SHA", "SHA"),
        ("MONTMUL", "PMM"),
    ):
        alternatives["VIA_PADLOCK_" + group] = [("VIA_PADLOCK_" + feature,)]
    alternatives["CR4_ACCESS"] = [("I386", "CR4")]
    # AMD APM Vol. 2 §§15.4, 15.31: SKINIT and STGI can execute with SVME clear.
    alternatives["SKINIT_ACCESS"] = [("SVM",), ("SKINIT",), ("SVML",)]
    # AMD 22466 Table 1 and APM Vol. 2 Table 13-13 distinguish subsets within XED's sets.
    alternatives["3DNOWEXT"] = [("3DNOWEXT",)]
    alternatives["LWPVAL"] = [("LWP", "LWPVAL")]
    alternatives["AMD"] = [("SYSCALL_LEGACY",)]
    alternatives["SEP_LONG"] = [("SEP_LONG",)]
    alternatives["SSE_PREFETCH"] = [("SSE",), ("MMXEXT",)]
    alternatives["PREFETCH"] = [("PREFETCH",)]
    alternatives["PREFETCHW"].append(("PREFETCH",))
    alternatives["ICACHE_PREFETCH"].append(("PREFETCHI",))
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
    text.append(
        "pub(crate) fn configure(f:Feature,o:&mut crate::x86::DecoderOptions,v:bool){match f{"
    )
    for k, (name, feature) in CONTROLS.items():
        test = f"Feature::{feature}"
        if k == "PREFETCHIT":
            test += "|Feature::PREFETCHI"
        if k == "CET":
            text.append(f"{test}=>o.cet=crate::x86::Cet::new(v,o.cet.ibt()),")
        elif k == "CET_IBT":
            text.append(f"{test}=>o.cet=crate::x86::Cet::new(o.cet.shadow_stack(),v),")
        elif k in {"PREFETCH", "PREFETCHWT1"}:
            mode = "Aliases" if k == "PREFETCH" else "PrefetchWt1"
            text.append(
                f"{test}=>{{if v{{o.prefetch=crate::x86::PrefetchMode::{mode}}}else if o.prefetch==crate::x86::PrefetchMode::{mode}{{o.prefetch=crate::x86::PrefetchMode::Reserved}}}},"
            )
        else:
            text.append(f"{test}=>o.{name}=v,")
    text.append('_=>unreachable!("invalid decode control"),}}')
    text.append(
        "pub(crate) fn configure_target(o:&mut crate::x86::DecoderOptions,cpu:&(impl crate::x86::cpu::Target+?Sized)){"
    )
    for key, (_, feature) in CONTROLS.items():
        if key in {"PREFETCH", "PREFETCHWT1"}:
            continue
        query = f"cpu.feature(Feature::{feature})"
        if key == "PREFETCHIT":
            query = "crate::x86::IsaSet::ICACHE_PREFETCH.supported_by(cpu)"
        text.append(f"if let Some(v)={query}{{configure(Feature::{feature},o,v);}}")
    text.append(
        "o.prefetch=match (cpu.feature(Feature::PREFETCH),cpu.feature(Feature::PREFETCHWT1)){"
    )
    for mode, (aliases, wt1) in PREFETCH_MODES.items():
        text.append(
            f"(Some({str(aliases).lower()}),Some({str(wt1).lower()}))=>crate::x86::PrefetchMode::{mode},"
        )
    text.append("_=>o.prefetch,};}")
    # XED groups the escaped near Jcc, MOV CR/DR, FS/GS stack and two-operand IMUL with I86.
    escaped = sorted(
        c
        for c, d in codes.items()
        if d.isa_set == "I86" and d.opcode.space == 0 and d.opcode.map == 1
    )
    sets = [
        *isa_sets,
        "CET_IBT",
        "CR4_ACCESS",
        "SKINIT_ACCESS",
        "3DNOWEXT",
        "LWPVAL",
        "SEP_LONG",
        "PREFETCH",
        "PREFETCHW",
    ]
    overrides = [
        (sets.index("CET_IBT"), IBT),
        (sets.index("I386"), escaped),
        (sets.index("SKINIT_ACCESS"), ("SKINIT_EAX", "STGI")),
        (sets.index("PREFETCH"), ("PREFETCH_EXCLUSIVE_MEMMPREFETCH",)),
        (sets.index("PREFETCHW"), ("PREFETCHW_0F0DR1", "PREFETCHW_0F0DR3")),
        (
            sets.index("3DNOWEXT"),
            sorted(
                c
                for c, d in codes.items()
                if d.isa_set == "3DNOW"
                and d.opcode.byte in {0x0C, 0x1C, 0x8A, 0x8E, 0xBB}
            ),
        ),
        (
            sets.index("LWPVAL"),
            sorted(c for c, d in codes.items() if d.mnemonic == "LWPVAL"),
        ),
    ]
    conditional = defaultdict(list)
    for c, d in codes.items():
        if d.isa_set == "SEP":
            conditional[("bits==Bitness::Bits64", sets.index("SEP_LONG"))].append(c)
        for op in d.operands:
            # Intel 386 PRM §14.2; SDM Vol. 3B, Architecture Compatibility: CR4 came after CR0..CR3.
            if "CR4" in op.registers:
                conditional[
                    (
                        "bits!=Bitness::Bits64 && (modrm >> 3 & 7) == 4",
                        sets.index("CR4_ACCESS"),
                    )
                ].append(c)
            if d.isa_set == "I86" and d.opcode.map == 0 and op.registers & {"FS", "GS"}:
                conditional[
                    (
                        "bits==Bitness::Bits16 && matches!(modrm >> 3 & 7,4|5)",
                        isa_sets.index("I386"),
                    )
                ].append(c)
    special = "".join(
        "|".join(f"Code::{c}" for c in sorted(cs)) + f" if {cond}=>{idx},"
        for (cond, idx), cs in sorted(conditional.items())
    )
    arms = "".join(
        "|".join(f"crate::x86::Code::{c}" for c in names) + f"=>{i},"
        for i, names in overrides
    )
    text.append(
        f"pub(crate) fn basis(code:crate::x86::Code,bits:crate::x86::Bitness,modrm:u8)->usize{{use crate::x86::{{Bitness,Code}};match code{{{special}{arms}_=>usize::from(code.isa_set().0)}}}}"
    )
    text.append("pub(crate) const fn implied(f:Feature)->&'static [Feature]{match f{")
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
    for name in sets:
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
