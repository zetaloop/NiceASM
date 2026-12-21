from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cache

from .encoding import alternatives


@dataclass(frozen=True)
class Memory:
    source: str | int
    action: str
    extent: str | int
    space: str = "Linear"


@dataclass(frozen=True)
class Entry:
    table: str
    key: str
    register: str | None
    action: str


@dataclass(frozen=True)
class Leaf:
    selector: int
    registers: tuple[str, ...]
    flags: str
    memory: tuple[Memory, ...]
    modes: tuple[int, ...]
    entries: tuple[Entry, ...]
    transfer: str | None
    kernel: bool


# Intel SDM vol. 3D, SGX instruction leaf operations; 319433-063 ch. 7 and
# 343754-002 ch. 3 extend ENCLU. The 2024 SDM also describes EPC virtualization.
def family(name: str) -> Iterator[Leaf]:
    two = (0, 1, 2)
    long = (2,)
    status = ("@w", "ZF")
    cf_status = ("@w", "CF ZF")
    r, w, cr, cw = "r", "w", "cr", "cw"
    pg = "Within(4096)"

    def row(
        n: int,
        regs: str = "",
        flags: str = "",
        *memory: Memory,
        status: tuple[str, str] | None = None,
        modes: tuple[int, ...] = two,
        pages: tuple[tuple[str, str], ...] = (),
        keys: tuple[Entry, ...] = (),
        transfer: str | None = None,
        kernel: bool = False,
    ) -> Leaf:
        if status:
            regs += " " + status[0]
            flags = status[1]
        page_uses = {}
        if name == "ENCLU":
            page_uses.update(
                (m.source, "r")
                for m in memory
                if isinstance(m.source, str) and m.source in {"B", "C", "D"}
            )
        page_uses.update(pages)
        entries = (
            tuple(
                Entry("EnclavePages", "Page", reg, act)
                for reg, act in page_uses.items()
            )
            + keys
        )
        return Leaf(
            n, tuple(regs.split()), flags, memory, modes, entries, transfer, kernel
        )

    if name == "SM2":
        # Zhaoxin GMI §1. Address inputs come from the memory references.
        scratch = Memory("SI", "rw", 8192)
        result = Memory("DI", w, "Dynamic")
        key = Memory("BX", r, "Dynamic")
        digest = Memory("AX", r, 32)
        for n in (1, 2):
            yield row(
                n,
                "AXw CX CXw DIw",
                "",
                Memory("AX", r, "Counted(1)"),
                key,
                scratch,
                result,
            )
        yield row(4, "CXw DIw", "", digest, key, scratch, result)
        yield row(8, "CXw", "", digest, key, scratch, Memory("DI", r, "Dynamic"))
        yield row(16, "", "", scratch, result)
        for n in (17, 21, 18, 22):
            yield row(n, "CX", "", Memory("AX", r, "Dynamic"), scratch, result)
        yield row(
            32, "DIw", "", Memory("AX", r, "Dynamic"), key, scratch, Memory("DI", w, 32)
        )
        yield row(
            33, "CX DIw", "", digest, Memory("BX", r, "Counted(1)"), Memory("DI", w, 32)
        )
    elif name == "ENCLU":
        yield row(
            0, "B C D", "", Memory("B", r, 512), Memory("C", r, 64), Memory("D", w, 432)
        )
        yield row(1, "B C", "", Memory("B", r, 512), Memory("C", cw, 16), status=status)
        yield row(
            2,
            "B C @w Cw RIPw RSP RBP SSPcr SSPcw",
            "TF-",
            Memory("B", r, pg),
            Memory("B", cw, pg),
            Memory(0, cw, "Dynamic"),
            transfer="EnclaveEntry",
        )
        yield row(
            3,
            "B C RIPw SSPcr SSPcw",
            "TF-",
            Memory("B", r, pg),
            Memory("B", cw, pg),
            Memory(0, r, "Dynamic"),
            transfer="EnclaveEntry",
        )
        yield row(
            4, "B Cw RIPw SSPcw", "TF", Memory("Enclave", r, pg), transfer="EnclaveExit"
        )
        # EACCEPT inspects TCS fields when accepting a TCS. EMODPE uses only the target's EPCM entry.
        yield row(
            5,
            "B C",
            "",
            Memory("B", r, 64),
            Memory("C", cr, pg),
            status=status,
            pages=(("C", "rcw"),),
        )
        yield row(6, "B C", "", Memory("B", r, 64), pages=(("C", "rw"),))
        yield row(
            7,
            "B C D",
            "",
            Memory("B", r, 64),
            Memory("D", cr, 4096),
            Memory("C", cw, 4096),
            status=status,
            pages=(("C", "rcw"),),
        )
        yield row(8, "B", "", Memory("B", r, 256), status=status)
        yield row(9, "", "", Memory("Enclave", r, pg), Memory("Enclave", w, pg))
        yield row(
            10, "B C D", "", Memory("B", r, 64), Memory("C", cw, 768), status=status
        )
        yield row(
            11, "B C", "", Memory("B", r, 512), Memory("C", cw, 32), status=status
        )
    elif name == "ENCLS":
        yield row(
            0,
            "B C",
            "",
            Memory("B", r, 32),
            Memory(0, r, 4096),
            Memory(0, r, 64),
            Memory("C", w, 4096),
            pages=(("C", "rw"),),
        )
        yield row(
            1,
            "B C",
            "",
            Memory("B", r, 32),
            Memory(0, r, 4096),
            Memory(0, r, 64),
            Memory(0, "rw", pg),
            Memory("C", w, 4096),
            pages=(("C", "rw"),),
        )
        yield row(
            2,
            "B C D",
            "",
            Memory("B", r, 1808),
            Memory("C", "rw", pg),
            Memory("D", r, 304),
            status=status,
            pages=(("C", "r"),),
        )
        yield row(
            3,
            "C",
            "",
            Memory("C", cr, pg),
            Memory("Enclave", cw, pg),
            status=status,
            pages=(("C", "rcw"),),
        )
        yield row(
            4, "C Bcw", "", Memory("C", cr, 8), status=status, pages=(("C", "r"),)
        )
        yield row(5, "B C", "", Memory("C", cw, 8), status=status, pages=(("C", "r"),))
        yield row(
            6,
            "C",
            "",
            Memory("C", r, 256),
            Memory("Enclave", "rw", pg),
            pages=(("C", "r"),),
        )
        for n in (7, 8, 18, 19):
            yield row(
                n,
                "B C D",
                "",
                Memory("B", r, 32),
                Memory(0, r, 4096),
                Memory(0, r, 128),
                Memory(0, "rw", pg),
                Memory("D", "rw", 8),
                Memory("C", cw, 4096),
                status=status,
                pages=(("C", "rcw"), ("D", "r")),
            )
        yield row(9, "C", "", status=cf_status, pages=(("C", "rcw"),))
        yield row(10, "B C", "", Memory("C", w, 4096), pages=(("C", "rw"),))
        yield row(
            11,
            "B C D",
            "",
            Memory("B", r, 32),
            Memory("B", cw, 32),
            Memory("C", cr, 4096),
            Memory(0, cw, 4096),
            Memory(0, cw, 128),
            Memory("D", "rw", 8),
            status=cf_status,
            pages=(("C", "rcw"), ("D", "r")),
        )
        yield row(
            12, "C", "", Memory("C", "rw", pg), status=status, pages=(("C", "r"),)
        )
        yield row(
            13,
            "B C",
            "",
            Memory("B", r, 32),
            Memory(0, "rw", pg),
            Memory("C", w, 4096),
            pages=(("C", "rw"),),
        )
        for n in (14, 15):
            yield row(
                n, "B C", "", Memory("B", r, 64), status=status, pages=(("C", "rcw"),)
            )
        yield row(
            16,
            "B C",
            "",
            Memory("C", cr, pg),
            Memory("B", cw, 24),
            status=cf_status,
            pages=(("C", "r"),),
        )
        yield row(
            17, "C", "", Memory("C", "rw", pg), status=status, pages=(("C", "r"),)
        )
        yield row(24, "", "", status=cf_status)
    elif name == "ENCLV":
        for n in (0, 1):
            yield row(
                n,
                "B C",
                "",
                Memory("C", "rw", pg),
                status=status,
                pages=(("B", "r"), ("C", "r")),
            )
        yield row(
            2,
            "C D",
            "",
            Memory("D", r, 8),
            Memory("C", cw, pg),
            status=status,
            pages=(("C", "r"),),
        )
    elif name == "PCONFIG":
        yield row(
            0,
            "B",
            "",
            Memory("B", r, 192),
            status=status,
            keys=(Entry("MemoryKeys", "Field", "B", cw),),
        )
        yield row(
            1,
            "B",
            "",
            Memory("B", r, 192),
            status=status,
            modes=long,
            keys=(Entry("StorageKeys", "FlatField", "B", cw),),
        )
        yield row(
            2,
            "B C",
            "",
            Memory("C", r, 256),
            status=status,
            modes=long,
            keys=(Entry("StorageKeys", "Number", "BX", cw),),
        )
    elif name == "GETSEC":
        # SDM vol. 2D, Safer Mode Extensions: only the initiating logical processor.
        module = Memory("EBX", r, "Count(R::ECX)", "Physical")
        yield row(0, "EBX @w")
        yield row(
            2,
            "EBX ECX Bw Cw Dw RBPw RIP RIPw CS CSw DSw GDTR GDTRw CR0 CR0w CR4 CR4w DR7w",
            "reset",
            module,
            transfer="SecureLaunch",
            kernel=True,
        )
        yield row(3, "B EDX RIPw CR4 CR4w", transfer="SecureExit", kernel=True)
        yield row(
            4,
            "EBX ECX EDX RBPw RIPw CSw DSw ESw SSw GDTRw CR0 CR0w CR4w DR7w",
            "reset",
            module,
            transfer="SecureLaunch",
            kernel=True,
        )
        yield row(5, transfer="SecureExit", kernel=True)
        yield row(6, "EBX @w Bw Cw")
        yield row(7, "EBX", kernel=True)
        yield row(8, kernel=True)
    elif name == "SEAMOPS":
        # Intel 343754-002 §2.5; TDX module and loader vt_accessors.h describe the preserving-update leaves.
        report = (Memory("R9", cr, 48), Memory("R8", cr, 64), Memory("C", cw, 495))
        yield row(0, "@w", modes=long)
        yield row(1, "C D R8 R9", "", *report, status=status, modes=long)
        for n in (2, 3):
            yield row(
                n,
                "",
                "",
                status=cf_status,
                modes=long,
                keys=(Entry("SeamDatabase", "Table", None, cw),),
            )
        yield row(
            4,
            "R10w R11w R12w R13w R14w R15w",
            "",
            status=cf_status,
            modes=long,
            keys=(Entry("SeamDatabase", "Table", None, r),),
        )
        yield row(
            5,
            "C D R8 R9 R10 R11 R12 R13 R14",
            "",
            *report,
            status=status,
            modes=long,
            keys=(Entry("SeamDatabase", "Number", "R10", cr),),
        )
        yield row(6, "B", "", Memory("B", r, 256), status=status, modes=long)
        yield row(
            11,
            "C D",
            "",
            Memory("C", r, 128),
            Memory("D", cw, 32),
            status=cf_status,
            modes=long,
        )


@cache
def forms(name: str) -> tuple[Leaf, ...]:
    return tuple(family(name))


@cache
def rows(name: str, mode: int):
    return [r for r in forms(name) if mode in r.modes]


def register(word: str, mode: int) -> str:
    if word in {"@", "B", "C", "D"}:
        return ("R" if mode == 2 else "E") + {
            "@": "AX",
            "B": "BX",
            "C": "CX",
            "D": "DX",
        }[word]
    if word in {"RIP", "RSP", "RBP"} and mode != 2:
        return "E" + word[1:]
    return word


def flags(image: str):
    # SGX result leaves write ZF (sometimes CF); the other status bits are cleared.
    masks = {"CF": 1, "ZF": 1 << 6, "TF": 1 << 8}
    if not image:
        return (0,) * 6
    if image == "reset":
        return (0, 0, 0x3F7FD5, 0, 0, 0)
    if image == "TF-":
        return (masks["TF"], 0, masks["TF"], 0, 0, masks["TF"])
    if image == "TF":
        return (0, masks["TF"], 0, 0, 0, 0)
    written = sum(masks[f] for f in image.split())
    return (0, written, 0x8D5 & ~written, 0, 0, 0)


def possible_flags(leaves: list[Leaf]) -> tuple[int, ...]:
    result = [0] * 6
    for leaf in leaves:
        for n, mask in enumerate(flags(leaf.flags)):
            result[n] |= mask
    result[5] |= result[1] | result[2] | result[3] | result[4]
    return tuple(result)


def selection(plans: dict[int, int], unknown: int) -> str:
    arms = defaultdict(list)
    for n, plan in sorted(plans.items()):
        if plan != unknown:
            arms[plan].append(n)
    cases = "".join(f"Some({alternatives(keys)})=>{p}," for p, keys in arms.items())
    return f"match input{{{cases}_=>{unknown}}}" if cases else str(unknown)


def dispatch(name: str, m: int, encode: Callable[[list[Leaf], bool], int]) -> str:
    available = rows(name, m)

    def cases(group: list[Leaf]) -> str:
        known = dict.fromkeys((f.selector for f in forms(name)), 0)
        known.update((f.selector, encode([f], False)) for f in group)
        return selection(known, encode(group, True))

    normal = cases(available)
    if any(f.kernel for f in available):
        user = cases([f for f in available if not f.kernel])
        if user != normal:
            return f"if env.kernel()==Some(false){{{user}}}else{{{normal}}}"
    return normal


def lookups(tables: Iterable[dict], start: int) -> dict[str, int]:
    numbers = {}
    for table in tables:
        for key, expr in table.items():
            if isinstance(expr, str):
                table[key] = numbers.setdefault(expr, start + len(numbers))
    return numbers


def emit(choices: dict[str, int]) -> str:
    return (
        "fn selected(id:usize,input:Option<u64>,env:crate::x86::Environment)->usize{match id{"
        + "".join(f"{n}=>{expr}," for expr, n in choices.items())
        + "_=>unreachable!()}}\n"
    )


def selector(name: str) -> str:
    return {"SEAMOPS": "RAX", "RMPOPT": "RCX"}.get(name, "EAX")


def cpuid(unknown: int, ignored: int, read: int) -> str:
    # Intel SDM vol. 1 ch. 21; AMD extended cache, QoS and topology subleaves.
    simple = [
        0,
        1,
        2,
        3,
        5,
        6,
        9,
        10,
        0x15,
        0x16,
        0x19,
        0x1C,
        *range(0x80000000, 0x80000009),
    ]
    indexed = [
        4,
        7,
        0xB,
        0xD,
        0xF,
        0x10,
        0x12,
        0x14,
        0x17,
        0x18,
        0x1A,
        0x1B,
        *range(0x1D, 0x21),
        0x23,
        0x24,
        0x27,
        0x28,
        0x8000001D,
        0x80000020,
        0x80000026,
    ]
    return selection(
        dict.fromkeys(simple, ignored) | dict.fromkeys(indexed, read),
        unknown,
    )


def table_rules(codes: dict, checks: dict, access: dict) -> str:
    plans: dict[tuple[tuple[str, str, str], ...], int] = {(): 0}
    cases = defaultdict(list)
    contexts: dict[tuple[tuple[str, str], ...], int] = {(): 0}
    transfers = defaultdict(list)
    # AMD APM Vol. 3, RMP operations, and Vol. 2 §15.36.24, RMPOPT invalidation.
    region = "K::Physical(1<<30,Some(1<<30))"
    reverse_map = {
        "PSMASH": ("Physical(1<<21,Some(1<<21))", "ReadConditionalWrite"),
        "RMPUPDATE": ("Physical(4096,None)", "ReadConditionalWrite"),
        "RMPREAD": ("Physical(4096,Some(4096))", "Read"),
        "RMPQUERY": ("Guest{address_size:false,size_bit:None}", "Read"),
        "RMPADJUST": (
            "Guest{address_size:false,size_bit:Some(R::RCX)}",
            "ReadConditionalWrite",
        ),
        "PVALIDATE": (
            "Guest{address_size:true,size_bit:Some(R::ECX)}",
            "ReadConditionalWrite",
        ),
        "RMPCHKD": ("Scan", "Read"),
    }
    for name, d in sorted(codes.items()):
        family_rows = forms(d.mnemonic)
        if any(f.transfer for f in family_rows):

            def context(group, possible):
                values = tuple(
                    dict.fromkeys(
                        (f.transfer, "ConditionalWrite" if possible else "Write")
                        for f in group
                        if f.transfer
                    )
                )
                return contexts.setdefault(values, len(contexts))

            transfers[dispatch(d.mnemonic, 2, context)].append("Code::" + name)
        modes = {}
        for m in range(3):
            if not d.modes & (1 << m):
                continue
            leaves = rows(d.mnemonic, m)
            if not any(f.entries for f in leaves):
                continue

            def entries(group, possible, m=m):
                use = {}
                for f in group:
                    for e in f.entries:
                        key = (
                            f"K::{e.key}"
                            if e.register is None
                            else f"K::{e.key}(R::{register(e.register, m)})"
                        )
                        if not possible:
                            use[e.table, key, access[e.action]] = None
                        else:
                            if "r" in e.action:
                                use[e.table, key, "ConditionalRead"] = None
                            if "w" in e.action:
                                use[e.table, key, "ConditionalWrite"] = None
                return plans.setdefault(tuple(use), len(plans))

            modes[m] = dispatch(d.mnemonic, m, entries)
        if modes:
            expressions = defaultdict(list)
            for m, expr in modes.items():
                expressions[expr].append(m)
            first = max(expressions, key=lambda e: len(expressions[e]))
            expr = (
                first
                if len(expressions) == 1
                else (
                    "match e.env.code as u8{"
                    + "".join(
                        f"{alternatives(ms)}=>{e},"
                        for e, ms in expressions.items()
                        if e != first
                    )
                    + f"_=>{first}}}"
                )
            )
        elif d.mnemonic in reverse_map:
            key, action = reverse_map[d.mnemonic]
            plan = [("ReverseMap", "K::" + key, action)]
            if d.mnemonic in {"RMPREAD", "RMPUPDATE"}:
                plan.append(("ReverseMap", "K::Region", "ConditionalRead"))
            if d.mnemonic == "RMPUPDATE":
                plan.append(("ReverseMapOptimization", region, "ConditionalWrite"))
            expr = str(plans.setdefault(tuple(plan), len(plans)))
        elif d.mnemonic == "RMPOPT":
            check = (
                ("ReverseMap", region, "Read"),
                ("ReverseMapOptimization", region, "Write"),
            )
            query = (("ReverseMapOptimization", region, "Read"),)
            both = tuple((t, k, "Conditional" + a) for t, k, a in check + query)
            expr = selection(
                {
                    n: plans.setdefault(plan, len(plans))
                    for n, plan in enumerate((check, query))
                },
                plans.setdefault(both, len(plans)),
            )
        else:
            continue
        cases[expr].append("Code::" + name)
    guards = defaultdict(list)
    for name, guard in sorted(checks.items()):
        guards[guard].append("Code::" + name)
    data = ",".join(
        "&[" + ",".join(f"U(T::{tbl},{key},A::{act})" for tbl, key, act in plan) + "]"
        for plan in plans
    )
    return (
        "pub(crate) fn state_conditions(c:Code)->&'static [super::environment::When]{use super::environment::When as W;match c{"
        + "".join(f"{'|'.join(ns)}=>{expr}," for expr, ns in guards.items())
        + "_=>&[]}}\npub(crate) fn table_entries(e:super::Effects<'_>,input:Option<u64>)->&'static [super::state::TableUse]{"
        "use super::{Access as A,Register as R,StateTable as T,state::{TableUse as U,TableKey as K}};"
        f"static ROWS:[&[U];{len(plans)}]=[{data}];let row=match e.instruction.code(){{"
        + "".join(f"{'|'.join(ns)}=>{expr}," for expr, ns in cases.items())
        + "_=>0};ROWS[row]}\n"
        "pub(crate) fn leaf_transfers(c:Code,input:Option<u64>,env:super::Environment)->&'static [(super::ContextSwitch,super::Access)]{"
        "use super::{ContextSwitch as T,Access as A};"
        + f"static ROWS:[&[(T,A)];{len(contexts)}]=["
        + ",".join(
            "&[" + ",".join(f"(T::{k},A::{a})" for k, a in ctx) + "]"
            for ctx in contexts
        )
        + "];let id=match c{"
        + "".join(f"{'|'.join(ns)}=>{expr}," for expr, ns in transfers.items())
        + "_=>0};ROWS[id]}"
    )
