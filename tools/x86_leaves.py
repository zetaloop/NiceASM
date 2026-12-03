from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cache

from .x86_encoding import alternatives


@dataclass(frozen=True)
class Leaf:
    selector: int
    registers: tuple[str, ...]
    flags: str
    modes: tuple[int, ...]
    transfer: str | None
    kernel: bool


# Intel SDM vol. 3D, SGX instruction leaf operations; 319433-063 ch. 7 and
# 343754-002 ch. 3 extend ENCLU. The 2024 SDM also describes EPC virtualization.
def family(name: str) -> Iterator[Leaf]:
    two = (0, 1, 2)
    long = (2,)
    status = ("@w", "ZF")
    cf_status = ("@w", "CF ZF")

    def row(
        n: int,
        regs: str = "",
        flags: str = "",
        *,
        status: tuple[str, str] | None = None,
        modes: tuple[int, ...] = two,
        transfer: str | None = None,
        kernel: bool = False,
    ) -> Leaf:
        if status:
            regs += " " + status[0]
            flags = status[1]
        return Leaf(n, tuple(regs.split()), flags, modes, transfer, kernel)

    if name == "ENCLU":
        yield row(0, "B C D", "")
        yield row(1, "B C", "", status=status)
        yield row(
            2, "B C @w Cw RIPw RSP RBP SSPcr SSPcw", "TF-", transfer="EnclaveEntry"
        )
        yield row(3, "B C RIPw SSPcr SSPcw", "TF-", transfer="EnclaveEntry")
        yield row(4, "B Cw RIPw SSPcw", "TF", transfer="EnclaveExit")
        yield row(5, "B C", "", status=status)
        yield row(6, "B C", "")
        yield row(7, "B C D", "", status=status)
        yield row(8, "B", "", status=status)
        yield row(9, "", "")
        yield row(10, "B C D", "", status=status)
        yield row(11, "B C", "", status=status)
    elif name == "ENCLS":
        yield row(0, "B C", "")
        yield row(1, "B C", "")
        yield row(2, "B C D", "", status=status)
        yield row(3, "C", "", status=status)
        yield row(4, "C Bcw", "", status=status)
        yield row(5, "B C", "", status=status)
        yield row(6, "C", "")
        for n in (7, 8, 18, 19):
            yield row(n, "B C D", "", status=status)
        yield row(9, "C", "", status=cf_status)
        yield row(10, "B C", "")
        yield row(11, "B C D", "", status=cf_status)
        yield row(12, "C", "", status=status)
        yield row(13, "B C", "")
        for n in (14, 15):
            yield row(n, "B C", "", status=status)
        yield row(16, "B C", "", status=cf_status)
        yield row(17, "C", "", status=status)
        yield row(24, "", "", status=cf_status)
    elif name == "ENCLV":
        for n in (0, 1):
            yield row(n, "B C", "", status=status)
        yield row(2, "C D", "", status=status)
    elif name == "PCONFIG":
        yield row(0, "B", "", status=status)
        yield row(1, "B", "", status=status, modes=long)
        yield row(2, "B C", "", status=status, modes=long)
    elif name == "GETSEC":
        # SDM vol. 2D, Safer Mode Extensions: only the initiating logical processor.
        yield row(0, "EBX @w")
        yield row(
            2,
            "EBX ECX Bw Cw Dw RBPw RIP RIPw CS CSw DSw GDTR GDTRw CR0 CR0w CR4 CR4w DR7w",
            "reset",
            transfer="SecureLaunch",
            kernel=True,
        )
        yield row(3, "B EDX RIPw CR4 CR4w", transfer="SecureExit", kernel=True)
        yield row(
            4,
            "EBX ECX EDX RBPw RIPw CSw DSw ESw SSw GDTRw CR0 CR0w CR4w DR7w",
            "reset",
            transfer="SecureLaunch",
            kernel=True,
        )
        yield row(5, transfer="SecureExit", kernel=True)
        yield row(6, "EBX @w Bw Cw")
        yield row(7, "EBX", kernel=True)
        yield row(8, kernel=True)
    elif name == "SEAMOPS":
        # Intel 343754-002 §2.5; TDX module and loader vt_accessors.h describe the preserving-update leaves.
        yield row(0, "@w", modes=long)
        yield row(1, "C D R8 R9", "", status=status, modes=long)
        for n in (2, 3):
            yield row(n, "", "", status=cf_status, modes=long)
        yield row(4, "R10w R11w R12w R13w R14w R15w", "", status=cf_status, modes=long)
        yield row(5, "C D R8 R9 R10 R11 R12 R13 R14", "", status=status, modes=long)
        yield row(6, "B", "", status=status, modes=long)
        yield row(11, "C D", "", status=cf_status, modes=long)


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
            return f"if mode.kernel()==Some(false){{{user}}}else{{{normal}}}"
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
        "fn selected(id:usize,input:Option<u64>,mode:crate::x86::Mode)->usize{match id{"
        + "".join(f"{n}=>{expr}," for expr, n in choices.items())
        + "_=>unreachable!()}}\n"
    )


def selector(name: str) -> str:
    return "RAX" if name == "SEAMOPS" else "EAX"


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


def transfers_rules(codes: dict) -> str:
    contexts: dict[tuple[tuple[str, str], ...], int] = {(): 0}
    transfers = defaultdict(list)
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
    return (
        "pub(crate) fn leaf_transfers(c:Code,input:Option<u64>,mode:super::Mode)->&'static [(super::ContextSwitch,super::Access)]{"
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
