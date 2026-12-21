"""ETMv4.0 to 4.6 system instruction view (Arm IHI 0064H.b, sections 4.3.6 and 7.1-7.3)."""

from collections.abc import Iterator
from typing import NamedTuple

from .requirements import RESOURCE, YES, Groups, both, either

WIDTH_REGISTERS = ("TRCIDR2", "TRCIDR3", "TRCIDR4")


class Register(NamedTuple):
    number: int
    name: str
    bits: int | str
    required: Groups = YES
    access: str = "RW"
    ete: int | str | None = None

    @property
    def selector(self) -> int:
        # Reg[9:0] = CRn[2:0] : opc2 : CRm. A32 p14 and A64 S2 share the tag.
        n = self.number
        return 0x8800 | (n & 0x380) | ((n & 15) << 3) | ((n >> 4) & 7)

    @property
    def doubleword(self) -> bool:
        return 256 <= self.number < 416

    def mask(self, write: bool) -> int | str:
        if write:
            if self.name == "TRCIMSPEC0":
                return 0xF0
            if self.name.startswith("TRCSSCSR"):
                return 1 << 31
        return self.bits

    def optional(self, write: bool) -> bool:
        # Table 7-5: most writes may be ignored when tracing or not idle.
        if 113 <= self.number <= 119:
            return True
        return write and self.number not in (1, 192, 1000, 1001)

    def requirements(self, write: int) -> Groups:
        if "RW"[write] not in self.access:
            return ()
        required = self.required
        if write and self.name == "TRCSYNCPR":
            required = test("TRCIDR3.SYNCPR==0")
        return both((("ETMV4", "TRC_SR"),), required)


def test(*fields: str) -> Groups:
    return (fields,)


def registers() -> Iterator[Register]:
    # Tables 7-1 and 7-5. Memory-mapped management registers have a different view.
    yield Register(1, "TRCPRGCTLR", 1)
    yield Register(2, "TRCPROCSELR", 0x1F, test("TRCIDR3.NUMPROC!=0"))
    yield Register(3, "TRCSTATR", 3, YES, "R")
    yield Register(4, "TRCCONFIGR", 0xFFD8)
    yield Register(6, "TRCAUXCTLR", 0xFFFFFFFF)
    yield Register(
        8,
        "TRCEVENTCTL0R",
        0x9F9F9F9F,
        either(test("TRCIDR1.TRCARCHMIN<3"), test("TRCIDR4.NUMRSPAIR>0")),
    )
    yield Register(9, "TRCEVENTCTL1R", 0x180F)
    yield Register(11, "TRCSTALLCTLR", 0x210F, test("TRCIDR3.STALLCTL==1"))
    yield Register(12, "TRCTSCTLR", 0x9F, test("TRCIDR0.TSSIZE!=0"))
    yield Register(13, "TRCSYNCPR", 0x1F)
    yield Register(14, "TRCCCCTLR", 0xFFF, test("TRCIDR0.TRCCCI==1"))
    pairs = "TRCIDR4.NUMACPAIRS>0"
    yield Register(15, "TRCBBCTLR", "Broadcast", test("TRCIDR0.TRCBB==1", pairs))
    yield Register(16, "TRCTRACEIDR", 0x7F)
    yield Register(17, "TRCQCTLR", "QFilter", test("TRCIDR0.QFILT==1"))
    yield Register(32, "TRCVICTLR", 0x7F0E9F)
    yield Register(33, "TRCVIIECTLR", "IncludeExclude", test(pairs))
    yield Register(34, "TRCVISSCTLR", "StartStop", test(pairs))
    yield Register(35, "TRCVIPCSSCTLR", "PeStartStop", test("TRCIDR4.NUMPC>0"))
    # Table 1-2: A-profile has no data trace stream.
    for i, name in enumerate(("TRCVDCTLR", "TRCVDSACCTLR", "TRCVDARCCTLR")):
        yield Register(40 + i, name, 0, ())
    sequencer = test("TRCIDR5.NUMSEQSTATE!=0")
    for i in range(3):
        yield Register(64 + i, f"TRCSEQEVR{i}", 0x9F9F, sequencer)
    yield Register(70, "TRCSEQRSTEVR", 0x9F, sequencer)
    yield Register(71, "TRCSEQSTR", 3, sequencer)
    yield Register(72, "TRCEXTINSELR", 0xFFFFFFFF, test("TRCIDR5.NUMEXTINSEL>0"))
    for i in range(4):
        counter = test(f"TRCIDR5.NUMCNTR>{i}")
        yield Register(80 + i, f"TRCCNTRLDVR{i}", 0xFFFF, counter)
        if i == 0:
            counter = both(counter, test("TRCIDR5.REDFUNCNTR==0"))
        control = 0x39F9F if i & 1 else 0x19F9F
        yield Register(84 + i, f"TRCCNTCTLR{i}", control, counter)
        yield Register(88 + i, f"TRCCNTVR{i}", 0xFFFF, counter)
    for i in range(6):
        yield Register(96 + i, f"TRCIDR{i + 8}", 0xFFFFFFFF, YES, "R")
    yield Register(112, "TRCIMSPEC0", 0xFF)
    for i in range(1, 8):
        yield Register(112 + i, f"TRCIMSPEC{i}", 0xFFFFFFFF, RESOURCE)
    for i, mask in enumerate(
        (0x3F8DFEE0, 0xFF000FFF, 0xFFFFFFFF, 0xFF7F3FFF, 0xFFFFF1FF, 0xFEFF0FFF, 0, 0)
    ):
        yield Register(120 + i, f"TRCIDR{i}", mask, YES, "R")
    for i in range(2, 32):
        yield Register(
            128 + i,
            f"TRCRSCTLR{i}",
            0x1FFFFF if i & 1 else 0x3FFFFF,
            test(f"TRCIDR4.NUMRSPAIR>{i // 2 - 1}"),
        )
    for i in range(8):
        control = test(f"TRCIDR4.NUMSSCC>{i}")
        yield Register(160 + i, f"TRCSSCCR{i}", "SingleShot", control)
        yield Register(168 + i, f"TRCSSCSR{i}", 0x8000000F, control)
        yield Register(
            176 + i,
            f"TRCSSPCICR{i}",
            "PeInputs",
            both(control, test("TRCIDR4.NUMPC>0", f"TRCSSCSR{i}.PC==1")),
        )
    yield Register(192, "TRCOSLAR", 1, YES, "W")
    yield Register(193, "TRCOSLSR", 0xB, YES, "R")
    # ETE fixes IASIZE at 8 and implemented identifiers at 4 bytes (TRCIDR2).
    for i in range(16):
        pair = test(f"TRCIDR4.NUMACPAIRS>{i // 2}")
        yield Register(256 + 2 * i, f"TRCACVR{i}", "Address", pair, ete=(1 << 64) - 1)
        yield Register(
            288 + 2 * i,
            f"TRCACATR{i}",
            f"Attributes({i})",
            pair,
            ete="EteAttributes(rme())",
        )
    for i in range(8):
        compare = test(f"TRCIDR4.NUMDVC>{i}")
        yield Register(320 + 4 * i, f"TRCDVCVR{i}", "Data", compare)
        yield Register(352 + 4 * i, f"TRCDVCMR{i}", "Data", compare)
        yield Register(
            384 + 2 * i,
            f"TRCCIDCVR{i}",
            "Context",
            test(f"TRCIDR4.NUMCIDC>{i}"),
            ete=0xFFFFFFFF,
        )
        yield Register(
            400 + 2 * i,
            f"TRCVMIDCVR{i}",
            "Vmid",
            test(f"TRCIDR4.NUMVMIDC>{i}"),
            ete=0xFFFFFFFF,
        )
    for i in range(2):
        yield Register(
            416 + i,
            f"TRCCIDCCTLR{i}",
            f"ContextMask({4 * i})",
            test("TRCIDR2.CIDSIZE>0", f"TRCIDR4.NUMCIDC>{4 * i}"),
        )
        yield Register(
            418 + i,
            f"TRCVMIDCCTLR{i}",
            f"VmidMask({4 * i})",
            test("TRCIDR2.VMIDSIZE>1", f"TRCIDR4.NUMVMIDC>{4 * i}"),
            ete=f"VmidMask32({4 * i})",
        )
    yield Register(1000, "TRCCLAIMSET", 0xFF)
    yield Register(1001, "TRCCLAIMCLR", 0xFF)
    yield Register(1006, "TRCAUTHSTATUS", 0xFFF, YES, "R")
    yield Register(1007, "TRCDEVARCH", 0xFFFFFFFF, YES, "R")
    yield Register(1010, "TRCDEVID", 0, YES, "R")
