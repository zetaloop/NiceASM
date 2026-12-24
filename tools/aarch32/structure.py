import re
from dataclasses import replace
from typing import TYPE_CHECKING

from ..arm.fields import declarations, span
from ..arm.slot import Slot

if TYPE_CHECKING:
    from .forms import Form


def project(form: Form) -> Form:
    f = form.fields
    assert (f["D"], f["Vd"], f["Rn"], f["Rm"]) == ((22, 1), (12, 4), (16, 4), (0, 4))
    values = declarations(form.decode)
    size = int(form.mnemonic.split("_")[-1]) // 8
    count = max([1] + [int(k[1]) for k in values if re.fullmatch(r"d\d", k)])
    extra = 0
    mask = 0xF0 & ~form.mask
    if "align" in f:
        kind = "Whole"
        if "regs" in values:
            count = int(values["regs"])
        if "pairs" in values:
            count = 2 * int(values["pairs"])
        # Two pairs are listed consecutively even though the transfer interleaves Dd and Dd+2.
        extra = (1 << f["itype"][0]) & ~form.mask
    elif "T" in f:
        kind = "Broadcast"
        extra = 1 << f["T"][0]
    else:
        index = values["index"].removeprefix("UInt(").removesuffix(")")
        pos, width = span(index, f)
        assert pos + width == 8 and size == int(values["ebytes"])
        kind = f"Lane({pos})"
        mask &= (1 << pos) - 1
        if ref := re.search(r"if (index_align\[\d+\])", values.get("inc", "")):
            extra = 1 << span(ref[1], f)[0]

    # Index and register spacing are independent of the low alignment bits.
    mask &= ~extra

    def field(word: int, name: str) -> int:
        start, width = span(name, f)
        return word >> start & ((1 << width) - 1)

    def test(word: int, term: str) -> bool:
        left, op, binary = term.strip("()").split()
        assert op in ("==", "!=")
        return (field(word, left) == int(binary.strip("'"), 2)) == (op == "==")

    tests = re.findall(r"if ([^;]+?) then Undefined\(\)", form.decode)
    options = []
    excluded = list(form.excluded)
    for bits in range(0, 256, 16):
        if bits & ~mask:
            continue
        word = form.value | bits

        if any(
            all(test(word, term) for term in branch.split(" && "))
            for expr in tests
            for branch in expr.split(" || ")
        ):
            excluded.append((mask, bits))
            continue
        expr = values.get("alignment", "1")
        if not bits:
            alignment = 0
        elif "UInt(size[1]) + UInt(size[0])" in expr:
            alignment = 4 << field(word, "size").bit_count()
        else:
            align = expr.split(" else ")[-1]
            if align.endswith("ebytes"):
                alignment = size * int(align.removesuffix("ebytes").rstrip("*") or "1")
            elif m := re.fullmatch(r"4 << UInt\((.+)\)", align):
                alignment = 4 << field(word, m[1])
            else:
                alignment = int(align)
        options.append((bits, alignment))
    assert options and len(set(v for _, v in options)) == len(options)
    assert "wback : boolean = (m != 15)" in form.decode
    assert "register_index : boolean = (m != 15 && m != 13)" in form.decode
    rm = form.value & 15
    writeback = "None" if rm == 15 else "Post"
    transfer = str(rm == 13).lower()
    address = f"AddressForm::Structure{{mask:{mask},alignments:&{options},transfer:{transfer}}}"
    slots = (
        Slot("Structure", f"(Structure::{kind},{count},{extra})"),
        Slot("Memory", f"({address},Writeback::{writeback})"),
    )
    return replace(form, structure=slots, excluded=excluded)
