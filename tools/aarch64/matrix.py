import re
from xml.etree import ElementTree as ET

from ..arm.fields import Spans, span
from ..arm.slot import Slot


def operand(term: str, fields: Spans, definitions: dict[str, ET.Element]) -> Slot:
    def field(name: str) -> tuple[int, int]:
        ref = definitions[name].attrib["encodedin"]
        if not ref:
            return 0, 0
        pos, n = span(ref, fields)
        return pos, (1 << n) - 1

    def slice_index(index: str, first: str, last: str | None) -> str:
        shift, mask = field(index)
        ref = definitions[index].attrib["encodedin"]
        bias = re.search(
            rf'encoded as "{ref}" plus (\d+)', "".join(definitions[index].itertext())
        )
        assert bias
        base = int(bias[1])
        count = int(last.removeprefix("<offs").removesuffix(">")) if last else 1
        start, limit = field(first)
        if last:
            assert (
                definitions[first].attrib["encodedin"]
                == definitions[last].attrib["encodedin"]
            )
            for name, delta in [(first, 0), (last, count - 1)]:
                text = " ".join("".join(definitions[name].itertext()).split())
                expected = f"times {count}" + (f" plus {delta}" if delta else "")
                assert (expected if limit else f"implicit value {delta}") in text
        elif not limit:
            assert "implicit value 0" in "".join(definitions[first].itertext())
        return f"super::matrix::SliceIndex {{index:({shift},{mask},{base}),offset:({start},{limit}),count:{count}}}"

    term = term.strip()
    if term.startswith("{") and term.endswith("}"):
        term = term[1:-1].strip()
    if term == "ZT0":
        return Slot("Zt0", "(super::matrix::TableForm::Whole)")
    if term == "ZT0[<offs>]":
        start, mask = field("<offs>")
        assert mask == 7 and "multiple of 8" in "".join(
            definitions["<offs>"].itertext()
        )
        return Slot("Zt0", f"(super::matrix::TableForm::Bytes({start}))")
    if term == "ZT0{[<offs>, MUL VL]}":
        start, mask = field("<offs>")
        assert mask == 3 and "vector length offset" in "".join(
            definitions["<offs>"].itertext()
        )
        return Slot("Zt0", f"(super::matrix::TableForm::VectorLength({start}))")
    if array := re.fullmatch(
        r"ZA(?:\.([BHSDQ]|<T>))?\[(<Wv>),\s*(<offs(?:1)?>)(?::(<offs\d+>))?(?:\{?,\s*VGx([24])\}?)?\]",
        term,
    ):
        element, index, first, last, groups = array.groups()
        size_bit = 0
        if element == "<T>":
            size_bit, mask = field(element)
            assert mask == 1
            rows = [
                (
                    r.findtext("entry[@class='bitfield']"),
                    r.findtext("entry[@class='symbol']"),
                )
                for r in definitions[element].findall(".//tbody/row")
            ]
            assert rows == [("0", "S"), ("1", "D")]
            widths = "Some(super::Arrangement::S),Some(super::Arrangement::D)"
        else:
            widths = f"Some(super::Arrangement::{element})" if element else "None"
        return Slot(
            "ArraySlice",
            f"(&super::matrix::ArrayForm {{elements:&[{widths}],size_bit:{size_bit},index:{slice_index(index, first, last)},groups:{groups or 1}}})",
        )
    tile = re.fullmatch(
        r"(ZA0|<ZA[a-z]+>)(<HV>)?\.([BHSDQ])(?:\[(<Ws>),\s*(<offs(?:1)?>)(?::(<offs\d+>))?\])?",
        term,
    )
    assert tile, term
    symbol, direction, element, index, first, last = tile.groups()
    pos, mask = field(symbol) if symbol != "ZA0" else (0, 0)
    assert mask == (1 << "BHSDQ".index(element)) - 1
    form = f"super::matrix::TileForm {{element:super::Arrangement::{element},start:{pos},mask:{mask}}}"
    if direction is None:
        return Slot("Tile", f"({form})")
    vertical, one = field(direction)
    choices = [
        (r.findtext("entry[@class='bitfield']"), r.findtext("entry[@class='symbol']"))
        for r in definitions[direction].findall(".//tbody/row")
    ]
    assert one == 1 and choices == [("0", "H"), ("1", "V")]
    return Slot(
        "TileSlice",
        f"(&super::matrix::SliceForm {{tile:{form},vertical:{vertical},index:{slice_index(index, first, last)}}})",
    )
