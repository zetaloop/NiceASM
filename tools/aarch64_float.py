import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .aarch64_memory import Spans, declarations, span

if TYPE_CHECKING:
    from .aarch64 import Form


@dataclass(frozen=True)
class Operation:
    function: str
    step: str
    predicate: str
    nan: bool
    segments: bool
    inputs: str
    narrow: bool = False
    odd: bool = False
    rounding: bool = False
    inexact: bool = False
    sign: str = "Full"
    precision: str = ""
    fixed: str = ""




def merge(op: str, decode: str, fields: Spans) -> tuple[int, bool] | None:
    if "IsMerging(" not in op:
        return None
    names = declarations(decode)
    if "elements == 1 && IsMerging" in op and names["elements"] != "1":
        return None
    (source,) = re.findall(r"then V\{(?:128|fltsize)\}\((\w+)\) else Zeros", op)
    pos, n = span(names[source].removeprefix("UInt(").removesuffix(")"), fields)
    assert n == 5
    accumulator = bool(re.search(r"= V\{\w*\}\(d\);", op))
    return pos, accumulator


def fields(
    rows: list[dict], register: str, features: dict[str, int] | None = None
) -> dict[str, int]:
    (reg,) = (r for r in rows if r.get("state") == "AArch64" and r["name"] == register)
    result = {}
    for layout in reg["fieldsets"]:
        for entry in layout["values"]:
            (part,) = entry["rangeset"]
            for f in [entry, *(a["field"] for a in entry.get("fields", ()))]:
                if f.get("name"):
                    result[f["name"]] = ((1 << part["width"]) - 1) << part["start"]
            if features is not None:
                for alt in entry.get("fields", ()):
                    if name := alt["field"].get("name"):
                        test = alt["condition"]
                        assert test["name"] == "IsFeatureImplemented"
                        feature = test["arguments"][0]["value"].removeprefix("FEAT_")
                        features[feature] = features.get(feature, 0) | result[name]
    return result


def product(op: str, decode: str) -> str:
    if "ZAvector{" in op:
        if "FP16FP8DotAddFP16_ZA(" in op:
            assert "fp8_op2 : boolean = FALSE" in op and "operand2[s*:(2*esize)]" in op
            return "ScaledArray"
        if "FP8DotAddFP{" in op or "FP8MulAddFP{" in op:
            return "Fp8"
        if "BFDotAdd(" in op:
            return "BfloatDot"
        if "FPDotAdd_ZA(" in op or (
            "FPMulAddH_ZA(" in op and "BFMulAddH_ZA(" not in op
        ):
            return "Dot"
        if re.search(r"\bBF(?:Add|Sub|MulAddH?)_ZA\(", op):
            return "Float"
        if re.search(r"\bFP(?:Add|Sub|MulAdd)_ZA\{", op):
            return "Half" if declarations(decode)["esize"] == "16" else "Float"
        assert "FP" not in op and "BF" not in op
        return ""
    if "ZAtile{" not in op or ("tile_idx" not in op and "row*dim+col" not in op):
        return ""
    if "FP16FP8DotAddFP16_ZA(" in op:
        part = re.search(r"op_3\[\(2\*col\+([01])\)\*:hsize\]", op)
        assert part and "fp8_op2 : boolean = TRUE" in op
        return f"Scaled({part[1]})"
    if "outprod" not in op and "ActivePredicateElement" not in op and "ctrl[" not in op:
        return ""
    if "FP8DotAddFP{" in op:
        return "Fp8"
    if "FPDotAdd_ZA(" in op:
        return "Dot"
    if "BFDotAdd(" in op:
        return "BfloatDot"
    if "BFMulAdd_ZA(" in op:
        return "Float"
    if "FPMulAdd_ZA{" in op:
        return "Half" if declarations(decode)["esize"] == "16" else "Float"
    return ""


def generate(forms: list[Form], rows: list[dict], helpers: dict[str, str]) -> list[str]:
    features: dict[str, int] = {}
    control = fields(rows, "FPCR", features)
    status = fields(rows, "FPSR")
    fpmr = fields(rows, "FPMR")
    products: defaultdict[str, list[str]] = defaultdict(list)
    for form in forms:
        if form.product:
            products[form.product].append(form.name)
    for name in (
        "FPAdd_ZA",
        "FPSub_ZA",
        "BFAdd_ZA",
        "BFSub_ZA",
        "FPMulAddH_ZA",
        "FPMulAdd_ZA",
        "BFMulAdd_ZA",
        "FPDotAdd_ZA",
        "FP8DotAddFP",
        "FP16FP8DotAddFP16_ZA",
    ):
        assert "fpcr.DN = '1'" in helpers[name]
    redirects = dict(
        re.findall(
            r"when (\w+) =>\s*.*?result = (\w+)\{",
            helpers["FPReduce"] + helpers["MemAtomicFP"],
            re.S,
        )
    )
    pinned = {}
    for name in ("MemAtomicFP", "FPAbsMax", "FPAbsMin"):
        group = re.search(r"fpcr\.\[([A-Z0-9,]+)\]\s*=\s*'[01]+'", helpers[name])
        assert group
        pinned[name] = set(group[1].split(","))
    assert re.search(r"\bfpexc\s*:\s*boolean\s*=\s*FALSE;", helpers["MemAtomicFP"])
    assert "fpcr.FZ OR fpcr.FIZ" in helpers["MemAtomicFP"]
    assert pinned["FPAbsMax"] == pinned["FPAbsMin"]
    enable = re.search(
        r"enable\s*:\s*integer\s*=\s*cumul\s*\+\s*(\d+)", helpers["FPProcessException"]
    )
    assert enable
    shift = int(enable[1])
    exceptions = ("IOC", "DZC", "IDC", "UFC", "OFC", "IXC")
    assert all(status[k] << shift == control[k[:-1] + "E"] for k in exceptions)
    features["TRAPFPE"] = sum(status[k] for k in exceptions) << shift

    def rule(op: Operation, half_format: bool) -> str:
        fn = redirects[op.function] if "_" in op.function else op.function
        if fn.endswith("ConvertFP8") or fn.startswith("FP8Convert"):
            enabled = {"IOE", "AH"}
            exceptions = {"IOC"}
            if fn.endswith("ConvertFP8") or fn == "FP8ConvertFP":
                enabled.update(("UFE", "IXE"))
                exceptions.update(("UFC", "IXC"))
            if fn.endswith("ConvertFP8"):
                enabled.add("OFE")
                exceptions.add("OFC")
            return f"Controls{{kind:Rule::Fixed,read:0,conditional:{sum(control[k] for k in enabled)},status:{sum(status[k] for k in exceptions)}}}"
        if fn.startswith("FP8") or fn in {"BFDotAdd", "BFMatMulAddH"}:
            return "Controls::default()"
        if fn == "FixedToFP":
            precision = op.precision if op.precision != op.step else "step"
            return f"Controls::from_fixed(inst,{op.fixed},{precision})"
        if fn in ("FPAbs", "FPNeg"):
            assert (
                "fpcr.AH == '1'" in helpers[fn]
                and "FPUnpack{N}(op, fpcr, FALSE)" in helpers[fn]
            )
            return "Controls{read:fp::AH,..Controls::default()}"
        if fn in ("FPCompareTotal", "FPCompareMagnitude"):
            return (
                f"Controls{{kind:Rule::{fn.removeprefix('FP')},..Controls::default()}}"
            )
        atomic = op.function.startswith("MemAtomicOp_")
        absolute = fn.startswith("FPAbs")
        add = fn in ("FPAdd", "BFAdd", "FPSub", "BFSub")
        multiply = fn.endswith(("Mul", "MulX", "MulAdd", "Div", "Scale", "TrigMAdd"))
        compare = fn.startswith("FPCompare")
        rounding = fn in ("FPRoundInt", "FPRoundIntN")
        estimate = fn in ("FPRecipEstimate", "FPRSqrtEstimate", "FPRecpX")
        widening = fn in {"FPMulAddH", "FPDotAdd", "FPMatMulAddH"}
        fused = fn in ("FPRecipStepFused", "FPRSqrtStepFused")
        # BF16 arithmetic unpacks into FP32; the FZ16 bit is specific to IEEE half.
        half = half_format and not op.narrow and not fn.startswith("BF")
        read = {"AH"}
        conditional = {"DN", "IOE"}
        written = {"IOC"}
        if half:
            read.add("FZ16")
        else:
            read.update(("FIZ", "FZ"))
            if not absolute:
                conditional.add("IDE")
                written.add("IDC")
        if estimate or fused:
            assert "fpexc : boolean = !altfp" in helpers[fn]
            if "FPExc_DivideByZero" in helpers[fn]:
                written.add("DZC")
                conditional.add("DZE")
            if fused or "FPExc_Overflow" in helpers[fn]:
                conditional.update(("OFE", "IXE"))
                written.update(("OFC", "IXC"))
                if fused:
                    read.add("RMode")
                    if half:
                        conditional.add("UFE")
                else:
                    conditional.add("RMode")
            if fn == "FPRecpX" and half:
                read.remove("FZ16")
        elif add or multiply or op.narrow or widening or fn == "BFMulAddH":
            if not op.odd:
                read.add("RMode")
            conditional.update(("UFE", "OFE", "IXE"))
            written.update(("UFC", "OFC", "IXC"))
            if widening:
                read.add("FZ16")
            if fn == "FPDiv":
                conditional.add("DZE")
                written.add("DZC")
        elif fn == "FPSqrt":
            read.add("RMode")
            conditional.add("IXE")
            written.add("IXC")
        elif fn == "FPLogB":
            conditional.remove("DN")
            if half:
                read.remove("AH")
        elif compare or fn == "FPToFixed" or rounding:
            if fn != "FPRoundInt":
                conditional.remove("DN")
            if half:
                read.remove("AH")
                if fn == "FPRoundInt":
                    conditional.add("AH")
            if op.rounding:
                read.add("RMode")
            if fn in ("FPToFixed", "FPRoundIntN") or op.inexact:
                conditional.add("IXE")
                written.add("IXC")
        elif not absolute and not fn.startswith("FPConvert"):
            # Same-format selection is exact. A denormal can still trap underflow.
            conditional.add("UFE")
            if not half and ("Num" in fn or "Mag" in fn):
                # These calls suppress the alternative Max/Min behavior, not FPCR.AH.
                conditional.add("IXE")
                written.update(("UFC", "IXC"))
        if fn in ("FPConvert", "FPConvertSVE"):
            read.discard("FZ16")
            if fn == "FPConvert" and half_format:
                read.add("AHP")
        if absolute:
            read -= pinned[fn]
        if atomic:
            read -= pinned["MemAtomicFP"]
            conditional.clear()
            written.clear()
        if atomic or absolute:
            kind = "Fixed"
        elif compare or fn in ("FPSqrt", "FPLogB"):
            kind = "Compare"
        elif fn == "FPToFixed" or rounding:
            kind = "ToFixed" if not rounding else "Round"
        elif fn == "BFMulAddH":
            kind = "BfloatProduct"
        elif fn == "FPConvertBF":
            kind = "ToBfloat"
        elif fn in ("FPConvert", "FPConvertSVE"):
            kind = (
                "ToHalf"
                if half_format and op.narrow
                else "FromHalf"
                if half_format
                else "Convert"
            )
        elif add or widening:
            kind = "Add"
        elif estimate or fused:
            kind = "Reciprocal" if fn == "FPRecipEstimate" else "Estimate"
        elif multiply:
            kind = "Arithmetic"
        elif "Num" in fn or "Mag" in fn:
            kind = "Number"
        else:
            kind = "Extremum"
        return f"Controls{{kind:Rule::{kind},read:{sum(control[k] for k in read)},conditional:{sum(control[k] for k in conditional)},status:{sum(status[k] for k in written)}}}"

    merges: defaultdict[tuple[int, bool, str], list[str]] = defaultdict(list)
    for f in forms:
        if f.merge:
            merges[*f.merge, f.floating.sign if f.floating else "Full"].append(f.name)
    return [
        "use crate::aarch64::effects::float::{Floating,Controls,Merge,Rule,Inputs,Sign};",
        "use crate::aarch64::effects::float::{Product,Multiplicands,Placement};",
        "pub(in crate::aarch64) fn product(code:Code)->Product{match code{",
        *(
            "|".join(f"Code::{code}" for code in codes) + f"=>Product::{expr},"
            for expr, codes in products.items()
        ),
        "_=>Product::Integer,}}",
        "pub(in crate::aarch64) mod fp {",
        *(
            f"pub const {k}:u64={fpmr[k]};"
            for k in (
                "F8S1",
                "F8S2",
                "F8D",
                "OSM",
                "OSC",
                "NSCALE",
                "LSCALE",
                "LSCALE2",
            )
        ),
        f"pub const ROUNDING:u32={control['RMode']};",
        *(
            f"pub const {k}:u32={control[k]};"
            for k in (
                "AH",
                "EBF",
                "AHP",
                "FIZ",
                "FZ",
                "FZ16",
                "DN",
                "UFE",
                "IXE",
                "IDE",
                "OFE",
            )
        ),
        *(f"pub const {k}:u32={status[k]};" for k in ("IDC", "UFC", "IXC", "OFC")),
        f"pub const ENABLE:u32={shift};",
        f"pub const TRAPS:u32={features['TRAPFPE']};",
        "pub const OPTIONAL:&[(crate::aarch64::Feature,u32)]=&[",
        *(
            f"(crate::aarch64::Feature::{feature},{bits}),"
            for feature, bits in features.items()
        ),
        "];",
        "}",
        "pub(in crate::aarch64) fn merge(code:Code)->Option<Merge>{Some(match code{",
        *(
            "|".join(f"Code::{n}" for n in names)
            + f"=>Merge{{shift:{pos},accumulator:{str(accumulator).lower()},sign:Sign::{sign}}},"
            for (pos, accumulator, sign), names in merges.items()
        ),
        "_=>return None,})}",
    ]
