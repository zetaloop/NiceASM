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


def operation(
    op: str, decode: str, fields: Spans, mask: int, bits: int
) -> Operation | None:
    if conversion := re.search(r"\b(FP8Convert(?:BF|FP)|(?:FP|BF)ConvertFP8)[({]", op):
        fn = conversion[1]
        names = declarations(decode)
        if fn.startswith("FP8"):
            second = names["issrc2"]
            if "==" in second:
                field, value = second.split(" == ")
                start, n = fields[field]
                assert (mask >> start) & ((1 << n) - 1) == (1 << n) - 1
                second = str(
                    (bits >> start) & ((1 << n) - 1) == int(value.strip("'"), 2)
                ).upper()
            assert second in ("TRUE", "FALSE")
            field = "F8S2" if second == "TRUE" else "F8S1"
            scale = "LSCALE2" if second == "TRUE" else "LSCALE"
            scale_bits = 6 if fn.endswith("BF") else 4
        else:
            field, scale = "F8D", "NSCALE"
            scale_bits = 5 if "FPConvertFP8{8, 16}" in op else 8
        if "Vpart" in op:
            layout = f"Half(word&(1<<{fields['Q'][0]})!=0)"
        elif "result : bits(VL) = Z{VL}(d);" in op:
            layout = "Odd"
        elif "Z{}(n)" in op:
            layout = f"Expand({int('2*e + 1' in op)})"
        else:
            layout = "Whole"
        return Operation(
            fn,
            "1",
            "None",
            False,
            False,
            f"Fp8(fp::{field},{(1 << scale_bits) - 1}u64<<fp::{scale}.trailing_zeros(),Placement::{layout})",
        )
    if (
        "ZAvector{" not in op
        and "ZAtile{" not in op
        and (
            product_call := re.search(
                r"\b((?:BF|FP)(?:DotAdd|MatMulAddH|MulAddH)|FP8(?:MatMulAddFP|MulAddFP|DotAddFP))[({]",
                op,
            )
        )
    ):
        fn = product_call[1]
        names = declarations(decode)
        layout = "Whole"
        if "Vpart{}(n, part)" in op:
            layout = f"Half({names['part']})"
        elif fn in {"FPMulAddH", "BFMulAddH", "FP8MulAddFP"}:
            (part,) = set(re.findall(r"\b\w+\[\((?:2|4)\s*\*\s*e\s*\+\s*(\w+)\)", op))
            if part == "sel":
                assert names["sel"] in ("UInt(Q)", "UInt(Q::size[0])")
                part = f"(word>>{fields['Q'][0]})&1"
                if "::" in names["sel"]:
                    part = f"(({part})<<1)|((word>>{fields['size'][0]})&1)"
            layout = f"Interleaved({part})"
        kind = (
            "Fp8"
            if fn.startswith("FP8")
            else "BfloatDot"
            if fn in {"BFDotAdd", "BFMatMulAddH"}
            else "Integer"
        )
        return Operation(
            fn,
            "4",
            "None",
            False,
            False,
            f"Multiply(Multiplicands::{layout},Product::{kind})",
        )
    calls = re.findall(
        r"\b(?:MemAtomicOp_(?:FP|BF)(?:MAX|MIN|ADD)\w*|ReduceOp_F(?:MAX|MIN)\w*|(?:FP|BF)(?:Abs)?(?:Max|Min)(?:Mag)?(?:Num)?)\b",
        op,
    )
    sign = "Full"
    if "FPAbs{" in op and "FPCompare" in op:
        assert op.count("FPAbs{") == 2
        calls = ["FPCompare"]
        sign = "Magnitude"
    elif "FPAbs{" in op and "FPSub{" in op:
        calls = ["FPSub"]
    elif unary := re.search(
        r"= (FPAbs|FPNeg)\{esize\}\((?:operand|element), FPCR\(\)\);", op
    ):
        calls = [unary[1]]
        sign = "Absolute" if unary[1] == "FPAbs" else "Full"
    elif match := re.search(r"\b(FixedToFP|FPToFixed|FPRoundIntN?)\{", op):
        calls = [match[1]]
    elif "FPCompareTLSVE{" in op:
        calls = ["FPCompareTotal"]
        if "element1[esize-2:0]" in op:
            sign = "Magnitude"
    elif "P{PL}(d) = result;" in op and "FPCompare" in op:
        calls = ["FPCompare"]
    elif convert := re.search(r"\b(FPConvert(?:SVE|BF)?)[({]", op):
        calls = [convert[1]]
    elif "ReduceOp_FADD" in op:
        calls = ["FPAdd"]
    elif reciprocal := re.search(
        r"\b(FP(?:RecpX|(?:RSqrt|Recip)(?:Estimate|StepFused)|TrigSMul))\{", op
    ):
        calls = [reciprocal[1]]
    elif arithmetic := re.search(
        r"\b((?:FP|BF)(?:Add|Sub|Mul|MulX|MulAdd|Div|Sqrt|LogB|Scale|MatMulAdd|TrigMAdd|CompareGE|CompareGT|CompareEQ))[\{(]",
        op,
    ):
        calls = [arithmetic[1]]
        if arithmetic[1] == "FPLogB":
            sign = "Magnitude"
    elif "FPCompare{datasize}(" in op:
        calls = ["FPCompare"]
    elif "FPCompareTL{datasize}(" in op:
        calls = [
            "FPCompareTotal"
            if "operand1[datasize-2:0]" not in op
            else "FPCompareMagnitude"
        ]
    elif "FPToFixedJS(" in op:
        calls = ["FPToFixed"]
    if not calls:
        return None
    names = declarations(decode)
    # Both comparisons of a clamp have the same control dependencies.
    (call,) = {x.replace("Min", "Max").replace("MIN", "MAX") for x in calls}

    def size(name: str) -> str:
        expr = names[name]
        if expr.isdecimal():
            return str(int(expr) // 8)
        if expr.startswith("if immh IN"):
            assert (
                expr
                == "if immh IN {'1xxx'} then 64 else if immh IN {'01xx'} then 32 else 16"
            )
            pos, n = fields["immh"]
            return f"1u32<<((word>>{pos})&{(1 << n) - 1}).ilog2()"
        m = re.fullmatch(r"(\d+) << UInt\((\w+(?:\[\d+\])?)(?: XOR '([01]+)')?\)", expr)
        assert m, expr
        pos, n = span(m[2], fields)
        low = (1 << n) - 1
        unit = int(m[1]) // 8
        if (mask >> pos) & low == low:
            return str(unit << (((bits >> pos) & low) ^ int(m[3] or "0", 2)))
        assert not m[3]
        return f"{unit}u32<<((word>>{pos})&{low})"

    precision = fixed = ""
    narrow = False
    if call == "FixedToFP":
        m = re.search(r"FixedToFP\{(\w+), ([^}]+)\}", op)
        assert m
        precision = "4" if m[1] == "32" else size(m[1])
        step = size("esize") if "esize" in names else precision
        if m[2] == "esize DIV 2":
            fixed = "step/2"
        else:
            fixed = "4" if m[2] == "32" else size(m[2])
        unsigned = (
            names.get("unsigned", "TRUE" if ", TRUE, FPCR()" in op else "FALSE")
            == "TRUE"
        )
        if fixed == step:
            fixed = "step"
        fixed = (str(int(fixed) * 8) if fixed.isdecimal() else f"({fixed})*8") + (
            "" if unsigned else "-1"
        )
    elif call == "FPConvertBF":
        step = "4"
        narrow = True
    elif call in ("FPConvert", "FPConvertSVE"):
        match = re.search(r"FPConvert(?:SVE)?\{([^,]+), ([^}]+)\}", op)
        assert match

        def converted(expr: str) -> str:
            if expr.isdecimal():
                return str(int(expr) // 8)
            if expr == "halfesize":
                return str(int(size("esize")) // 2)
            return size(expr.removeprefix("2*"))

        out, src = match.groups()
        if "2*esize" in (src, out):
            narrow = src == "2*esize"
            step = size("esize")
        else:
            precision = converted(src)
            target = converted(out)
            narrow = int(precision) > int(target)
            step = str(max(int(precision), int(target)))
            if narrow:
                precision = target
    elif "VL DIV 32;" in op and "esize" not in names:
        step = "4"
    elif call == "FPToFixed":
        if "FPToFixedJS(" in op:
            assert "fltval : bits(64)" in op
            step = "8"
        else:
            step = size(
                next(
                    key
                    for key in ("decode_fltsize", "fltsize", "esize")
                    if key in names
                )
            )
            if "s_esize" in names:
                precision = size("s_esize")
    elif (
        call.startswith("MemAtomicOp_")
        or "FPCompare{datasize}" in op
        or "FPCompareTL{datasize}" in op
    ):
        step = size("datasize")
    elif call.startswith("BF") or "FPMatMulAdd{64}" in op:
        step = "2"
    else:
        step = size("esize")
    predicate = "None"
    if "P{}(g)" in op:
        pos, n = fields[names["g"].removeprefix("UInt(").removesuffix(")")]
        predicate = f"Some(((word>>{pos})&{(1 << n) - 1}) as u8)"
    inputs = "None"
    complex_mul = call == "FPMulAdd" and ("sel_a" in names or "case rot of" in op)
    if predicate != "None":
        if call in ("FPConvertSVE", "FPConvertBF") and "Z{}(d);" in op:
            inputs = "TopDestination"
        elif call == "FPConvertSVE" and "operand[(2*e + 1)*:halfesize]" in op:
            inputs = "TopSource"
        elif call in (
            "FPConvertSVE",
            "FPConvertBF",
            "FPAbs",
            "FPNeg",
            "FPCompare",
            "FixedToFP",
            "FPToFixed",
            "FPRoundInt",
            "FPRoundIntN",
            "FPSqrt",
            "FPLogB",
            "FPRecpX",
        ):
            inputs = "Predicated"
        elif "IsEven(e)" in op:
            assert "operand1[(e + 1)*:esize]" in op and "operand2[(e - 1)*:esize]" in op
            inputs = "Pairs"
        elif "FPReduce" in op:
            inputs = "Reduction"
        elif "V{}(dn)" in op:
            inputs = "Serial"
        elif complex_mul or "acc_r" in op:
            inputs = f"Complex({str(complex_mul).lower()})"
        elif call in ("FPMulAdd", "BFMulAdd"):
            inputs = "Accumulate"
        else:
            assert "Z{VL}(dn) = result;" in op
            inputs = "Merge"
    elif (
        "Vpart" in op
        and call in ("FPConvert", "FPConvertBF")
        and not merge(op, decode, fields)
    ):
        assert names["part"] == "UInt(Q)"
        inputs = f"Half({str(narrow).lower()},word&(1<<{fields['Q'][0]})!=0)"
    elif call == "FPCompareTotal" and "FPCompareTLSVE{" in op:
        inputs = "Sources"
    elif "Z{VL}(" in op and call in (
        "FixedToFP",
        "FPToFixed",
        "FPRoundInt",
        "FPRoundIntN",
        "FPConvertSVE",
        "FPConvertBF",
    ):
        part = (
            re.search(r"operand\[\(2\*e \+ ([01])\)\*:", op)
            if call == "FixedToFP"
            else None
        )
        inputs = f"Part({part[1]})" if part else "Sources"
    elif "Z{VL}(" in op:
        assert re.search(r"Z\{VL\}\(d[an]?(?:\+r)?\) = ", op), op
        if complex_mul:
            inputs = "Complex(true)"
        elif re.search(r"= Z\{(?:VL)?\}\(d(?:a|n)?(?:\+r)?\);", op):
            inputs = "Vectors"
        else:
            inputs = "Sources"
    elif re.search(r"\bV\{\w+\}\(d\) = ", op) and not merge(op, decode, fields):
        assert "V{}(n);" in op
        inputs = "SimdAccumulate" if "= V{}(d);" in op else "Simd"
        if complex_mul:
            inputs = "Complex(true)"
    elif "X{intsize}(d) = FPToFixed{" in op or "FPToFixedJS(" in op:
        inputs = "General"
    if "VL < esize * 4" in op:
        assert inputs == "Vectors"
        inputs = "Matrix"
    if call == "FPTrigSMul":
        inputs = "TrigSign"
    return Operation(
        call,
        step,
        predicate,
        "identity : bits(esize) = FPDefaultNaN" in op,
        "FPReduce{esize, segbits}" in op,
        inputs,
        narrow,
        "FPRounding_ODD" in op,
        "FPRoundingMode(FPCR())" in op
        or names.get("rounding") == "FPRoundingMode(FPCR())",
        names.get("exact") == "TRUE",
        sign,
        precision,
        fixed,
    )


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
    rows: list[dict],
    register: str,
    features: dict[str, int] | None = None,
    *,
    state: str = "AArch64",
) -> dict[str, int]:
    (reg,) = (r for r in rows if r.get("state") == state and r["name"] == register)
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

    groups: defaultdict[str, list[str]] = defaultdict(list)
    merges: defaultdict[tuple[int, bool, str], list[str]] = defaultdict(list)
    for f in forms:
        if f.merge:
            merges[*f.merge, f.floating.sign if f.floating else "Full"].append(f.name)
        if not (op := f.floating):
            continue
        precision = op.precision or op.step
        if precision.isdecimal():
            selected = rule(op, precision == "2")
        else:
            a, b = rule(op, True), rule(op, False)
            selected = a if a == b else f"if step==2{{{a}}}else{{{b}}}"
        identity = control["AH"] if op.nan else 0
        action = f"{{let step={op.step};Floating{{step,control:{selected},predicate:{op.predicate},identity:{identity},segments:{str(op.segments).lower()},inputs:Inputs::{op.inputs},sign:Sign::{op.sign}}}}}"
        groups[action].append(f.name)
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
        "pub(in crate::aarch64) fn floating(inst:&Instruction)->Option<Floating>{let word=inst.fields;Some(match inst.code(){",
        *(
            "|".join(f"Code::{n}" for n in names) + f"=>{action},"
            for action, names in groups.items()
        ),
        "_=>return None,})}",
    ]
