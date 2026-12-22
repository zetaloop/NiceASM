import re
from typing import TYPE_CHECKING

from ..arm.fields import word_slices

if TYPE_CHECKING:
    from . import Form


def scalar_only(f: Form) -> bool:
    if "FPSCR().Len" not in f.decode and "FPSCR().Stride" not in f.decode:
        return False
    assert (
        "if FPSCR().Len != '000' || FPSCR().Stride != '00' then Undefined();"
        in f.decode
    )
    return True


def list_limit(f: Form) -> int:
    assert ("regs > 16" in f.decode) == ("<dreglist>" in f.template)
    if f.value & 1:
        assert "(d+regs) > 16" in f.decode
        return 16
    assert "(d+regs) > 32" in f.decode
    return 32


def element_bits(f: Form, field: str = "size") -> int:
    pos, size = f.fields[field]
    assert size == 2 and f.mask >> pos & 3 == 3
    return 8 << (f.value >> pos & 3)


def selection(f: Form) -> str:
    assert "cc::(cc[1] XOR cc[0])::'0'" in f.decode
    pos, width = f.fields["cc"]
    assert width == 2 and f.mask >> pos & 3 == 3
    cc = f.value >> pos & 3
    return f"Condition::ALL[{cc * 4 + cc.bit_count() % 2 * 2}]"


def moves(f: Form) -> str | None:
    op = f.operation
    if "StandardFPCR()" in op and ("FPConvert{" in op or "FPConvertBF(" in op):
        assert len(f.slots()) == 2
        return "Copy(effects::Part::Full,effects::Part::Full)"
    if "if to_arm_registers then" in op and "CheckVFPEnabled" in op:
        return "Pair"
    if "ZeroExtend{64}(imm)" in op or "D(d+r) = NOT(imm64)" in op:
        return "Constant(false)"
    if "D(d+r) = D(d+r)" in op and "imm64" in op:
        return "Constant(true)"
    dst = src = "Full"
    if "if to_arm_register then" in op and "CheckVFPEnabled" in op:
        if "Zeros{16}" in op:
            src = "Low(16)"
    elif ("index*:esize" in op and "R(t)" in op) or "let scalar : bits(esize)" in op:
        width = int(f.mnemonic.split("_")[-1].lstrip("SU"))
        src = f"Low({width})"
        if "D(d)[index*:esize] =" in op:
            dst = src
    elif "S(d)[31:16] = H(m)" in op:
        dst, src = "Top", "Low(16)"
    elif "H(d) = S(m)[31:16]" in op:
        src = "Top"
    elif "S(d)[lowbit+15:lowbit]" in op:
        assert "convert_from_half : boolean = (op == '0')" in f.decode
        assert "if T == '1' then 16 else 0" in f.decode
        half = "Top" if f.value >> f.fields["T"][0] & 1 else "Low(16)"
        if f.value >> f.fields["op"][0] & 1:
            dst = half
        else:
            src = half
    elif " = FPConvertBF(S(m)" in op:
        dst = "Top" if "S(d)[31:16]" in op else "Low(16)"
    elif "S(d) = S(m)" not in op:
        return None
    assert len(f.slots()) == 2
    return f"Copy(effects::Part::{dst},effects::Part::{src})"


def arithmetic(f: Form) -> str | None:
    if not f.mnemonic.endswith(("_F16", "_F32", "_F64")):
        return None
    op = f.operation
    if "FPCompare" in op:
        return "Compare"
    if "FPSqrt{" in op:
        return "Sqrt"
    if "FPRecipEstimate{" in op:
        return "Reciprocal"
    if "FPRSqrtEstimate{" in op:
        return "ReciprocalSqrt"
    if "FPMulAddH(" in op:
        return "LongProduct"
    if "FPDiv{" in op:
        return "Divide"
    if (
        "FPMul{" in op
        or "FPMulAdd{" in op
        or "FPRecipStep{" in op
        or "FPRSqrtStep{" in op
    ):
        return "Product"
    if "FPAdd{" in op or "FPSub{" in op:
        return "Add"
    if "FPMax" in op or "FPMin" in op:
        return "Extremum"
    return None


def integer_conversion(f: Form) -> bool:
    return any(
        call in f.operation
        for call in ("FixedToFP{", "FPToFixed{", "FPToFixedJS(", "FPRoundInt{")
    )


def fp_control(f: Form) -> str:
    op = f.operation
    standard = "StandardFPCR()" in op and "advsimd : boolean = FALSE" not in f.decode
    half = False
    if "FPConvert{" in op or "FPConvertBF(" in op:
        _, dst, src = f.mnemonic.split("_")
        kind = {
            ("F16", "F32"): "ToHalf",
            ("F16", "F64"): "ToHalf",
            ("F32", "F16"): "FromHalf",
            ("F64", "F16"): "FromHalf",
            ("F32", "F64"): "Narrow",
            ("F64", "F32"): "Widen",
            ("BF16", "F32"): "ToBfloat",
        }[dst, src]
    elif f.mnemonic.endswith("_BF16") and "FPMulAdd{" in op:
        kind = "Product"
    elif kind := arithmetic(f):
        half = f.mnemonic.endswith("_F16")
        if "FPRecipStep{" in op or "FPRSqrtStep{" in op:
            standard = True
    elif integer_conversion(f):
        suffix = f.mnemonic.split("_")[1:]
        half = "F16" in suffix
        rounding = "FPRoundingMode(fpcr)" in op
        if "zero_rounding" in f.decode and (
            len(suffix) == 1 or not suffix[0].startswith("F")
        ):
            pos, bits = f.fields["op"]
            assert bits == 1 and f.mask & (1 << pos)
            rounding &= not bool(f.value & (1 << pos))
        if "FPRoundInt{" in op:
            exact = "exact : boolean = TRUE" in f.decode
            kind = (
                f"Round{{exact:{str(exact).lower()},rounding:{str(rounding).lower()}}}"
            )
        else:
            dst, src = suffix
            if dst.startswith("F"):
                significant = int(src[1:]) - int(src.startswith("S"))
                if significant <= {"F16": 11, "F32": 24, "F64": 53}[dst]:
                    return "None"
                kind = f"FromFixed{{significant:{significant},rounding:{str(rounding).lower()}}}"
            else:
                kind = f"ToFixed{{rounding:{str(rounding).lower()}}}"
    else:
        return "None"
    assert standard or "EffectiveFPCR()" in op
    return f"Some(effects::Control{{op:effects::Float::{kind},standard:{str(standard).lower()},half:{str(half).lower()}}})"


def scalar(f: Form) -> str:
    op = f.operation
    slots = f.slots()
    inputs = sum(
        1 << i for i, s in enumerate(slots) if i and s.startswith("Slot::Vector")
    )
    if "let to_fixed :" in f.decode:
        assert "frac_bits" in f.decode and "S(d)[size-1:0]" in op
        inputs = 1
    elif "FPCompare{" in op:
        inputs |= 1
    elif len(slots) == 3:
        if "VFPNegMul" in op:
            accum = "= VFPNegMul_VNMUL;" not in f.decode
        else:
            accum = bool(re.search(r"(?<!\w)S\(d\)(?!\s*=)", op))
        if accum:
            inputs |= 1
    assert inputs
    width = int(f.mnemonic.rsplit("_", 1)[1][1:])
    assert width in (16, 32, 64)
    if "FPAbs{" in op:
        width -= 1
    if "FPSCR()[31:28]" in op:
        result = "Compare" if "FPCompare{" in op else "Convert"
    elif "frac_bits < 0" in f.decode:
        result = "Fixed"
    else:
        result = "Value"
    return (
        f"Scalar{{inputs:{inputs},width:{width},result:effects::ResultKind::{result}}}"
    )


def saturation(f: Form) -> str:
    if "FPSCR().QC =" not in f.operation or "shift" in f.operation:
        return "false"
    if "SatQ{esize}(diff," in f.operation:
        assert "diff : integer = element1 - element2" in f.operation
        return "inst.operand(1)!=inst.operand(2)"
    return "true"


def vector_shift(f: Form) -> str:
    op = f.operation
    if len(f.slots()) == 2 or "result[2*esize-1:0]" in op:
        return "Copy(effects::Part::Full,effects::Part::Full)"
    typ = f.mnemonic.split("_")[-1]
    width = int(typ.lstrip("IUS"))
    signed = typ.startswith("S")
    rounded = "RShr(" in op or "shift = -shift;" in op
    saturate = "FPSCR().QC =" in op
    if "[e*:esize][7:0]" in op:
        kind = "Variable"
    elif "Qin(m>>1)" in op:
        kind = "Narrow"
    elif "NOT(mask)" in op:
        kind = "InsertLeft" if "LSL" in op else "InsertRight"
    elif "element << shift_amount" in op or "LSL" in op:
        kind = "Left"
    else:
        assert "element >> shift_amount" in op or "RShr(" in op
        kind = "Accumulate" if " + result" in op else "Right"
    convert = (
        "src_unsigned" in op
        and signed
        and f.mnemonic.split("_")[0].endswith(("U", "UN"))
    )
    return f"Shift(effects::ShiftRule{{kind:effects::Motion::{kind},width:{width},signed:{str(signed).lower()},rounded:{str(rounded).lower()},saturate:{str(saturate).lower()},convert:{str(convert).lower()}}})"


def packed_integer(f: Form) -> str:
    op = f.operation
    if "d == m then" in op:
        if "D(d+r)[(2*e+1)*:esize]" in op:
            return f"Exchange({int(f.mnemonic.split('_')[-1])})"
        return "Exchange(0)"
    if "position+127:position" in op:
        return "Packed(effects::Inputs::Extract,8)"
    if "UnsignedRecipEstimate" in op or "UnsignedRSqrtEstimate" in op:
        return "Packed(effects::Inputs::Estimate,32)"
    if "Qin(m>>1)[e*:(2*esize)][esize-1:0]" in op:
        width = int(f.mnemonic.split("_")[-1][1:]) // 2
        return f"Packed(effects::Inputs::Narrow,{width})"
    slots = f.slots()
    assert slots[0].startswith("Slot::Vector")
    width = 0
    if slots[-1].startswith("Slot::Lane"):
        if "4 * index" in op or "4 * i +" in op:
            width = 32
        else:
            width = int(f.mnemonic.rsplit("_", 1)[1][1:])
            assert width in (16, 32)
    accum = bool(re.search(r"\b[DQ](?:in)?\(d[^)]*\)(?:\[[^]]+\])?(?!\[|\s*=)", op))
    kind = "Accumulate" if accum else "Whole"
    return f"Packed(effects::Inputs::{kind},{width})"


def list_index(f: Form) -> str:
    if f.encoding == "Arm":
        assert f.fields["P"] == (24, 1) and f.fields["U"] == (23, 1)
        assert f.mask & 0x1800000 == 0x1800000
        mode = ("Da", "Ia", "Db", "Ib")[f.value >> 23 & 3]
    elif "if increment then" in f.operation:
        assert "wordhigher : boolean = FALSE" in f.decode
        mode = "Ia" if "increment : boolean = TRUE" in f.decode else "Db"
    else:
        start = re.search(r"var address : bits\(32\) = R\(\w+\)([^;]*);", f.operation)
        assert start and start[1].strip() in ("", "- 4*BitCount(registers)")
        mode = "Db" if start[1] else "Ia"
    return "effects::Index::" + mode


def data_transfer(f: Form, slots: list[str]) -> str:
    op = " ".join(f.operation.split())
    if "Hint_Preload" in op:
        return "Address(effects::Data::Preload)"
    if "BranchWritePC(" in op:
        pos, width = f.fields["H"]
        assert "is_tbh" in op and width == 1 and f.mask & (1 << pos)
        kind = f"Table({1 + (f.value >> pos & 1)})"
    elif "AArch32_SysReg" in op:
        load = "AArch32_SysRegWriteM(" in op
        assert load or "AArch32_SysRegRead(" in op
        kind = f"Debug({str(load).lower()})"
    else:
        widths = {int(width) for width in re.findall(r"\bMem\w+\{(\d+)\}", op)}
        assert widths and (len(widths) == 1 or widths == {32, 64})
        size = max(widths) // 8
        load = "R(t) =" in op
        exclusive = "ExclusiveMonitorsPass(" in op or "SetExclusiveMonitors(" in op
        pair = "R(t2)" in op
        assert pair == (size == 8)
        assert sum(s.startswith("Slot::Reg(") for s in slots) == 1 + int(
            exclusive and not load
        ) + int(pair and "Rt2" in f.fields)
        order = "Relaxed"
        if "MemO{" in op:
            order = "Acquire" if load else "Release"
        low = not pair and f.fields["Rt"][1] == 3
        kind = (
            f"Core{{load:{str(load).lower()},bytes:{size},low:{str(low).lower()},"
            f"writeback:{str(f.writeback() != 'None').lower()},exclusive:{str(exclusive).lower()},"
            f"order:MemoryOrder::{order},unprivileged:{str('MemU_unpriv{' in op).lower()}}}"
        )
    return f"Address(effects::Data::{kind})"


def integer(f: Form, masks: dict[tuple[int, ...], int]) -> str:
    op = f.operation
    slots = f.slots()
    if "CBWritePC(" in op:
        pos, size = f.fields["op"]
        assert size == 1 and f.mask >> pos & 1
        return f"CompareBranch({str(bool(f.value >> pos & 1)).lower()})"
    if any(s.startswith("Slot::Memory") for s in slots):
        return data_transfer(f, slots)
    if "BranchWritePC(" in op or "BXWritePC(" in op:
        assert len(slots) == 1
        return f"Branch{{link:{str('LR() =' in op).lower()},relative:{str('BranchWritePC(' in op).lower()}}}"
    if "Slot::Address" in slots:
        return "Adr" if "ALUWritePC(" in op else data_transfer(f, slots)
    if any(s.startswith("Slot::System") for s in slots):
        return "Coprocessor"
    if any(s.startswith("Slot::Psr") for s in slots):
        return "Status"
    if "PSTATE.IT[7:0] =" in op:
        return "It"
    if "AArch32_CheckSETENDEnabled()" in op:
        return "Endian"
    if "PSTATE.PAN = value" in op:
        return "Pan"
    if "AArch32_WriteModeByInstr(" in op:
        return "ChangeMode"
    if not slots or not slots[0].startswith(("Slot::Reg(", "Slot::Fixed(")):
        return "None"
    if slots[-1].startswith("Slot::Bits"):
        return f"BitField({str('R(d)[msbit:lsbit]' in op).lower()})"
    if "if PSTATE.GE[" in op:
        return "SelectBytes"

    count = sum(s.startswith(("Slot::Reg(", "Slot::Fixed(")) for s in slots)
    pair = "R(dLo)" in op
    write = 2 if pair else int("R(d)" in op)
    assert write or "PSTATE.N" in op or "PSTATE.[N,Z,C,V]" in op, f.name
    tied = (
        "Rdn" in f.fields
        or "Rdm" in f.fields
        or slots[0] == "Slot::Fixed(Register::SP)"
        or (pair and "R(dHi)" in op.split("R(dHi) =")[0])
    )
    reads = [0xFFFFFFFF if j >= write or tied else 0 for j in range(count)]
    if "rotation :" in f.decode:
        reads[-1] = sum(
            ((1 << (int(hi) - int(lo) + 1)) - 1) << int(lo)
            for hi, lo in set(re.findall(r"rotated\[(\d+):(\d+)\]", op))
        )
        assert reads[-1]
    if "R(m)[size-1:0]" in op:
        assert "8 << UInt(sz)" in f.decode
        reads[-1] = (1 << element_bits(f, "sz")) - 1
    if "R(m)[15:8]" in op and "SignExtend{24}" in op:
        reads[-1] = 0xFFFF
    if "m_index" in f.decode or "m_high" in f.decode:
        for j, name in enumerate(("N", "M")):
            if j == 0 and "n_index" not in f.decode:
                continue
            pos, size = f.fields[name]
            assert size == 1 and f.mask >> pos & 1
            reads[write + j] = 0xFFFF << (16 * (f.value >> pos & 1))
    if "tbform" in f.decode:
        high = "Asr" in slots[-1]
        reads[1:] = [0xFFFF0000, 0xFFFF] if high else [0xFFFF, 0xFFFF0000]
    if "R(d)[31:16] = imm16" in op:
        return "Upper"
    assert len(reads) == count
    return f"Integer({write},{masks.setdefault(tuple(reads), len(masks))})"


def register_rule(
    f: Form, fp_memory: bool, integer_reads: dict[tuple[int, ...], int]
) -> str:
    if rule := moves(f):
        return rule
    if "CheckCryptoEnabled32()" in f.operation:
        slots = f.slots()
        assert all(s.startswith("Slot::Vector") for s in slots)
        if not re.search(r"=\s*Q\(d>>1\)", f.operation):
            assert len(slots) == 2
            source = "Low(32)" if "Q(m>>1)[31:0]" in f.operation else "Full"
            return f"Copy(effects::Part::Full,effects::Part::{source})"
        masks = dict(word_slices(f.operation))
        if "Q(n>>1)[31:0]" in f.operation:
            masks["n"] = 1
        if not masks:
            return "Packed(effects::Inputs::Accumulate,0)"
        roles = "dnm" if len(slots) == 3 else "dm"
        assert masks.keys() <= set(roles)
        fields = [masks.get(name, 15) for name in roles]
        return f"Packed(effects::Inputs::Words({fields + [0] * (3 - len(fields))}),32)"
    if f.group in {
        "fpdp2reg",
        "fpdp3reg",
        "fpcvtrnd",
        "fpminmaxnm",
        "fp_2r",
        "fp_3r",
        "fp_toint",
        "fp_minmax",
    }:
        return scalar(f)
    if f.group in {"movfpsr", "fp_msr"}:
        return "FloatStatus"
    if integer_conversion(f):
        assert "StandardFPCR()" in f.operation
        return "Copy(effects::Part::Full,effects::Part::Full)"
    if f.mnemonic.endswith("_BF16"):
        if "FPMulAdd{" in f.operation:
            assert "sel : integer = UInt(Q)" in f.decode
            pos, bits = f.fields["Q"]
            assert bits == 1 and f.mask & (1 << pos)
            return f"Packed(effects::Inputs::Interleaved({str(bool(f.value & (1 << pos))).lower()}),16)"
        assert "BFMulH(" in f.operation or "BFMatMulAddH(" in f.operation
        return "Packed(effects::Inputs::Accumulate,32)"
    if f.mnemonic.endswith(("_F16", "_F32")) and f.group in (
        "simd2reg_misc",
        "simd_2r_misc",
    ):
        if "FPAbs{" in f.operation:
            return f"Packed(effects::Inputs::Magnitude,{f.mnemonic[-2:]})"
        if "FPNeg{" in f.operation:
            return "Copy(effects::Part::Full,effects::Part::Full)"
    if arithmetic(f):
        slots = f.slots()
        assert slots[0].startswith("Slot::Vector") and slots[1].startswith(
            "Slot::Vector"
        )
        accum = bool(
            re.search(r"\bD(?:in)?\(d\+r\)(?:\[[^]]+\])?(?!\s*=|\[)", f.operation)
        )
        size = int(f.mnemonic.rsplit("_", 1)[1][1:])
        if "FPAbs{" in f.operation and "FPCompare" in f.operation:
            kind = "Magnitude"
        elif "rot" in f.fields and accum:
            pos, bits = f.fields["rot"]
            assert bits == 2 and "operand1[(e*2+1)*:esize]" in f.operation
            kind = f"Complex({pos})"
        else:
            kind = "Accumulate" if accum else "Whole"
        return f"Packed(effects::Inputs::{kind},{size})"
    if "ConditionHolds(condition)" in f.operation:
        return f"Select({selection(f)},{element_bits(f)})"
    if (
        f.group in {"simd2reg_shift", "simd_2r_shift"}
        or "D(n+r)[e*:esize][7:0]" in f.operation
    ):
        return vector_shift(f)
    if f.group in {
        "simd3reg_same",
        "simd_3same",
        "simd3reg_diff",
        "simd_3diff",
        "simd2reg_misc",
        "simd_2r_misc",
        "simd3reg_sameext",
        "simd_3sameext",
        "simd3reg_ext",
        "simd_ext",
        "simd2reg_scalar",
        "simd_2r_sc",
        "simd_dotprod",
        "tsimd_dotprod",
    } and f.mnemonic.startswith("V"):
        return packed_integer(f)
    if fp_memory and "reglist>" in f.template:
        load = "S(d+r) =" in f.operation
        assert load != ("= S(d+r)" in f.operation)
        assert f.fields["imm8"] == (0, 8) and f.fields["U"] == (23, 1)
        assert f.mask & (1 << 23)
        index = "Ia" if f.value & (1 << 23) else "Db"
        return f"Vectors{{load:{str(load).lower()},limit:{list_limit(f)},index:effects::Index::{index}}}"
    if f.structure or fp_memory:
        access = re.search(r"Mem[AU]\{[^}]+\}\([^)]+\)(\s*=)?", f.operation)
        assert access
        load = access[1] is None
        if f.structure:
            width = int(f.mnemonic.split("_")[-1])
            elements = 1 + len(re.findall(r"\blet d\d+ :", f.decode))
            assert elements == int(f.mnemonic.split("_")[0][-1])
        else:
            width = element_bits(f)
            elements = 1
        return f"VectorMemory{{load:{str(load).lower()},width:{width},elements:{elements}}}"
    if "let is_vtbl :" in f.decode:
        pos, width = f.fields["op"]
        assert (
            width == 1
            and f.mask & (1 << pos)
            and "is_vtbl : boolean = (op == '0')" in f.decode
        )
        return f"Lookup{{extend:{str(bool(f.value & (1 << pos))).lower()}}}"
    if "<banked_reg>" in f.template:
        return "Banked"
    if "let registers :" in f.decode:
        access = re.search(r"Mem[SAU]\{32\}\(address\)(\s*=)?", f.operation)
        assert access
        load = access[1] is None
        pair = "BitCount(registers) < 2" in f.decode
        return f"List{{load:{str(load).lower()},pair:{str(pair).lower()},index:{list_index(f)}}}"
    if "AArch32_ExceptionReturn(" in f.operation:
        if "ELR_hyp()" in f.operation:
            return "Eret"
        assert "MemA{32}" in f.operation
        return f"Rfe({list_index(f)})"
    if "Rmode(13,mode)" in f.operation:
        return f"Srs({list_index(f)})"
    if "UpdateEDSCRFields()" in f.operation:
        assert f.mnemonic.startswith("DCPS")
        return f"Entry(effects::Entry::Debug({f.mnemonic[-1]}))"
    if "Halt(DebugHalt_HaltInstruction" in f.operation:
        return "Halt"
    if "AArch32_ESBOperation()" in f.operation:
        return "SynchronizeErrors"
    for call, entry in (
        ("AArch32_CallSupervisor", "Supervisor"),
        ("AArch32_CallHypervisor", "Hypervisor"),
        ("AArch32_TakeSMCException", "Monitor"),
        ("AArch32_SoftwareBreakpoint", "Breakpoint"),
    ):
        if f"{call}(" in f.operation:
            return f"Entry(effects::Entry::{entry})"
    return integer(f, integer_reads)


def transfer(f: Form) -> str:
    if "AArch32_CallHypervisor(" in f.operation:
        return "Some(effects::Transfer::Hypervisor)"
    if "AArch32_TakeSMCException(" in f.operation:
        return "Some(effects::Transfer::Monitor)"
    if "AArch32_ExceptionReturn(" in f.operation:
        if "ELR_hyp()" in f.operation:
            return "Some(effects::Transfer::Eret)"
        if "SPSR_curr()" in f.operation:
            assert "wback && registers[n] == '1'" in f.decode
            return "Some(effects::Transfer::Saved{optional:inst.writeback_listed()})"
        assert "MemA{32}" in f.operation
        return "Some(effects::Transfer::Memory)"
    if "ALUExceptionReturn" in f.operation and f.setflags():
        if "let d : integer = 15;" in f.decode:
            assert "if n != 14 then UnpredictableProcedure()" in f.decode
            return f"Some(effects::Transfer::Saved{{optional:{f.register_value('n')} != 14}})"
        if f.encoding == "Arm":
            assert f.fields["Rd"] == (12, 4)
            return "(inst.fields & 0xf000==0xf000).then_some(effects::Transfer::Saved{optional:false})"
    return "None"


def shift_count(f: Form) -> str:
    if "PSTATE.C = carry" not in f.operation or "R(s)[7:0]" not in f.operation:
        return "None"
    if (
        "if setflags then" in f.operation
        and not f.setflags()
        and "!InITBlock()" not in f.decode
    ):
        return "None"
    assert "UInt(Rs)" in f.decode
    return f"Some(Register::ALL[operand::read({f.wire('Rs')},word) as usize])"


def flags(f: Form) -> str:
    op = " ".join(re.sub(r"//[^\n]*", "", f.operation).split())
    none = "FlagEffects::default()"
    all_bits = "FlagEffects::APSR"
    carry = "Flag::C.mask()"
    nzcv = "FlagEffects::NZCV"
    if "ConditionHolds(condition)" in op:
        return f"FlagEffects::access({selection(f)}.flags_read(),0)"
    if "PSTATE.GE" in op:
        if "if PSTATE.GE[" in op:
            return "FlagEffects::access(FlagEffects::GE,0)"
        return "FlagEffects::access(0,FlagEffects::GE)"
    if "PSTATE.Q = '1'" in op:
        if "saturate_to" in f.decode and "SignedSatQ" in op:
            pos, width = f.fields["sat_imm"]
            assert "saturate_to : integer{} = UInt(sat_imm)+1" in f.decode
            # A signed saturation as wide as its input cannot saturate.
            shift = f.slots()[-1]
            if "ShiftKind::Asr" in shift:
                return f"FlagEffects::signed_saturation({shift}.read(inst),operand::read({f.wire('sat_imm')},inst.fields)+1)"
            mask = ((1 << width) - 1) << pos
            return f"FlagEffects::saturation(inst.fields & {mask:#x} != {mask:#x})"
        return "FlagEffects::saturation(true)"
    if "CPSRWriteByInstr(" in op:
        assert "write_spsr : boolean = (R == '1')" in f.decode
        return f"FlagEffects::status_write({f.slots()[0]}.read(inst))"
    if "GetPSRFromPSTATE" in op:
        assert "read_spsr : boolean = (R == '1')" in f.decode
        return f"if inst.fields & {1 << f.fields['R'][0]:#x}==0 {{FlagEffects::access({all_bits},0)}} else {{{none}}}"
    if "PSTATE.[N,Z,C,V] = FPSR()" in op:
        assert f.slots()[0] == "Slot::FlagsOrReg"
        return "inst.fp_status_flags()"
    if "SysRegReadCanWriteAPSR" in op:
        assert f.slots()[0] == "Slot::FlagsOrReg"
        return f"if inst.fields & 0xf000==0xf000 && !self.constrained(inst) {{FlagEffects::access(0,{nzcv})}} else {{{none}}}"
    if "AArch32_ExceptionReturn(" in op or (
        "let d : integer = 15;" in f.decode and "ALUExceptionReturn" in op
    ):
        return f"FlagEffects::access(0,{all_bits})"
    if any(
        call in op
        for call in (
            "AArch32_CallSupervisor(",
            "AArch32_CallHypervisor(",
            "AArch32_TakeSMCException(",
            "AArch32_SoftwareBreakpoint(",
            "Halt(",
        )
    ):
        return f"FlagEffects::access({all_bits},0)"
    if "PSTATE.C" not in op and "PSTATE.[N,Z,C,V]" not in op and "PSTATE.N =" not in op:
        return none

    slots = f.slots()
    if slots and "IndexShift::" in slots[-1]:
        kind = re.search(r"IndexShift::(\w+)", slots[-1])
        assert kind
        if kind[1] in ("Arm", "Rrx"):
            return (
                f"FlagEffects::shift(IndexShift::{kind[1]}.read(inst.fields).into(),0)"
            )
        return none

    read = carry if re.search(r"AddWithCarry[^;]*, PSTATE.C\)", op) else "0"
    conditional = "setflags : boolean = !InITBlock()" in f.decode
    writes = conditional or "if setflags then" not in op or f.setflags()
    if "PSTATE.[N,Z,C,V] = nzcv" in op:
        written = nzcv
    elif "PSTATE.N =" in op:
        written = "FlagEffects::NZ"
        if "PSTATE.C = carry" in op:
            if "Slot::Modified" in slots:
                assert f.expansion()
                written = "if self.expansion().unwrap().rotates(inst.fields) {FlagEffects::NZC}else{FlagEffects::NZ}"
            elif shift_count(f) != "None" or slots[-1].startswith("Slot::Shift("):
                written = "FlagEffects::NZC"
    else:
        assert "PSTATE.C ignored" in f.operation or "Shift" in op
        return none
    if not writes:
        written = "0"
    elif conditional:
        written = f"if inst.slot==ItSlot::Outside {{{written}}} else {{0}}"
    elif f.encoding == "Arm" and "ALUExceptionReturn" in op:
        assert f.fields["Rd"] == (12, 4)
        other = "else " + written if written.startswith("if ") else f"else{{{written}}}"
        written = f"if inst.fields & 0xf000==0xf000 {{{all_bits}}}{other}"
    if read == "0" and slots[-1].startswith("Slot::Shift("):
        return f"FlagEffects::shift({slots[-1]}.read(inst),{written})"
    if read == written == "0":
        return none
    return f"FlagEffects::access({read},{written})"
