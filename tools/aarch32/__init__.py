import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from xml.etree import ElementTree as ET

from .. import names
from ..arm.decode import diagram, node_dispatch, pattern
from ..arm.slot import Slot
from . import effects, structure, system, vector

type Fields = dict[str, tuple[int, int]]

EXCLUSIVE = {"ldst_excl", "ldstex", "ldstex_bhd", "ldastl"}
MULTIPLE = {"ldstm", "ldstexcept"}
COPROCESSOR = {"movcpgp32", "movcpgp64", "cp_mov32", "cp_mov64"}
CP_MEMORY = {"ldstcp", "cp_ldst"}
FP_MEMORY = {"ldstsimdfp", "simdfp_ldst"}
TABLE = {"simd3reg_tbl", "simd_tbl"}
STRUCTURE = {
    "ldstv_ms",
    "ldstv_ssone",
    "ldv_ssall",
    "asimldstms",
    "asimldstss",
    "asimldall",
}
VECTOR = {
    "movsimdgp",
    "simd_dup_el",
    "simd2reg_dup",
    "simd_dup_sc",
    "simd3reg_ext",
    "simd_ext",
    "simd2reg_scalar",
    "simd_2r_sc",
    "floatdpmac",
    "tfloatdpmac",
    "simd_dotprod",
    "tsimd_dotprod",
    "fpimm",
    "fp_movi",
    "simd1reg_imm",
    "simd_1r_imm",
    "simd2reg_shift",
    "simd_2r_shift",
    "simd2reg_misc",
    "simd_2r_misc",
    "fpdp2reg",
    "fp_2r",
    "fpcvtrnd",
    "fp_toint",
    "fpextins",
    "fp_extins",
    "simd3reg_same",
    "simd_3same",
    "simd3reg_diff",
    "simd_3diff",
    "simd3reg_sameext",
    "simd_3sameext",
    "movfpgp16",
    "movfpgp32",
    "movsimdfpgp64",
    "fp_mov16",
    "fp_mov32",
    "simdfp_mov64",
    "fpdp3reg",
    "fpcsel",
    "fpminmaxnm",
    "fp_3r",
    "fp_csel",
    "fp_minmax",
}
CONTROL = {
    "barriers",
    "system",
    "hints",
    "movsr_hint_imm",
    "movsr_reg",
    "mrs_bank",
    "mrs_spec",
    "msr_bank",
    "msr_spec",
    "except",
    "bxj_reg",
    "bx_jaz",
    "dcps",
    "eret",
    "setpan",
    "cps",
    "cps16",
    "movfpsr",
    "fp_msr",
}
TRANSFERS = {
    "lddlit",
    "ldlit_unsigned",
    "ldlit_signed",
    "ldstimm",
    "ldstximm",
    "preload_imm",
    "preload_reg",
    "ldstreg",
    "ldstxreg",
    "ldstd_imm",
    "ldstd_post",
    "ldstd_pre",
} | {
    f"ldst_{sign}_{mode}"
    for sign in ("signed", "unsigned")
    for mode in ("post", "nimm", "unpriv", "pre", "pimm", "reg")
}

REGISTERS = {
    "bfx",
    "bfi",
    "extend",
    "extendr",
    "pack",
    "sat16",
    "sat32",
    "sat_bit",
    "mul_half",
    "clz",
    "crc32",
    "intsat",
    "mul_word",
    "parallel",
    "reverse",
    "selbytes",
    "smul_div",
    "usad",
    "addsub_par",
    "dpint_2r",
    "lmul",
    "div",
    "mul_abd",
}

SHIFTED = {"dpint_shiftr", "shiftr"} | {
    f"{family}_{kind}"
    for family in ("intdp3reg", "intdp2reg", "logic3reg")
    for kind in ("immsh", "regsh")
}


def split_pattern(bits: str, keys: str, fields: Fields) -> tuple[int, int]:
    mask = value = 0
    for name in keys.split(":"):
        pos, n = fields[name]
        fixed, ones = pattern(bits[:n], pos)
        mask |= fixed
        value |= ones
        bits = bits[n:]
    assert not bits
    return mask, value


MODIFIED = {"intdp2reg_imm", "intdp1reg_imm", "log2reg_imm", "dpint_immm"}
IMMEDIATES = MODIFIED | {
    "dpint_imms",
    "movw",
    "addsub16_1l_imm",
    "addsub16_2l_imm",
    "adjsp16",
    "addpcsp16",
    "ldlit16",
}


@dataclass
class Form:
    name: str
    mnemonic: str
    encoding: str
    mask: int
    value: int
    excluded: list[tuple[int, int]]
    should: int
    default: int
    fields: Fields
    decode: str
    operation: str
    group: str
    template: str
    optional: bool
    wide_suffix: bool
    address_form: str | None
    feature: str | None
    structure: tuple[Slot, Slot] | None = None

    def wire(self, *keys: str) -> str:
        return "&" + str([self.fields[key] for key in keys])

    def expansion(self) -> str | None:
        if "cmode" in self.fields and "AdvSIMDExpandImm" in self.decode:
            assert (
                self.fields["cmode"] == (8, 4)
                and self.fields["imm3"] == (16, 3)
                and self.fields["imm4"] == (0, 4)
            )
            cmode = self.value >> 8 & 14
            if cmode < 14:
                assert cmode in (0, 8, 12)
                return f"Expansion::Vector{{high:{self.fields['i'][0]},cmode:{cmode}}}"
        if "A32ExpandImm(imm12)" in self.decode and "<spec_reg>" in self.template:
            return "Expansion::Arm"
        if self.group not in MODIFIED or self.mnemonic == "ADR":
            return None
        if self.encoding == "Wide":
            return "Expansion::Thumb"
        return "Expansion::Arm"

    def uses_carry(self) -> str:
        if self.group not in IMMEDIATES or "PSTATE.C = carry" not in self.operation:
            return "false"
        if "setflags : boolean = !InITBlock()" in self.decode:
            return "inst.slot == ItSlot::Outside"
        if "setflags : boolean" in self.decode and not self.setflags():
            return "false"
        if self.encoding == "Arm" and "ALUExceptionReturn" in self.operation:
            return "inst.fields & 0xf000 != 0xf000"
        return "true"

    def setflags(self) -> bool:
        if "setflags : boolean = (S == '1')" in self.decode:
            bit = 1 << self.fields["S"][0]
            assert self.mask & bit
            return bool(self.value & bit)
        return "setflags : boolean = TRUE;" in self.decode

    def spelling(self) -> str:
        return (
            self.mnemonic + "S"
            if "setflags : boolean = !InITBlock()" in self.decode
            else self.mnemonic
        )

    def binding(self) -> str:
        if "cmode" in self.fields and self.optional:
            return "First"
        if (
            "<dt1>.<dt2>" in self.template
            and "to_integer" in self.decode
            and "frac_bits" not in self.decode
        ):
            return "IntegerConversion"
        if re.search(r"<([SD]dm)>, <\1>", self.template):
            return "Repeated"
        if "<Sm1>" in self.template:
            return "Singles"
        if "t2 : integer = t + 1" in self.decode:
            return "Pair"
        if (
            self.group in TRANSFERS | EXCLUSIVE
            and "t2 : integer = UInt(Rt2)" in self.decode
        ):
            return "OptionalPair"
        if "Rdn" in self.fields or "{SP, }SP" in self.template:
            if "Rm" in self.fields and self.mnemonic in {
                "ADD",
                "AND",
                "ADC",
                "EOR",
                "ORR",
            }:
                return "Commutative"
            return "First"
        if "Rdm" in self.fields:
            return (
                "First"
                if "Rs" in self.fields and "DM" not in self.fields
                else "Commutative"
            )
        if self.optional:
            return "Optional"
        return "Direct"

    def alias(self) -> str:
        if self.group in CP_MEMORY:
            return "CoprocessorMemory"
        if self.group in COPROCESSOR:
            return "Coprocessor"
        if self.mnemonic in ("VLDM", "VSTMDB") and not self.literal():
            return "VectorStack"
        if self.mnemonic in ("LDM", "STMDB") and not self.template.endswith("^"):
            return "Stack"
        if (
            self.mnemonic in ("LDR", "STR")
            and "Rm" not in self.fields
            and self.writeback() == ("Post" if self.mnemonic == "LDR" else "Pre")
        ):
            return "Single"
        if self.mnemonic == "VORR":
            return "Move"
        if self.name == "MUL_T1":
            return "Multiply"
        binding = self.binding()
        if binding in ("Repeated", "Singles", "Pair"):
            return binding
        return "Direct"

    def fixed_shift(self) -> str | None:
        if fixed := re.search(r"DecodeImmShift\((\w+)::'0',", self.decode):
            return "Asr" if self.value & (1 << self.fields[fixed[1]][0]) else "Lsl"
        return None

    def registers(self) -> list[Slot]:
        slots = []
        for k, sp in dict.fromkeys(re.findall(r"<(R\w+)>|\b(SP)\b", self.template)):
            if sp:
                slots.append(Slot("Fixed", "(Register::SP)"))
            elif k == "Rs":
                if "stype" in self.fields:
                    slots.append(
                        Slot(
                            "Variable",
                            f"({self.fields['stype'][0]},{self.fields[k][0]})",
                        )
                    )
                    continue
                kind = re.search(r"(\w+) <Rs>", self.template)
                assert kind
                slots.append(Slot("RegShift", f"(ShiftKind::{kind[1].title()})"))
            else:
                source = re.search(rf"UInt\(((?:\w+::)*{k})\)", self.decode)
                assert source, (self.name, k)
                slots.append(Slot("Reg", f"({self.wire(*source[1].split('::'))})"))
        if "#0" in self.template:
            slots.append(Slot("Imm", "(&[],0)"))
        if "sat_imm" in self.fields:
            bias = int("UInt(sat_imm)+1" in self.decode)
            slots.insert(1, Slot("Saturation", f"({self.wire('sat_imm')},{bias})"))
        if "#<width>" in self.template:
            start = re.search(r"lsbit : integer\{\} = UInt\(([\w:]+)\)", self.decode)
            assert start
            lsb = self.wire(*start[1].split("::"))
            width = "widthm1" in self.fields
            pos, size = self.fields["widthm1" if width else "msb"]
            assert size == 5
            slots.append(
                Slot("Bits", f"{{lsb:{lsb},end:{pos},width:{str(width).lower()}}}")
            )
        if "rotate" in self.fields:
            assert "UInt(rotate::'000')" in self.decode
            slots.append(Slot("Rotate", f"({self.fields['rotate'][0]})"))
        if self.group == "shift16_imm":
            slots.append(Slot("Shift", f"(11,{self.wire('imm5')})"))
        elif "DecodeImmShift(" in self.decode:
            amount = (
                self.wire("imm5")
                if "imm5" in self.fields
                else self.wire("imm3", "imm2")
            )
            if kind := self.fixed_shift():
                slots.append(Slot("FixedShift", f"(ShiftKind::{kind},{amount})"))
            else:
                slots.append(
                    Slot("Shift", f"({self.fields.get('stype', (4, 2))[0]},{amount})")
                )
        return slots

    def data(self) -> list[Slot]:
        slots = []
        for k in ("Rd", "Rdn", "Rt", "Rn"):
            if k in self.fields:
                pos, n = self.fields[k]
                bits = ((1 << n) - 1) << pos
                if not bits & (self.mask | self.should):
                    slots.append(Slot("Reg", f"({self.wire(k)})"))
        if self.mnemonic == "ADR" or self.group == "ldlit16":
            return [*slots, Slot("Address")]
        if self.group in ("adjsp16", "addpcsp16") or (
            "Rn" in self.fields
            and (self.mask >> 16) & 15 == 15
            and (self.value >> 16) & 15 == 13
        ):
            slots.append(Slot("Fixed", "(Register::SP)"))
        if self.group in MODIFIED:
            slots.append(Slot("Modified"))
        else:
            keys = [
                k
                for k in ("imm4", "i", "imm3", "imm8", "imm12", "imm7")
                if k in self.fields
            ]
            shift = 2 if "::'00'" in self.decode else 0
            slots.append(Slot("Imm", f"({self.wire(*keys)},{shift})"))
        return slots

    def literal(self) -> bool:
        if self.group in CP_MEMORY | FP_MEMORY:
            return self.mask & 0xF0000 == 0xF0000
        return self.group in TRANSFERS and "<label>" in self.template

    def offset_shift(self) -> int:
        if self.group in FP_MEMORY:
            assert "UInt(imm8) << (if size == '01' then 1 else 2)" in self.decode
            return 1 if vector.enabled(self, "size == '01'") else 2
        return 2 if "imm8::'00'" in self.decode else 0

    def writeback(self) -> str:
        if self.address_form == "pre-indexed":
            return "Pre"
        if (
            self.address_form == "post-indexed"
            or "postindex : boolean = TRUE" in self.decode
        ):
            return "Post"
        return "None"

    def direction(self) -> str:
        if "U" in self.fields:
            bit = self.fields["U"][0]
            if not self.mask & (1 << bit):
                return f"Direction::Bit({bit})"
            add = bool(self.value & (1 << bit))
        else:
            assert self.group in EXCLUSIVE or "add : boolean = TRUE" in self.decode
            add = True
        return "Direction::Add" if add else "Direction::Sub"

    def index_shift(self) -> str | None:
        if self.group not in TRANSFERS | CP_MEMORY | FP_MEMORY:
            return None
        if "Rm" in self.fields:
            assert self.fields["Rm"] == (0, 4)
            if "imm5" in self.fields:
                assert self.fields["imm5"] == (7, 5) and self.fields["stype"] == (5, 2)
                shift = "Rrx" if self.mask & 0xFE0 == 0xFE0 else "Arm"
                if shift == "Rrx":
                    assert self.value & 0xFE0 == 0x60
            elif "imm2" in self.fields:
                assert self.fields["imm2"] == (4, 2)
                shift = "Thumb"
            else:
                shift = "Fixed(0)"
            return shift
        return None

    def address(self) -> str:
        assert self.fields["Rn"] == (16, 4)
        if shift := self.index_shift():
            return f"AddressForm::Register(IndexShift::{shift},{self.direction()})"
        keys = [k for k in self.fields if k.startswith("imm")]
        shift = self.offset_shift()
        return f"AddressForm::Immediate({self.wire(*keys)},{shift},{self.direction()})"

    def zero_sign(self) -> str:
        if (
            self.group not in TRANSFERS | CP_MEMORY | FP_MEMORY
            or self.literal()
            or "U" not in self.fields
            or "Rm" in self.fields
        ):
            return "0"
        pos = self.fields["U"][0]
        if self.mask & (1 << pos):
            return "0"
        mask = sum(
            ((1 << size) - 1) << pos
            for k, (pos, size) in self.fields.items()
            if k.startswith("imm")
        )
        return f"u32::from(word & {mask:#x} == 0) << {pos}"

    def slots(self) -> list[Slot]:
        if self.structure:
            return list(self.structure)
        if self.group in TABLE:
            assert "length : integer = UInt(len)+1" in self.decode
            return [
                Slot("Vector", f"(VReg::D0,{self.wire('D', 'Vd')})"),
                Slot(
                    "Vectors",
                    f"{{base:VReg::D0,first:{self.wire('N', 'Vn')},count:{self.wire('len')},bias:1}}",
                ),
                Slot("Vector", f"(VReg::D0,{self.wire('M', 'Vm')})"),
            ]
        if self.group in FP_MEMORY:
            if "reglist>" in self.template:
                double = "<dreglist>" in self.template
                assert double == ("UInt(imm8) DIVRM 2" in self.decode)
                kind = "D" if double else "S"
                start = vector.wire(self, kind, "d")
                assert self.fields["imm8"] == (0, 8)
                count = "&[(1,7)]" if double else self.wire("imm8")
                base = "Updated" if "<Rn>!" in self.template else "Register"
                return [
                    Slot("Address")
                    if self.literal()
                    else Slot("Base", f"(Base::{base})"),
                    Slot(
                        "Vectors",
                        f"{{base:VReg::{kind}0,first:{start},count:{count},bias:0}}",
                    ),
                ]
            kind = "S" if "<Sd>" in self.template else "D"
            reg = Slot("Vector", f"(VReg::{kind}0,{vector.wire(self, kind, 'd')})")
            address = (
                Slot("Address")
                if self.literal()
                else Slot("Memory", f"({self.address()},Writeback::None)")
            )
            return [reg, address]
        if self.group in VECTOR:
            slots = []
            for kind, field, indexed, lane in dict.fromkeys(
                re.findall(
                    r"<([RSDQ])(t2?|dm|[dnm])(\[x\])?>(\[(?:<index>|0)\])?",
                    self.template,
                )
            ):
                if kind == "R":
                    slots.append(Slot("Reg", f"({self.wire('R' + field)})"))
                elif indexed or lane:
                    slots.append(vector.lane(self, kind, field))
                else:
                    wire = vector.wire(self, kind, field[0])
                    slots.append(Slot("Vector", f"(VReg::{kind}0,{wire})"))
            if "<rotate>" in self.template:
                slots.append(Slot("Angle", f"({self.wire('rot')})"))
            if self.template.endswith(("#0.0", "#0")):
                slots.append(Slot("Constant", "(0)"))
            if "position : integer{} = 8 * UInt(imm4)" in self.decode:
                width = 4 if vector.enabled(self, "Q == '1'") else 3
                slots.append(Slot("Imm", f"(&[({self.fields['imm4'][0]},{width})],0)"))
            elif "imm4H" in self.fields:
                slots.append(Slot("Float", f"({self.wire('imm4H', 'imm4L')})"))
            elif "cmode" in self.fields:
                if self.expansion():
                    slots.append(Slot("Modified"))
                else:
                    kind = {"I64": "ByteMask", "I8": "Byte", "F32": "Float"}[
                        self.mnemonic.split("_")[-1]
                    ]
                    slots.append(Slot(kind, f"({self.wire('i', 'imm3', 'imm4')})"))
            elif "imm6" in self.fields:
                slots.append(vector.amount(self))
            elif "shift_amount : integer = esize;" in self.decode:
                pos, width = self.fields["size"]
                size = self.value >> pos & ((1 << width) - 1)
                slots.append(Slot("Constant", f"({8 << size})"))
            elif "<fbits>" in self.template:
                assert "size - UInt(imm4::i)" in self.decode
                width = 32 if vector.enabled(self, "sx == '1'") else 16
                slots.append(Slot("Fraction", f"({self.wire('imm4', 'i')},{width})"))
            return slots
        if self.group in ("movfpsr", "fp_msr"):
            assert self.fields["reg"] == (16, 4) and self.fields["Rt"] == (12, 4)
            if self.mnemonic == "VMRS":
                return [
                    Slot("FlagsOrReg"),
                    Slot("System", f"({self.wire('reg')},SysReg::FP)"),
                ]
            return [
                Slot("System", f"({self.wire('reg')},SysReg::FP)"),
                Slot("Reg", f"({self.wire('Rt')})"),
            ]
        if self.group in CP_MEMORY:
            assert self.value >> 8 & 255 == 0x5E and self.mask >> 8 & 255 == 255
            if self.address_form == "unindexed":
                base = (
                    Slot("Address")
                    if self.literal()
                    else Slot(
                        "Memory",
                        "(AddressForm::Immediate(&[],0,Direction::Add),Writeback::None)",
                    )
                )
                return [base, Slot("Imm", f"({self.wire('imm8')},0)")]
            if self.literal():
                return [Slot("Address")]
            return [Slot("Memory", f"({self.address()},Writeback::{self.writeback()})")]
        if self.group in COPROCESSOR:
            pair = "Rt2" in self.fields
            regs = [
                Slot("FlagsOrReg")
                if "SysRegReadCanWriteAPSR" in self.operation
                else Slot("Reg", f"({self.wire('Rt')})")
            ]
            if pair:
                regs.append(Slot("Reg", f"({self.wire('Rt2')})"))
            assert self.fields["Rt"] == (12, 4) and self.fields["L"] == (20, 1)
            target = Slot(
                "System",
                f"(CP_FIELDS[{int(pair)}],SysReg::{'PAIR' if pair else 'SINGLE'})",
            )
            return [*regs, target] if self.value & (1 << 20) else [target, *regs]
        if "<spec_reg>" in self.template or "<banked_reg>" in self.template:
            read = self.mnemonic == "MRS"
            if "<banked_reg>" in self.template:
                target = Slot("Banked", f"({self.wire('R', 'M', 'M1')})")
            else:
                mask = "None" if read else f"Some({self.fields['mask'][0]})"
                target = Slot("Psr", f"({self.fields['R'][0]},{mask})")
            if read:
                return [Slot("Reg", f"({self.wire('Rd')})"), target]
            source = (
                Slot("Modified")
                if "imm12" in self.fields
                else Slot("Reg", f"({self.wire('Rn')})")
            )
            return [target, source]
        if self.group in MULTIPLE:
            assert self.fields["W"] == (21, 1) and self.fields["Rn"] == (16, 4)
            if "SP{!}" in self.template:
                return [
                    Slot("Base", "(Base::Stack)"),
                    Slot("Imm", f"({self.wire('mode')},0)"),
                ]
            base = Slot("Base", "(Base::Register)")
            if self.template.endswith("^"):
                if "<registers_with_pc>" in self.template:
                    assert self.value & 1 << 15
                    return [base, Slot("ExceptionReturn")]
                assert self.should == 1 << 21
                return [
                    Slot("Reg", f"({self.wire('Rn')})"),
                    Slot("UserList", f"({self.wire('register_list')})"),
                ]
            if "<registers>" in self.template:
                return [base, Slot("Registers", f"({0xFFFF & ~self.should:#x})")]
            assert self.template.endswith("<Rn>{!}")
            return [base]
        if self.group in EXCLUSIVE | TRANSFERS:
            slots = [
                Slot("Reg", f"({self.wire(k)})")
                for k in re.findall(r"<(R\w+)>", self.template.partition("[")[0])
                if k != "Rt2" or self.binding() != "Pair"
            ]
            if self.literal():
                return [*slots, Slot("Address")]
            return [
                *slots,
                Slot("Memory", f"({self.address()},Writeback::{self.writeback()})"),
            ]
        if self.group == "tblbr":
            assert self.fields["Rn"] == (16, 4) and self.fields["Rm"] == (0, 4)
            return [
                Slot(
                    "Memory",
                    f"(AddressForm::Register(IndexShift::Fixed({int('LSL #1' in self.template)}),Direction::Add),Writeback::None)",
                )
            ]
        if self.group in SHIFTED | REGISTERS:
            return self.registers()
        if self.group in IMMEDIATES:
            return self.data()
        match self.group:
            case "barriers" | "system":
                if "<option>" in self.template:
                    assert self.fields["option"] == (0, 4)
                    return [Slot("Barrier", f"({str(self.mnemonic == 'ISB').lower()})")]
                return []
            case "hints" | "movsr_hint_imm" | "dcps":
                return (
                    [Slot("Imm", f"({self.wire('option')},0)")]
                    if "<option>" in self.template
                    else []
                )
            case "eret":
                if "PC, LR" in self.template:
                    return [
                        Slot("Fixed", "(Register::PC)"),
                        Slot("Reg", f"({self.wire('Rn')})"),
                        Slot("Imm", f"({self.wire('imm8')},0)"),
                    ]
                return []
            case "it16":
                return [Slot("It")]
            case "pushpop16":
                extra = 15 if "P" in self.fields else 14
                return [Slot("StackList", f"({extra})")]
            case "ldstm16":
                assert self.fields["Rn"] == (8, 3)
                base = (
                    "Always"
                    if "wback : boolean = TRUE" in self.decode
                    else "UnlessListed"
                )
                return [Slot("Base", f"(Base::{base})"), Slot("Registers", "(255)")]
            case "ldst16_sp" | "ldst16_reg" | "ldst16_imm" | "ldsth16_imm":
                if "Rm" in self.fields:
                    offset = "AddressForm::Indexed"
                elif "Rn" not in self.fields:
                    offset = "AddressForm::Stack"
                else:
                    suffix = re.search(r"imm5::'(0+)'", self.decode)
                    offset = f"AddressForm::Scaled({len(suffix[1]) if suffix else 0})"
                return [
                    Slot("Reg", f"({self.wire('Rt')})"),
                    Slot("Memory", f"({offset},Writeback::None)"),
                ]
            case "setpan" | "setpan16" | "hlt16":
                key = next(k for k in self.fields if k.startswith("imm"))
                return [Slot("Imm", f"({self.wire(key)},0)")]
            case "cps" | "cps16":
                if "<endian_specifier>" in self.template:
                    return [Slot("Endian", f"({self.fields['E'][0]})")]
                slots = []
                if "<iflags>" in self.template:
                    slots.append(Slot("Interrupts", f"({self.fields['F'][0]})"))
                if "<mode>" in self.template:
                    slots.append(Slot("Imm", f"({self.wire('mode')},0)"))
                return slots
            case (
                "dpint16_2l"
                | "addsub16_2h"
                | "addsub16_3l"
                | "shift16_imm"
                | "ext16"
                | "rev16"
            ):
                return self.registers()
            case "b_imm" | "b" | "b16" | "bcond" | "bcond16" | "bl" | "blx" | "cbznz16":
                slots = (
                    [Slot("Reg", f"({self.wire('Rn')})")] if "Rn" in self.fields else []
                )
                return [*slots, Slot("Address")]
            case "bx16" | "bx_reg" | "blx_reg" | "bxj_reg" | "bx_jaz":
                return [Slot("Reg", f"({self.wire('Rm')})")]
            case "hints16":
                return []
            case "bkpt16" | "except16" | "except" | "svc" | "udf":
                fields = [
                    k
                    for k, (pos, _) in self.fields.items()
                    if k.startswith("imm") and not (self.should >> pos & 1)
                ]
                return [Slot("Imm", f"({self.wire(*fields)},0)")]
            case _:
                raise ValueError(self.name)

    def relative(self) -> str:
        if self.literal():
            align = "AlignDownSize(PC32(),4)" in self.operation
            assert align or self.encoding == "Arm"
            if self.address_form == "unindexed" or "reglist>" in self.template:
                return f"Relative{{wire:&[],shift:0,kind:OffsetKind::Add,invert:0,align:{str(align).lower()}}}"
            assert "add : boolean = (U == '1')" in self.decode
            keys = [k for k in self.fields if k.startswith("imm")]
            shift = self.offset_shift()
            return f"Relative{{wire:{self.wire(*keys)},shift:{shift},kind:OffsetKind::Literal({self.fields['U'][0]}),invert:0,align:{str(align).lower()}}}"
        if self.group in IMMEDIATES:
            direction = "Sub" if "add : boolean = FALSE" in self.decode else "Add"
            if self.encoding == "Arm":
                direction += "Rotated"
                keys = ["imm12"]
            elif self.encoding == "Narrow":
                keys = ["imm8"]
            else:
                keys = ["i", "imm3", "imm8"]
            return f"Relative{{wire:{self.wire(*keys)},shift:{2 if self.encoding == 'Narrow' else 0},kind:OffsetKind::{direction},invert:0,align:true}}"
        match = re.search(r"(Sign|Zero)Extend\{\}\(([\w:]+)::'(0+)'\)", self.decode)
        assert match, self.name
        signed, bits, zeros = match.groups()
        keys = bits.split("::")
        invert = 0
        for i, key in enumerate(keys):
            if eq := re.search(rf"{key} : bit = NOT\((\w+) XOR S\)", self.decode):
                keys[i] = eq[1]
                invert |= 1 << self.fields[eq[1]][0]
        align = "targetInstrSet : InstrSet = InstrSet_A32" in self.decode
        kind = "Signed" if signed == "Sign" else "Unsigned"
        return f"Relative{{wire:{self.wire(*keys)},shift:{len(zeros)},kind:OffsetKind::{kind},invert:{invert},align:{str(align).lower()}}}"

    def transform(self) -> tuple[str, str | None]:
        # Identification already matched every fixed bit. Only the variable fields need work.
        steps = []
        if self.should:
            assert not self.default & ~self.should
            default = f" | {self.default:#x}" if self.default else ""
            steps.append(f"inst.fields=word & !{self.should:#x}{default};")
        if self.copied():
            steps.append("inst.fields=inst.code.canonical(word);")
        if (sign := self.zero_sign()) != "0":
            steps.append(f"inst.fields |= {sign};")
        if Slot("Address") in self.slots():
            return "".join(steps), self.relative()
        if expansion := self.expansion():
            steps.append(f"{expansion}.normalize(inst);")
        return "".join(steps), None

    def predicate(self) -> str:
        if "ConditionPassed()" not in self.operation:
            return "Always"
        if "cond" in self.fields and self.encoding == "Arm" and self.mask >> 28 == 15:
            return "Always"
        if "cond" in self.fields:
            return f"Field({self.fields['cond'][0]})"
        return "It" if self.encoding != "Arm" else "Always"

    def checks(self, execution: bool) -> list[str]:
        # An IT restriction can be one alternative of a writeback constraint.
        checks = []
        for expr in re.findall(
            r"if ([^;]+?) then UnpredictableProcedure\(\)", self.decode
        ):
            terms = expr.split(" || ") if "InITBlock()" in expr else [expr]
            for term in terms:
                if ("InITBlock()" in term or "cond != '1110'" in term) == execution:
                    checks.append(term)
        return checks

    def execution_constraint(self) -> str:
        checks = self.checks(True)
        if not checks:
            return ""
        (test,) = checks
        assert self.encoding == "Arm" or "InITBlock()" in test
        if self.group in VECTOR | FP_MEMORY:
            return vector.constraints(self, checks)
        if test == "cond != '1110'":
            return "inst.fields >> 28 != 14"
        if test == "InITBlock()":
            return "inst.slot != ItSlot::Outside"
        if test == "op == '00' && imm5 == '00000' && InITBlock()":
            return "inst.fields & 0x1fc0 == 0 && inst.slot != ItSlot::Outside"
        inside = "matches!(inst.slot, ItSlot::Inside(_))"
        if test == "InITBlock() && !LastInITBlock()":
            return inside
        assert test.endswith(
            " && InITBlock() && !LastInITBlock()"
            + (")" if test.startswith("(") else "")
        )
        field = test.removeprefix("(").split(" && ")[0]
        if field == "registers[15] == '1'":
            bit = 8 if self.encoding == "Narrow" else 15
            return f"inst.fields & (1 << {bit}) != 0 && {inside}"
        if field == "d == 15":
            return f"inst.fields & 0x87 == 0x87 && {inside}"
        assert field == "t == 15"
        return f"{self.register_value('t')} == 15 && {inside}"

    def constraints(self) -> str:
        rd = (
            "inst.fields & 0xf000 == 0xf000"
            if self.encoding == "Arm"
            else "inst.fields & 0xf00 == 0xf00"
        )
        rn = "inst.fields & 0xf0000 == 0xf0000"
        rules = {
            "d == 15": rd,
            "n == 15": rn,
            "d == 15 || n == 15": f"{rd} || {rn}",
            "d == 15 && !setflags": "false" if self.setflags() else rd,
            "(d == 15 && !setflags) || n == 15": rn
            if self.setflags()
            else f"{rd} || {rn}",
            "BitCount(registers) < 1": "inst.fields & 255 == 0"
            if self.group == "ldstm16"
            else "inst.fields & 511 == 0",
            "n == 15 && m == 15": "inst.fields & 255 == 255",
            "n < 8 && m < 8": "inst.fields & 0xc0 == 0",
            "n == 15 || m == 15": "inst.fields & 0x87 == 0x87 || inst.fields & 0x78 == 0x78",
            "firstcond == '1111' || (firstcond == '1110' && BitCount(mask) != 1)": "!ItState(inst.fields as u8).valid()",
            "m == 15": "inst.fields & 15 == 15"
            if self.encoding == "Arm"
            else "(inst.fields >> 3) & 15 == 15",
        }
        checks = self.checks(False)
        if self.structure:
            assert checks and checks[0].startswith("n == 15")
            return rn + " || inst.list().registers().is_none()"
        if self.group in TABLE:
            assert checks == ["n+length > 32"]
            return "inst.list().registers().is_none()"
        if self.group in FP_MEMORY and "reglist>" in self.template:
            assert self.fields["W"] == (21, 1)
            tests = [
                "inst.list().count == 0",
                f"inst.list().exceeds({effects.list_limit(self)})",
            ]
            if not self.literal():
                tests.append(rn)
            return " || ".join(tests)
        if self.group in VECTOR | FP_MEMORY:
            return vector.constraints(self, checks)
        if self.group in CP_MEMORY:
            if self.literal():
                return (
                    "true"
                    if self.encoding == "Wide" and self.address_form == "unindexed"
                    else ""
                )
            if self.writeback() != "None" or self.encoding == "Wide":
                return rn
            return ""
        if self.group in ("cps", "cps16"):
            tests = []
            if "<iflags>" in self.template:
                assert "A::I::F == '000'" in self.decode
                tests.append(f"inst.fields & {7 << self.fields['F'][0]:#x} == 0")
            return " || ".join(tests)
        if self.group in CONTROL:
            if self.group in ("movfpsr", "fp_msr"):
                write = self.mnemonic == "VMSR"
                rt = "inst.fields & 0xf000 == 0xf000"
                if not write:
                    assert "t == 15 && reg != '0001'" in self.decode
                    rt += " && inst.fields >> 16 & 15 != 1"
                return f"FP_ACCESS[{int(write)}] & (1 << (inst.fields >> 16 & 15)) == 0 || {rt}"
            if "mask" in self.fields:
                rules["mask == '0000'"] = (
                    f"inst.fields >> {self.fields['mask'][0]} & 15 == 0"
                )
            if "Rm" in self.fields:
                rules["m == 15"] = f"{self.register_value('m')} == 15"
            if "Rn" in self.fields:
                rules["n != 14"] = f"{self.register_value('n')} != 14"
                rules["n == 15"] = f"{self.register_value('n')} == 15"
            tests = [rules[q] for q in checks if rules[q] != "false"]
            if "<banked_reg>" in self.template:
                wire = self.wire("R", "M", "M1")
                tests.append(
                    f"BankedReg(operand::read({wire},inst.fields) as u8).name().is_none()"
                )
            return " || ".join(tests)
        if self.group in MULTIPLE:
            rules.update(
                {
                    "BitCount(registers) < 1": "inst.fields as u16 == 0",
                    "BitCount(registers) < 2": "(inst.fields as u16).count_ones() < 2",
                    "(P == '1' && M == '1')": "inst.fields & 0xc000 == 0xc000",
                    "wback && registers[n] == '1'": "inst.writeback_listed()",
                    "registers[13] == '1'": "inst.fields & (1 << 13) != 0",
                    "registers[15] == '1'": "inst.fields & (1 << 15) != 0",
                }
            )
            return " || ".join(rules[part] for q in checks for part in q.split(" || "))
        if self.group in SHIFTED | REGISTERS | EXCLUSIVE | TRANSFERS | COPROCESSOR | {
            "tblbr"
        }:
            tests = []
            if "SysRegReadCanWriteAPSR" in self.operation:
                tests.append(
                    "inst.fields & 0xf000 == 0xf000 && !generated::apsr_source(inst.fields)"
                )
            for q in checks:
                if self.group in TRANSFERS:
                    if q in ("wback", "W == '1'"):
                        assert self.literal()
                        continue
                    if q == "P == '0' && W == '1'":
                        assert self.value & 0x1200000 != 0x200000
                        continue
                    if q.startswith("wback && ("):
                        if self.writeback() == "None":
                            continue
                        q = q.removeprefix("wback && ")
                if q in ("msbit < lsbit", "msbit > 31"):
                    assert "#<width>" in self.template
                    tests.append(
                        "matches!(inst.operands().next_back(),Some(Operand::Bits(b)) if !b.valid())"
                    )
                    continue
                if q == "size == 64":
                    pos, width = self.fields["sz"]
                    assert width == 2 and (self.value >> pos) & 3 != 3
                    continue
                for part in q.split(" || "):
                    expr = part.strip("()")
                    if self.group in TRANSFERS:
                        if expr.endswith(" && is_pldw"):
                            if self.value >> self.fields["R"][0] & 1:
                                continue
                            expr = expr.removesuffix(" && is_pldw")
                        if expr == "wback":
                            assert self.literal()
                            continue
                        if expr.startswith("wback && ") or expr.endswith(
                            " && W == '1'"
                        ):
                            if self.writeback() == "None":
                                continue
                            expr = expr.removeprefix("wback && ").removesuffix(
                                " && W == '1'"
                            )
                    if expr == "m != n":
                        assert self.copied()
                        continue
                    if expr.endswith(" && !setflags") and self.setflags():
                        continue
                    if expr == "Rt[0] == '1'":
                        tests.append(
                            f"inst.fields & {1 << self.fields['Rt'][0]:#x} != 0"
                        )
                        continue
                    match = re.fullmatch(r"(\w+) == (\w+)(?: && !setflags)?", expr)
                    assert match, expr
                    left, right = match.groups()
                    tests.append(
                        f"{self.register_value(left)} == {self.register_value(right)}"
                    )
            return " || ".join(tests)
        return " || ".join(rules[q] for q in checks)

    def register_value(self, key: str) -> str:
        if key.isdecimal():
            return key
        if key == "t2" and "Rt2" not in self.fields:
            assert self.binding() == "Pair"
            return f"({self.register_value('t')}) + 1"
        pos, width = self.fields["R" + key]
        assert width == 4
        return f"inst.fields >> {pos} & 15" if pos else "inst.fields & 15"

    def copied(self) -> bool:
        if "m != n ||" not in self.decode:
            return False
        assert self.fields["Rm"] == (0, 4) and self.fields["Rn"] == (16, 4)
        return True


def forms(source: Path):
    for isa in ("a32", "t32"):
        index = ET.parse(source / f"{isa}_encindex.xml")
        for section in index.findall("iclass_sect"):
            group = section.attrib["id"]
            layout = section.find("regdiagram")
            assert layout is not None
            index_fields = (
                diagram(layout.findall("box"))[2]
                if group
                in SHIFTED
                | MODIFIED
                | REGISTERS
                | TRANSFERS
                | STRUCTURE
                | {"addsub16_2h", "eret", "movsr_hint_imm"}
                else {}
            )
            selected: set[str] = set()
            for row in section.findall("instructiontable/tbody/tr[@iformfile]"):
                file = row.attrib["iformfile"]
                name = row.attrib["encname"]
                # The encoding index can list multiple subranges of one immediate field.
                if name in selected:
                    continue
                selected.add(name)
                root = ET.parse(source / file)
                cls = root.find(f"classes/iclass/encoding[@name='{name}']/..")
                assert cls is not None
                entry = cls.find(f"encoding[@name='{name}']")
                layout = cls.find("regdiagram")
                assert entry is not None and layout is not None
                templates = entry.findall("asmtemplate")
                assert templates
                spellings = [" ".join("".join(t.itertext()).split()) for t in templates]
                text = spellings[0]
                boxes = layout.findall("box") + entry.findall("box")
                mask, value, fields, (should, default) = diagram(boxes)
                encoding = {"16": "Narrow", "16x2": "Wide", "32": "Arm"}[
                    layout.attrib["form"]
                ]
                excluded = []
                for box in boxes:
                    if q := box.get("constraint"):
                        assert q.startswith("!= ")
                        excluded.append(pattern(q[3:], fields[box.attrib["name"]][0]))
                if index_fields:
                    for header, cell in zip(
                        section.findall(".//th[@class='bitfields']"),
                        row.findall("td[@class='bitfield']"),
                        strict=True,
                    ):
                        if cell.text and cell.text.startswith("!= "):
                            assert header.text
                            key = split_pattern(
                                cell.text[3:], header.text, index_fields
                            )
                            if key not in excluded:
                                excluded.append(key)
                body = cls.find("ps_section")
                op = root.find("ps_section/ps[@secttype='Operation']/pstext")
                assert body is not None and op is not None
                decode = " ".join("".join(body.itertext()).split())
                if group == "cps" and "imod[1]" in decode:
                    # Inactive CPS fields must be zero and have no assembly operand.
                    assert [fields[k][0] for k in "AIF"] == list(
                        range(fields["A"][0], fields["F"][0] - 1, -1)
                    )
                    if "<iflags>" not in text:
                        should |= 7 << fields["F"][0]
                    if "<mode>" not in text:
                        should |= 31 << fields["mode"][0]
                if (
                    group in TRANSFERS
                    and "<label>" in text
                    and "P" in fields
                    and "W" in fields
                ):
                    # Literal loads have no base register to write back.
                    p, w = (1 << fields[k][0] for k in ("P", "W"))
                    if "if P == '0' && W == '0' then See" in decode:
                        excluded.append((p | w, 0))
                    should |= p | w
                    default |= p
                if "if H == '1' then Undefined()" in decode:
                    mask |= 1 << fields["H"][0]
                if (
                    "if cond != '1110' then UnpredictableProcedure()" in decode
                    and "ConditionPassed()" not in "".join(op.itertext())
                ):
                    should |= 15 << 28
                    default |= 14 << 28
                mnemonic = re.match(r"\w+", text)
                assert mnemonic
                address = entry.find('docvars/docvar[@key="address-form"]')
                variants = entry.findall("arch_variants/arch_variant") or cls.findall(
                    "arch_variants/arch_variant"
                )
                assert len(variants) <= 1
                form = Form(
                    name.upper(),
                    mnemonic[0],
                    encoding,
                    mask,
                    value,
                    excluded,
                    should,
                    default,
                    fields,
                    decode,
                    "".join(op.itertext()),
                    group,
                    text,
                    any("{<Rd>, }" in t or "{, <Rm>}" in t for t in spellings),
                    all(".W" in t for t in spellings),
                    address.get("value") if address is not None else None,
                    variants[0].get("feature") if variants else None,
                )
                if group in CP_MEMORY:
                    yield from coprocessor_memory(form)
                    continue
                if group in TABLE:
                    assert ".8" in text
                    yield replace(form, mnemonic=form.mnemonic + "_8")
                    continue
                if group in STRUCTURE:
                    for variant in vector.project(form, root.getroot()):
                        yield structure.project(variant)
                    continue
                if group in FP_MEMORY:
                    if "reglist>" in text:
                        if form.encoding == "Arm" and "<Rn>{!}" in text:
                            pc = 15 << fields["Rn"][0]
                            both = pc | 1 << fields["W"][0]
                            yield replace(
                                form,
                                name=form.name.replace("_", "_L_", 1),
                                mask=mask | both,
                                value=value | pc,
                            )
                            form = replace(form, excluded=[*form.excluded, (both, pc)])
                        yield form
                        continue
                    if ".16" in text:
                        form.mnemonic += "_16"
                    if (
                        form.encoding == "Arm"
                        and "Rn" in fields
                        and not form.literal()
                        and form.value >> 20 & 1 == 0
                    ):
                        yield from store_bases(form)
                    else:
                        yield form
                    continue
                if group in VECTOR:
                    yield from vector.project(form, root.getroot())
                    continue
                if group in MULTIPLE and "<amode>" in text:
                    # The ordinary transfers name each P:U combination in the same index.
                    assert fields["P"] == (24, 1) and fields["U"] == (23, 1)
                    for variant in section.findall(
                        "instructiontable/tbody/tr[@iformfile]"
                    ):
                        p_bit, u_bit, op_bit, load, _ = variant.findall(
                            'td[@class="bitfield"]'
                        )
                        if op_bit.text != "0" or load.text != str(value >> 20 & 1):
                            continue
                        label = variant.find('td[@class="iformname"]')
                        assert label is not None and p_bit.text and u_bit.text
                        op = label.attrib["iformid"]
                        yield replace(
                            form,
                            name=op + form.name[len(form.mnemonic) :],
                            mnemonic=op,
                            mask=mask | (3 << 23),
                            value=value | int(p_bit.text + u_bit.text, 2) << 23,
                        )
                    continue
                if group in TRANSFERS and "<Rn>" in text:
                    for literal in spellings:
                        if "<label>" in literal:
                            assert fields["Rn"] == (16, 4)
                            pc = 15 << 16
                            yield replace(
                                form,
                                name=name.upper().replace("_I_", "_L_"),
                                mask=mask | pc,
                                value=value | pc,
                                template=literal,
                                excluded=excluded.copy(),
                            )
                            excluded.append((pc, pc))
                yield form


def coprocessor_memory(form: Form):
    p, u, w = (1 << form.fields[k][0] for k in "PUW")
    pc = 15 << form.fields["Rn"][0]
    if form.literal():
        # P:U:W = 010 addresses PC directly. The option occupies all eight low bits.
        yield replace(form, mask=form.mask | p | w, value=form.value | p)
        yield replace(
            form,
            name=form.name + "_UNIND",
            mask=form.mask | p | u | w,
            value=form.value | u,
            address_form="unindexed",
        )
        return
    if form.writeback() != "None":
        # PC with writeback is constrained for both loads and stores.
        yield replace(
            form, excluded=[entry for entry in form.excluded if entry != (pc, pc)]
        )
        return
    if form.mnemonic == "STC" and form.encoding == "Arm":
        yield from store_bases(form)
    else:
        yield form


def store_bases(form: Form):
    pc = 15 << form.fields["Rn"][0]
    yield replace(
        form,
        name=form.name.replace("_", "_L_", 1),
        mask=form.mask | pc,
        value=form.value | pc,
    )
    yield replace(form, excluded=[*form.excluded, (pc, pc)])


def selectors(source: Path, ty: str, pages: tuple[str, str]) -> list[str]:
    options: dict[int, str] = {}
    for page in pages:
        table = ET.parse(source / f"{page}.xml")
        values = {}
        for row in table.findall('.//table[@class="valuetable"]//tbody/row'):
            name = row.findtext('entry[@class="symbol"]')
            if name and name not in ("RESERVED", "UNPREDICTABLE"):
                bits = "".join(
                    x.text or "" for x in row.findall('entry[@class="bitfield"]')
                )
                values[int(bits, 2)] = name.upper()
        assert not options or options == values
        options = values
    assert options
    lines = [f"impl {ty} {{"]
    if ty == "BankedReg":
        lines.append(
            f"pub(super) const ALLOCATED:u64={sum(1 << b for b in options):#x};"
        )
    lines.extend(
        f"pub const {name}:Self=Self({bits});" for bits, name in options.items()
    )
    lines.append(
        names.lookup(list(options.values()), f"Self({list(options)}[i as usize])")
    )
    lines.append("pub fn name(self)->Option<&'static str> {match self.0 {")
    lines.extend(f'{bits}=>Some("{name.lower()}"),' for bits, name in options.items())
    lines.append("_ => None }}}")
    return lines


def list_syntax(rows: list[Form]) -> list[str]:
    # A single register in braces can also be a Rust variable. Resolve its
    # position during macro expansion, before Rust tries to resolve the name.
    positions: dict[int, set[str]] = {0: {"VPUSH", "VPOP"}, 1: set()}
    structures = set()
    for form in rows:
        for i, slot in enumerate(form.slots()):
            if slot.kind == "Structure":
                structures.add(form.mnemonic)
            if slot.kind in {"Registers", "StackList", "Vectors", "Structure"}:
                positions[i].add(form.mnemonic)
    lines = ["#[doc(hidden)] #[macro_export] macro_rules! __aarch32_braces {"]
    for i, mnemonics in positions.items():
        stems = {name.split("_")[0] for name in mnemonics}
        conditions = [
            "",
            *"eq ne cs hs cc lo mi pl vs vc hi ls ge lt gt le al nv".split(),
        ]
        names = [n + c for n in sorted(stems) for c in conditions]
        choices = "".join(f"$({op})?" for n in names for op in (n.lower(), n.upper()))
        prefix = "[]" if i == 0 else "[$first:tt]"
        lines.append(
            f"({prefix} ({choices}) $request:expr, $args:tt)=>{{$crate::aarch32!(@list $args)}};"
        )
    lines.append(
        "($pos:tt $op:tt $request:expr, $args:tt)=>{$crate::aarch32!(@value $request, $pos $args)};}"
    )
    lines.append(
        "#[doc(hidden)] impl Mnemonic {pub const fn list_at(self,index:usize)->bool {matches!((self,index),"
    )
    lines.append(
        "|".join(
            "(" + "|".join("Self::" + key for key in sorted(group)) + f",{i})"
            for i, group in positions.items()
        )
    )
    lines.append(")}}")
    lines.append(
        "impl Mnemonic {pub(super) const fn structure(self)->bool {matches!(self,"
        + "|".join("Self::" + key for key in sorted(structures))
        + ")}}"
    )
    return lines


def identify(rows: list[Form], held: int = 0) -> list[str]:
    # Dispatch on shared opcode bits before testing exclusions local to a form.
    common = 0xFFFF_FFFF
    for f in rows:
        common &= f.mask
    field = common & ~held
    groups = defaultdict(list)
    for f in rows:
        groups[f.value & field].append(f)
    if 1 < len(groups) < len(rows):
        lines = [f"match word & {field:#x} {{"]
        for bits, group in groups.items():
            lines.append(f"{bits:#x} => {{")
            lines.extend(identify(group, common))
            lines.append("}")
        return [*lines, "_ => None }"]

    lines = []
    guards = defaultdict(list)
    for f in rows:
        guards[tuple(f.excluded)].append(f)
    for excluded, group in guards.items():
        test = [f"word & {mask:#x} != {value:#x}" for mask, value in excluded]
        if len(group) == 1:
            f = group[0]
            if mask := f.mask & ~held:
                test.insert(0, f"word & {mask:#x} == {f.value & mask:#x}")
            target = f"Some(Code::{f.name})"
            if not test:
                return [*lines, target]
            lines.append(f"if {' && '.join(test)} {{return {target};}}")
            continue
        if test:
            lines.append(f"if {' && '.join(test)} {{")
        matches = defaultdict(list)
        for f in group:
            matches[f.mask & ~held].append((f.value & ~held, f"Some(Code::{f.name})"))
        lines.extend(node_dispatch(matches, []))
        if test:
            lines.append("}")
    return [*lines, "None"]


def layouts(rows: list[Form]) -> list[str]:
    slots = {}
    offsets = {}
    fields = []
    layouts = []
    for f in rows:
        shape = tuple(f.slots())
        if shape not in offsets:
            offsets[shape] = len(fields)
            fields.extend(slots.setdefault(s, len(slots)) for s in shape)
        layouts.append(f"Layout::new({offsets[shape]},{len(shape)},Alias::{f.alias()})")
    return [
        "use super::operand::{Alias,Field,Layout};",
        f"pub(super) static SLOTS:[Slot;{len(slots)}]=[{','.join(map(str, slots))}];",
        f"pub(super) static FIELDS:[Field;{len(fields)}]=["
        + ",".join(f"Field({i})" for i in fields)
        + "];",
        f"pub(super) static LAYOUTS:[Layout;{len(rows)}]=[{','.join(layouts)}];",
        f"pub(super) static READERS:[fn(&Instruction)->Operand;{len(slots)}]=["
        + ",".join(f"Field::extract::<{i}>" for i in range(len(slots)))
        + "];",
    ]


def register_plans(rows: list[Form]) -> list[str]:
    masks: dict[tuple[int, ...], int] = {}
    plans = {}
    index = []
    for f in rows:
        rule = effects.register_rule(f, f.group in FP_MEMORY, masks)
        control = effects.fp_control(f)
        scalar = str(effects.scalar_only(f)).lower()
        plan = f"effects::Plan{{rule:effects::Rule::{rule},control:{control},scalar:{scalar}}}"
        index.append(plans.setdefault(plan, len(plans)))
    return [
        f"pub(super) static INTEGER_READS:[&[u32];{len(masks)}]=[",
        *("&[" + ",".join(f"{n:#x}" for n in reads) + "]," for reads in masks),
        "];",
        "impl Code {",
        "pub(super) fn register_plan(self)->&'static effects::Plan{",
        f"static INDEX:[u16;{len(index)}]={index};",
        f"static PLANS:[effects::Plan;{len(plans)}]=[{','.join(plans)}];",
        "&PLANS[INDEX[self.0 as usize] as usize]}",
        "pub(super) fn register_rule(self)->effects::Rule{self.register_plan().rule}",
        "}",
    ]


def candidates(rows: list[Form], mnemonics: list[str]) -> list[str]:
    groups: defaultdict[tuple[str, bool], list[Form]] = defaultdict(list)
    for f in rows:
        for name in dict.fromkeys((f.mnemonic, f.spelling())):
            groups[name, f.encoding != "Arm"].append(f)

    aliases = []
    starts = [0]
    codes = []
    for name in mnemonics:
        if (name, False) not in groups and (name, True) not in groups:
            aliases.append(f"Self::{name}")
        for thumb in (False, True):
            forms = groups[name, thumb]
            forms.sort(key=lambda f: (f.encoding == "Wide", f.group.endswith("_nimm")))
            codes.extend(f"Code::{f.name}" for f in forms)
            starts.append(len(codes))
    return [
        "pub(super) fn alias_only(self)->bool{matches!(self,"
        + "|".join(aliases)
        + ")}",
        "pub(super) fn candidates(self,isa:Isa)->&'static [Code]{",
        f"static STARTS:[u16;{len(starts)}]={starts};",
        f"static CODES:[Code;{len(codes)}]=[{','.join(codes)}];",
        "let i=self.0 as usize*2+isa as usize;",
        "&CODES[STARTS[i] as usize..STARTS[i+1] as usize]}",
    ]


def generate(source: Path, registers: Path, output: Path) -> None:
    rows = list(forms(source))
    lines = ["use super::*;"]
    lines.extend(list_syntax(rows))
    vregs = [
        f"{kind}{i}" for kind, n in (("S", 32), ("D", 32), ("Q", 16)) for i in range(n)
    ]
    lines.append("impl VReg {")
    lines.extend(f"pub const {n}:Self=Self({i});" for i, n in enumerate(vregs))
    lines.append(
        f"pub fn all()->impl ExactSizeIterator<Item=Self>{{(0..{len(vregs)}).map(Self)}}"
    )
    lines.append(names.lookup(vregs, "Self(i as u8)"))
    lines.append(
        "pub const fn name(self)->&'static str {Self::spelling_at(self.0 as usize)} }"
    )
    lines.extend(system.generate(source, registers, rows))
    wires = []
    for pair in (False, True):
        (wire,) = {
            f.wire("cp15", *system.fields(pair)[1:])
            for f in rows
            if f.group in COPROCESSOR and ("Rt2" in f.fields) == pair
        }
        wires.append(wire)
    lines.append(f"pub(super) const CP_FIELDS:[operand::Wire;2]=[{','.join(wires)}];")
    lines.extend(layouts(rows))
    lines.extend(selectors(source, "Barrier", ("dmb", "dsb")))
    lines.extend(selectors(source, "BankedReg", ("mrs_br", "msr_br")))
    lines.append("impl Psr {")
    for mask in range(1, 16):
        letters = "".join(c for i, c in enumerate("FSXC") if mask & (8 >> i))
        for reg in ("CPSR", "SPSR"):
            lines.append(f"pub const {reg}_{letters}:Self=Self::{reg}.fields({mask});")
    lines.append("}")
    codes = [f.name for f in rows]
    reversed_ops = vector.comparisons(source, rows)
    complements = vector.complements(source)
    mnemonics = sorted(
        {n for f in rows for n in (f.mnemonic, f.spelling())}
        | reversed_ops.keys()
        | complements.keys()
        | {"VEXT_16", "VEXT_32", "VEXT_64"}
        | {"VPUSH", "VPOP"}
    )
    mnemonics.extend(
        n + s for n in ("LSL", "LSR", "ASR", "ROR", "RRX") for s in ("", "S")
    )
    for ty, labels in (("Code", codes), ("Mnemonic", mnemonics)):
        lines.append(f"impl {ty}{{")
        if ty == "Mnemonic":
            lines.append(f"pub(super) const MAX_NAME:usize={max(map(len, labels))};")
        lines.extend(f"pub const {n}: Self = Self({i});" for i, n in enumerate(labels))
        lines.append(
            f"pub fn all() -> impl ExactSizeIterator<Item=Self> {{ (0..{len(labels)}).map(Self) }}"
        )
        spellings = (
            [n.replace("_", ".") for n in labels] if ty == "Mnemonic" else labels
        )
        lines.append(names.lookup(spellings, "Self(i)", uppercase=ty == "Code"))
        lines.append(
            "pub const fn name(self)->&'static str {Self::spelling_at(self.0 as usize)} }"
        )
    flags = [effects.flags(f) for f in rows]
    constraints = [f.execution_constraint() or "false" for f in rows]
    steps = [f.transform() for f in rows]
    # Transform zero leaves the word intact. The next IDs also index the PC-relative rules.
    transforms: dict[tuple[str, str | None], int] = {("", None): 0}
    for step in steps:
        if step[1] is not None:
            transforms.setdefault(step, len(transforms))
    relatives = [rule for _, rule in transforms if rule is not None]
    lines.append(
        f"static RELATIVES:[Relative;{len(relatives)}]=[{','.join(relatives)}];"
    )
    lines.append(f"pub(super) static FORMS: [Form;{len(rows)}] = [")
    for f, rule, constraint, step in zip(rows, flags, constraints, steps, strict=True):
        transform = transforms.setdefault(step, len(transforms))
        lines.append(
            f"Form{{encoding:Encoding::{f.encoding},transform:{transform},value:{f.value | f.default:#x},mnemonic:Mnemonic::{f.mnemonic},predicate:Predicate::{f.predicate()},"
            f"has_flags:{str(rule != 'FlagEffects::default()').lower()},constrained_condition:{str(constraint != 'false').lower()}}},"
        )
    lines.append("];")
    lines.append(
        "pub(super) fn transform(inst:&mut Instruction,pc:u32,id:u8){let word=inst.fields;match id{"
    )
    for (body, relative), i in transforms.items():
        if relative is not None:
            body += (
                f"(inst.fields,inst.target)=RELATIVES[{i - 1}].extract(inst.fields,pc);"
            )
        if body:
            lines.append(f"{i}=>{{{body}}},")
    lines.append("_=>unreachable!(),}}")
    lines.extend(register_plans(rows))
    lines.append("impl Code {")
    lines.append(
        "pub(super) fn relative(self)->Option<&'static Relative>{RELATIVES.get(usize::from(self.form().transform.wrapping_sub(1)))}"
    )
    for method, selected in (
        ("copied_source", (f for f in rows if f.copied())),
        ("wide_suffix", (f for f in rows if f.wide_suffix)),
    ):
        variants = "|".join(f"Self::{f.name}" for f in selected)
        lines.append(f"pub(super) fn {method}(self)->bool{{matches!(self,{variants})}}")
    for sig, values, default in [
        ("reserved(self)->u32", [str(f.should) for f in rows], "0"),
        ("zero_sign(self,word:u32)->u32", [f.zero_sign() for f in rows], "0"),
        (
            "binding(self)->Binding",
            ["Binding::" + f.binding() for f in rows],
            "Binding::Direct",
        ),
        (
            "expansion(self)->Option<Expansion>",
            [f"Some({e})" if (e := f.expansion()) else "None" for f in rows],
            "None",
        ),
        (
            "cumulative_saturation(self,inst:&Instruction)->bool",
            [effects.saturation(f) for f in rows],
            "false",
        ),
        (
            "transfer(self,inst:&Instruction)->Option<effects::Transfer>",
            [effects.transfer(f) for f in rows],
            "None",
        ),
        (
            "flag_effects(self,inst:&Instruction)->FlagEffects",
            flags,
            "FlagEffects::default()",
        ),
        (
            "shift_count(self,word:u32)->Option<Register>",
            [effects.shift_count(f) for f in rows],
            "None",
        ),
        (
            "uses_carry(self,inst:&Instruction)->bool",
            [f.uses_carry() for f in rows],
            "false",
        ),
        (
            "outside(self)->Mnemonic",
            [
                "Mnemonic::" + f.spelling()
                if f.mnemonic != f.spelling()
                else "self.mnemonic()"
                for f in rows
            ],
            "self.mnemonic()",
        ),
        (
            "execution_constraint(self,inst:&Instruction)->bool",
            constraints,
            "false",
        ),
        (
            "constrained(self,inst:&Instruction)->bool",
            [f.constraints() or "false" for f in rows],
            "false",
        ),
    ]:
        groups = defaultdict(list)
        for f, expr in zip(rows, values, strict=True):
            if expr != default:
                groups[expr].append(f"Self::{f.name}")
        lines.append(f"pub(super) fn {sig}{{match self{{")
        lines.extend("|".join(keys) + f"=>{value}," for value, keys in groups.items())
        lines.append("_=>" + default + "}}")
    lines.append("}")
    lines.append(
        "impl Mnemonic { pub(super) fn reversed_comparison(self)->Option<Self>{match self {"
    )
    lines.extend(
        f"Self::{alias} => Some(Self::{base}),"
        for alias, base in sorted(reversed_ops.items())
    )
    lines.append("_=>None}}")
    lines.extend(vector.shift_aliases(source, mnemonics))
    lines.append("pub(super) fn complement(self)->Option<(Self,u32)>{match self {")
    lines.extend(
        f"Self::{alias}=>Some((Self::{base},{width})),"
        for alias, (base, width) in sorted(complements.items())
    )
    lines.append("_=>None}}")
    addresses = sorted(
        {f.mnemonic for f in rows if f.slots()[-1:] == [Slot("Address")]}
    )
    lines.append(
        "pub(super) fn takes_target(self)->bool{matches!(self,"
        + "|".join(f"Self::{key}" for key in addresses)
        + ")}"
    )
    lines.extend(candidates(rows, mnemonics))
    lines.append("}")
    lines.append(
        "pub(super) fn identify(encoding:Encoding,word:u32)->Option<Code>{match encoding{"
    )
    for kind in ("Arm", "Narrow", "Wide"):
        lines.append(f"Encoding::{kind}=>{{")
        group = [f for f in rows if f.encoding == kind]
        if kind == "Arm":
            # The unconditional encoding space reuses the conditional opcodes.
            cond = 0xF000_0000
            unconditional = []
            conditional = []
            for f in group:
                if f.value & cond == cond:
                    unconditional.append(f)
                else:
                    assert (cond, cond) in f.excluded or f.value & cond != f.mask & cond
                    conditional.append(
                        replace(
                            f, excluded=[x for x in f.excluded if x != (cond, cond)]
                        )
                    )
            lines.append("if word >> 28 == 15 {")
            lines.extend(identify(unconditional, cond))
            lines.append("} else {")
            lines.extend(identify(conditional))
            lines.append("}")
        else:
            lines.extend(identify(group))
        lines.append("}")
    lines.append("}}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "mod.rs").write_text("\n".join(lines) + "\n")
