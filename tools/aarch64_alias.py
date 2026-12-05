import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from xml.etree import ElementTree as ET

from .aarch64_memory import Spans, span


@dataclass(frozen=True)
class Alias:
    mnemonic: str
    code: str
    preferred: str
    read: tuple[str, ...]
    write: tuple[str, ...]
    setup: tuple[str, ...]


@cache
def document(path: Path) -> ET.Element:
    return ET.parse(path).getroot()


def register(symbol: str) -> str | None:
    m = re.fullmatch(r"<([WX])[a-z]\d?(?:\|W?SP)?>", symbol)
    return m[1] if m else None


def condition(expr: str, fields: Spans, mask: int, value: int) -> str:
    if expr == "Never":
        return ""
    if expr == "Unconditionally":
        return "true"

    def field(token: str) -> str:
        lo, width = span(token, fields)
        bits = (1 << width) - 1
        if mask & (bits << lo) == bits << lo:
            return str((value >> lo) & bits)
        return f"(bits >> {lo}) & {bits}" if lo else f"bits & {bits}"

    calls = {}

    def lower(call: re.Match[str]) -> str:
        name, arguments = call.groups()
        args = [s.strip() for s in arguments.split(",")]
        if name in ("IsZero", "IsOnes"):
            (param,) = args
            limit = 0 if name == "IsZero" else (1 << span(param, fields)[1]) - 1
            result = f"({field(param)} == {limit})"
        else:
            function = {
                "BFXPreferred": "alias::extract_preferred",
                "MoveWidePreferred": "immediate::wide_preferred",
            }[name]
            result = f"super::{function}({', '.join(field(v) for v in args)})"
        key = f"call{len(calls)}"
        calls[key] = result
        return key

    expr = re.sub(
        r"\b(BFXPreferred|MoveWidePreferred|IsZero|IsOnes)\(([^()]*)\)", lower, expr
    )
    expr = re.sub(r"UInt\((\w+)\)", r"\1", expr)
    tokens = re.findall(r"\w+(?:\[\d+\])?|'\d+'|&&|\|\||==|!=|>=|<=|[!<>()+,]", expr)
    if "".join(tokens) != "".join(expr.split()):
        raise ValueError(f"unsupported alias condition {expr}")
    output = []
    for t in tokens:
        if t in calls:
            output.append(calls[t])
        elif t[0].isalpha():
            arg = field(t)
            output.append(arg if arg.isdecimal() else f"({arg})")
        elif t.startswith("'"):
            output.append(str(int(t[1:-1], 2)))
        else:
            output.append(t)
    return " ".join(output)


def projection(
    base: ET.Element,
    alias: ET.Element,
    explanations: dict[str, ET.Element],
    fields: Spans,
    value: int,
    execute: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    symbols = [a.text or "" for a in alias.findall("asmtemplate/a")]
    base_symbols = [a.text or "" for a in base.findall("asmtemplate/a")]
    equiv = alias.find("equivalent_to/asmtemplate")
    assert equiv is not None
    _, operands = "".join(equiv.itertext()).split(maxsplit=1)
    if base_symbols[-2:] == ["<imm>", "<shift>"]:
        base_symbols.pop()
        if symbols[-2:] == ["<imm>", "<shift>"]:
            symbols.pop()
        operands = re.sub(r"<imm>\{,\s*<shift>\}", "<imm>", operands)
        if re.search(r"<imm16>,\s*LSL\s*#<shift>", operands):
            sf, _ = fields["sf"]
            width = 32 << ((value >> sf) & 1)
            invert = str(bool(re.search(r"=\s*NOT\s+result\b", execute))).lower()
            assert len(symbols) == len(base_symbols) == 2
            return (
                (
                    "inst.operand(0).unwrap()",
                    f"Operand::Immediate(super::immediate::wide_value(inst.operand(1).unwrap(), {width}, {invert}))",
                ),
                (
                    "ops[0]",
                    f"super::immediate::wide(super::alias::number(ops[1])?, {width}, {invert})?",
                ),
                (),
            )
    terms = [re.sub(r"[\s#]", "", term) for term in operands.split(",")]
    assert len(terms) == len(base_symbols)
    slots = dict(zip(symbols, range(len(symbols)), strict=True))
    read: dict[str, str] = {}
    write: list[str] = []
    setup: list[str] = []
    size = None
    if "<width>" in slots or any("MOD" in t for t in terms):
        sf, n = fields["sf"]
        assert n == 1
        size = 32 << ((value >> sf) & 1)
        if "<width>" in slots:
            lo, width = slots["<lsb>"], slots["<width>"]
            setup.append(
                f"let (lsb, width) = super::alias::range(ops[{lo}], ops[{width}], {size})?;"
            )
        else:
            setup.extend(
                [
                    f"let shift = super::alias::number(ops[{slots['<shift>']}])?;",
                    f"if shift >= {size} {{ return Err(Error::Operand); }}",
                ]
            )

    def imm(i: int) -> str:
        return f"super::alias::immediate(inst, {i})"

    def argument(i: int) -> str:
        return f"inst.operand({i}).unwrap()"

    for i, (symbol, t) in enumerate(zip(base_symbols, terms, strict=True)):
        if t in slots:
            j = slots[t]
            if t == "<lsb>" and "<width>" in slots:
                read[t] = argument(i)
                write.append("Operand::Immediate(lsb)")
            else:
                read.setdefault(t, argument(i))
                write.append(f"ops[{j}]")
        elif t in ("WZR", "XZR"):
            write.append(f"Register::{t}.into()")
        elif t.isdecimal():
            write.append(f"Operand::Immediate({t})")
        elif m := re.fullmatch(r"\(-(<\w+>)MOD(32|64)\)", t):
            key, width = m.groups()
            assert size is not None and int(width) == size
            arg = key[1:-1]
            read[key] = f"Operand::Immediate({imm(i)}.wrapping_neg() & {size - 1})"
            write.append(f"Operand::Immediate({arg}.wrapping_neg() & {size - 1})")
        elif t == "(<width>-1)":
            read["<width>"] = f"Operand::Immediate({imm(i)} + 1)"
            write.append("Operand::Immediate(width - 1)")
        elif t == "(<lsb>+<width>-1)":
            r = terms.index("<lsb>")
            read["<width>"] = f"Operand::Immediate({imm(i)} + 1 - {imm(r)})"
            write.append("Operand::Immediate(lsb + width - 1)")
        elif m := re.fullmatch(r"\((\d+)-<shift>\)", t):
            assert size is not None and int(m[1]) == size - 1
            write.append(f"Operand::Immediate({size - 1} - shift)")
        elif symbol == "<imm>" and t == "<imm>":
            # Compare-and-branch aliases name the immediate one above or below the field.
            (key,) = (s for s in symbols if s in ("<immp1>", "<imms1>"))
            account = "".join(explanations[key].itertext())
            change = re.search(r'encoded as "imm6" (plus|minus) 1', account)
            if not change:
                raise ValueError(account)
            if change[1] == "plus":
                forward, inverse = "wrapping_add", "wrapping_sub"
            else:
                forward, inverse = "wrapping_sub", "wrapping_add"
            read[key] = f"Operand::Immediate({imm(i)}.{forward}(1))"
            write.append(
                f"Operand::Immediate(super::alias::number(ops[{slots[key]}])?.{inverse}(1))"
            )
        elif register(t) and (key := re.sub(r"^<X", "<W", t)) in slots:
            read[key] = f"super::alias::narrow({argument(i)})"
            write.append(f"super::alias::widen(ops[{slots[key]}])?")
        else:
            raise ValueError(f"{alias.attrib['name']}: {t}")
    return tuple(read[s] for s in symbols), tuple(write), tuple(setup)


def aliases(
    source: Path,
    root: ET.Element,
    enc: ET.Element,
    fields: Spans,
    mask: int,
    value: int,
    execute: str,
) -> tuple[Alias, ...]:
    result = []
    base = enc.attrib["name"]
    for ref in root.findall("alias_list/aliasref"):
        doc = document(source / ref.attrib["aliasfile"])
        for a in doc.findall("classes/iclass/encoding"):
            parent = a.find("equivalent_to/asmtemplate/a")
            if parent is None or parent.attrib["href"].partition("#")[2] != base:
                continue
            prefs = [
                p.text or ""
                for p in ref.findall("aliaspref")
                if p.get("labels", a.get("label")) == a.get("label")
            ]
            (pref,) = prefs
            desc = {
                e.findtext("symbol", ""): e
                for e in doc.findall("explanations/explanation")
                if a.attrib["name"] in e.get("enclist", "").split(", ")
            }
            mnemonic = a.find("docvars/docvar[@key='alias_mnemonic']")
            assert mnemonic is not None
            result.append(
                Alias(
                    mnemonic.attrib["value"],
                    base.upper(),
                    condition(pref, fields, mask, value),
                    *projection(enc, a, desc, fields, value, execute),
                )
            )
    return tuple(result)


def emit(bindings: list[Alias], base: list[tuple[str, str]]) -> list[str]:
    lines = ["use super::{Error, Instruction, Operand, Spelling};"]
    choices: defaultdict[str, list[str]] = defaultdict(list)
    for name, code in base:
        choices[name].append(code)
    views: dict[tuple[str, ...], int] = {}
    by_code: defaultdict[str, list[Alias]] = defaultdict(list)
    by_recipe: defaultdict[
        tuple[int, tuple[str, ...], tuple[str, ...]], list[Alias]
    ] = defaultdict(list)
    for a in bindings:
        choices[a.mnemonic].append(a.code)
        by_recipe[len(a.read), a.write, a.setup].append(a)
        if a.preferred:
            by_code[a.code].append(a)
            views.setdefault(a.read, len(views))
    for values, index in views.items():
        lines.append(
            f"fn view_{index}(inst: &Instruction, index: usize) -> Operand {{ match index {{"
        )
        for i, expr in enumerate(values):
            key = str(i) if i + 1 < len(values) else "_"
            lines.append(f"{key} => {expr},")
        lines.append("} }")
    lines += [
        "pub(super) fn preferred(inst: &Instruction) -> Option<&'static Spelling> {",
        "let bits = inst.fields; match inst.code {",
    ]
    for code, group in by_code.items():
        for a in group:
            guard = "" if a.preferred == "true" else f" if {a.preferred}"
            lines.append(
                f"Code::{code}{guard} => Some(&Spelling {{ mnemonic: Mnemonic::{a.mnemonic}, len: {len(a.read)}, read: view_{views[a.read]} }}),"
            )
    lines.append("_ => None, } }")
    lines.append(
        "pub(super) fn candidates(name: Mnemonic) -> &'static [Code] { match name {"
    )
    for name, codes in choices.items():
        lines.append(
            f"Mnemonic::{name} => &[" + ",".join(f"Code::{c}" for c in codes) + "],"
        )
    lines.append("_ => unreachable!(), } }")
    lines.append(
        "pub(super) fn construct(name: Mnemonic, code: Code, ops: &[Operand]) -> Result<Instruction, Error> { match (name,code) {"
    )
    for (count, values, setup), group in by_recipe.items():
        lines.append(
            " | ".join(f"(Mnemonic::{a.mnemonic},Code::{a.code})" for a in group)
            + "=> {"
        )
        lines.append(f"if ops.len() != {count} {{ return Err(Error::OperandCount); }}")
        lines.extend(setup)
        lines.append("Instruction::new(code, &[" + ",".join(values) + "]) }")
    lines.append("_ => Instruction::new(code, ops), } }")
    return lines
