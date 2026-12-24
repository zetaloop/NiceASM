import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from ..arm.decode import pattern
from ..arm.fields import Spans, span
from . import vector

if TYPE_CHECKING:
    from .forms import Form

type Recipe = tuple[tuple[str, ...], tuple[str, ...]]


@dataclass(frozen=True)
class SystemSpelling:
    registers: bool


@dataclass(frozen=True)
class Alias:
    mnemonic: str
    code: str
    preferred: str | SystemSpelling
    read: tuple[str, ...]
    write: tuple[str, ...]
    setup: tuple[str, ...]
    field_names: tuple[tuple[str, str], ...] = ()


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

    # A conjunction of literal field matches is one mask, minus what the Code already fixes.
    bits, ones = mask, value
    other = []
    for term in expr.split("&&") if "||" not in expr else [expr]:
        m = re.fullmatch(r"(\w+)\s*==\s*'([01]+)'", term.strip())
        if not m:
            other.append(term.strip())
            continue
        start, width = span(m[1], fields)
        assert width == len(m[2])
        field_mask, expected = pattern(m[2], start)
        if (ones ^ expected) & bits & field_mask:
            return ""
        bits |= field_mask
        ones |= expected
    variable = bits & ~mask
    literal = f"bits & {variable:#x} == {ones & variable:#x}"
    if not other:
        return literal if variable else "true"
    expr = " && ".join(other)

    def field(token: str) -> str:
        lo, width = span(token, fields)
        bits = (1 << width) - 1
        if mask & (bits << lo) == bits << lo:
            return str((value >> lo) & bits)
        return f"(bits >> {lo}) & {bits}" if lo else f"bits & {bits}"

    calls = {}

    def membership(m: re.Match[str]) -> str:
        start, width = span(m[1], fields)
        tests = []
        for literal in re.findall(r"'([01x]+)'", m[2]):
            assert len(literal) == width
            bits, ones = pattern(literal, start)
            tests.append(f"bits & {bits:#x} == {ones:#x}")
        key = f"call{len(calls)}"
        calls[key] = "(" + " || ".join(tests) + ")"
        return key

    def lower(call: re.Match[str]) -> str:
        name, arguments = call.groups()
        args = [s.strip() for s in arguments.split(",")]
        if name == "BitCount":
            (param,) = args
            result = (
                "("
                + " + ".join(
                    f"({field(p.strip())}).count_ones()" for p in param.split("::")
                )
                + ")"
            )
        elif name in ("IsZero", "IsOnes"):
            (param,) = args
            limit = 0 if name == "IsZero" else (1 << span(param, fields)[1]) - 1
            result = f"({field(param)} == {limit})"
        else:
            function = {
                "BFXPreferred": "alias::extract_preferred",
                "MoveWidePreferred": "immediate::wide_preferred",
                "SVEMoveMaskPreferred": "alias::sve_mask_preferred",
            }[name]
            result = f"super::{function}({', '.join(field(v) for v in args)})"
        key = f"call{len(calls)}"
        calls[key] = result
        return key

    expr = re.sub(r"(\w+) IN \{('[01x]+'(?:,\s*'[01x]+')*)\}", membership, expr)
    expr = re.sub(
        r"\b(BFXPreferred|MoveWidePreferred|SVEMoveMaskPreferred|IsZero|IsOnes|BitCount)\(([^()]*)\)",
        lower,
        expr,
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
    result = " ".join(output)
    return f"{literal} && ({result})" if variable else result


def projection(
    base: ET.Element,
    alias: ET.Element,
    explanations: dict[str, ET.Element],
    fields: Spans,
    value: int,
    execute: str,
    readers: tuple[str, ...],
    base_definitions: dict[str, ET.Element],
    tables: vector.Tables,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    symbols = [a.text or "" for a in alias.findall("asmtemplate/a")]
    base_symbols = [a.text or "" for a in base.findall("asmtemplate/a")]
    base_template = base.find("asmtemplate")
    assert base_template is not None
    if numeric := re.search(r"\|#(<\w+>)", "".join(base_template.itertext())):
        base_symbols.remove(numeric[1])
    equiv = alias.find("equivalent_to/asmtemplate")
    assert equiv is not None
    _, operands = "".join(equiv.itertext()).split(maxsplit=1)
    alias_template = alias.find("asmtemplate")
    assert alias_template is not None
    written = "".join(alias_template.itertext()).partition(" ")[2].strip()
    original = "".join(base_template.itertext()).split(maxsplit=1)[1]
    if original.endswith("#<imm>{, <shift>}"):
        if written.split() == operands.split() == original.split():
            return readers, tuple(f"ops[{i}]" for i in range(len(readers))), ()
        if written.endswith("#0.0") and operands.endswith("#0"):
            assert (
                written.rpartition(",")[0].split()
                == operands.rpartition(",")[0].split()
            )
            return (
                (*readers[:-1], "Operand::Float(super::FloatImm::new(0.0))"),
                (
                    *(f"ops[{i}]" for i in range(len(readers) - 1)),
                    "Operand::Immediate(0)",
                ),
                (
                    f"if !matches!(ops[{len(readers) - 1}], Operand::Float(f) if f.value().to_bits() == 0) {{ return Err(Error::Operand); }}",
                ),
            )
    if re.fullmatch(r"<Zd>\.<T>,\s*<Zn>\.<T>\[0\]", operands) and symbols == [
        "<Zd>",
        "<T>",
        "<V>",
        "<n>",
    ]:
        definitions = {
            s: n
            for s, desc in explanations.items()
            for n in desc
            if "encodedin" in n.attrib
        }
        scalar, _ = vector.scalar("<V>", "<n>", definitions, fields, tables)
        return (
            (readers[0], f"{scalar}.read(inst)"),
            ("ops[0]", "pass!(super::alias::vector_element(ops[1]))"),
            (),
        )
    if any(s.startswith(("<P", "<Z")) for s in symbols):
        written = "".join(alias_template.itertext()).split(maxsplit=1)[1]
        if (
            written.split()
            == operands.split()
            == "".join(base_template.itertext()).split(maxsplit=1)[1].split()
        ):
            return readers, tuple(f"ops[{i}]" for i in range(len(readers))), ()
        projection = scalable_registers(written, operands, readers)
        if projection is not None:
            return projection
        prefix, _, constant = operands.rpartition(",")
        if re.fullmatch(r"\s*#\(-<const>\s*-\s*1\)", constant):
            assert written.rpartition(",")[0].split() == prefix.split()
            assert written.rpartition(",")[2].strip() == "#<const>"
            return (
                (
                    *readers[:-1],
                    f"super::alias::vector_complement({readers[-1]},{readers[0]}).unwrap()",
                ),
                (
                    *(f"ops[{i}]" for i in range(len(readers) - 1)),
                    f"pass!(super::alias::vector_complement(ops[{len(readers) - 1}],ops[0]))",
                ),
                (),
            )
    if "[" in operands and any(s.startswith("<index") for s in base_symbols):
        aliased = alias.find("asmtemplate")
        assert aliased is not None
        assert (
            "".join(aliased.itertext()).split(maxsplit=1)[1].split() == operands.split()
        )
        args = tuple(f"ops[{i}]" for i in range(len(readers)))
        checks = []
        for i, term in enumerate(operands.split(",")):
            if literal := re.search(r"\.([BHSD])\[", term):
                checks.append(
                    f"if !matches!(ops[{i}], Operand::Register(r) if matches!(r.arrangement(),Some(super::Arrangement::{literal[1]}))) {{return Err(Error::Operand);}}"
                )
        return readers, args, tuple(checks)
    operands = operands.replace("[<Xn|SP>]", "<Xn|SP>")
    if "2" in base_symbols:
        base_symbols.remove("2")
        symbols.remove("2")
    if any(s.startswith("<V") for s in base_symbols):
        # The arrangement belongs to its register operand on both sides of the alias.
        base_symbols = [s for s in base_symbols if not s.startswith("<T")]
        symbols = [s for s in symbols if not s.startswith("<T")]
        operands = re.sub(r"(<V\w+>)\.<T\w*>", r"\1", operands)
    bare = False
    if base_symbols[-2:] in (["<shift>", "<amount>"], ["<extend>", "<amount>"]):
        del base_symbols[-2:]
        if symbols[-2:] in (["<shift>", "<amount>"], ["<extend>", "<amount>"]):
            del symbols[-2:]
        else:
            bare = True
        base_symbols = [s for s in base_symbols if s != "<R>"]
        symbols = [s for s in symbols if s != "<R>"]
        operands = re.sub(
            r"\{,\s*<(?:shift|extend)>\s*\{?#<amount>\}?\}", "", operands
        ).replace("<R><m>", "<m>")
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
                    readers[0],
                    f"Operand::Immediate(super::immediate::wide_value({readers[1]}, {width}, {invert}))",
                ),
                (
                    "ops[0]",
                    f"pass!(super::immediate::wide(pass!(super::alias::number(ops[1])), {width}, {invert}))",
                ),
                (),
            )
    terms = [re.sub(r"[\s#]", "", term) for term in operands.split(",")]
    assert len(terms) == len(base_symbols)
    slots = dict(zip(symbols, range(len(symbols)), strict=True))
    if equal := re.fullmatch(
        r"(\w+) == (\w+)", alias.findtext("equivalent_to/aliascond", "")
    ):
        tied = equal.groups()
        for s in symbols:
            if any(n.get("encodedin") in tied for n in explanations[s]):
                terms = [
                    s if t == b and base_definitions[b].get("encodedin") in tied else t
                    for b, t in zip(base_symbols, terms, strict=True)
                ]
                break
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
                f"let (lsb, width) = pass!(super::alias::range(ops[{lo}], ops[{width}], {size}));"
            )
        else:
            setup.extend(
                [
                    f"let shift = pass!(super::alias::number(ops[{slots['<shift>']}]));",
                    f"if shift >= {size} {{ return Err(Error::Operand); }}",
                ]
            )

    def imm(i: int) -> str:
        return f"super::alias::number({readers[i]}).unwrap()"

    for i, (symbol, t) in enumerate(zip(base_symbols, terms, strict=True)):
        if t in slots:
            j = slots[t]
            if t == "<lsb>" and "<width>" in slots:
                read[t] = readers[i]
                write.append("Operand::Immediate(lsb)")
            else:
                if bare and i + 1 == len(terms):
                    cls = register(t)
                    account = explanations[t].find("account")
                    assert cls and account is not None
                    start, width = fields[account.attrib["encodedin"]]
                    assert width == 5
                    read[t] = f"{tables.register(cls, start)}.read(inst)"
                    write.append(f"Operand::reg(pass!(ops[{j}].bare()))")
                else:
                    read.setdefault(t, readers[i])
                    write.append(f"ops[{j}]")
        elif t == "<cond>" and "<invcond>" in slots:

            def conditions(node: ET.Element) -> dict[int, str]:
                return {
                    int(row.findtext("entry[@class='bitfield']", ""), 2): row.findtext(
                        "entry[@class='symbol']", ""
                    )
                    for row in node.findall(".//tbody/row")
                }

            normal = conditions(base_definitions[symbol])
            inverted = conditions(explanations["<invcond>"])
            assert inverted == {n: normal[n ^ 1] for n in range(14)}
            read["<invcond>"] = f"super::alias::invert({readers[i]}).unwrap()"
            write.append(f"pass!(super::alias::invert(ops[{slots['<invcond>']}]))")
        elif t in ("WZR", "XZR"):
            write.append(f"Operand::reg(Register::{t})")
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
            field = base_definitions[symbol].attrib["encodedin"]
            ((key, desc),) = (
                (s, a)
                for s in symbols
                if (a := explanations[s].find("account")) is not None
                and a.get("encodedin") == field
            )
            change = re.search(
                r'encoded as "[^"]+" (plus|minus) (\d+)', "".join(desc.itertext())
            )
            if change is None:
                raise ValueError(ET.tostring(desc, encoding="unicode"))
            amount = int(change[2])
            if change[1] == "plus":
                forward, inverse = "wrapping_add", "wrapping_sub"
            else:
                forward, inverse = "wrapping_sub", "wrapping_add"
            read[key] = f"Operand::Immediate({imm(i)}.{forward}({amount}))"
            write.append(
                f"Operand::Immediate(pass!(super::alias::number(ops[{slots[key]}])).{inverse}({amount}))"
            )
        elif register(t) and (key := re.sub(r"^<X", "<W", t)) in slots:
            read[key] = f"super::alias::narrow({readers[i]})"
            write.append(f"pass!(super::alias::widen(ops[{slots[key]}]))")
        else:
            raise ValueError(f"{alias.attrib['name']}: {t}")
    return tuple(read[s] for s in symbols), tuple(write), tuple(setup)


def scalable_registers(
    written: str, equivalent: str, readers: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None:
    def terms(expr: str):
        result = []
        for term in expr.split(","):
            m = re.fullmatch(r"(<[PZ]\w+>)(\.(?:[BHSDQ]|<T>)|/[MZ])?", term.strip())
            if not m:
                return []
            result.append((m[1], m[2] or ""))
        return result

    def view(style: str) -> str:
        if style.startswith("/"):
            mode = {"M": "Merge", "Z": "Zero"}[style[1:]]
            return (
                f"super::register::RegisterView::Predicate(super::Predication::{mode})"
            )
        if style:
            assert re.fullmatch(r"\.[BHSDQ]", style)
            return f"super::register::RegisterView::Arranged(super::Arrangement::{style[1:]})"
        return "super::register::RegisterView::Plain"

    def convert(expr: str, before: str, after: str, result: str) -> str:
        if before == after:
            return expr
        call = f"super::alias::register_view({expr},{view(before)},{view(after)})"
        return result.format(call)

    args = terms(written)
    values = terms(equivalent)
    if not args or not values:
        return None
    assert len(readers) == len(values)
    slots = {s: (i, style) for i, (s, style) in enumerate(args)}
    assert len(slots) == len(args)
    read = {}
    write = []
    for (s, style), reader in zip(values, readers, strict=True):
        i, requested = slots[s]
        if s not in read or style == requested:
            read[s] = convert(reader, style, requested, "{}.unwrap()")
        write.append(convert(f"ops[{i}]", requested, style, "pass!({})"))
    return tuple(read[s] for s, _ in args), tuple(write), ()


def aliases(
    source: Path,
    root: ET.Element,
    enc: ET.Element,
    fields: Spans,
    mask: int,
    value: int,
    execute: str,
    readers: tuple[str, ...],
    definitions: dict[str, ET.Element],
    tables: vector.Tables,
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
            if len(prefs) > 1:
                prefs = [p for p in prefs if p == a.findtext("equivalent_to/aliascond")]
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
                    *projection(
                        enc,
                        a,
                        desc,
                        fields,
                        value,
                        execute,
                        readers,
                        definitions,
                        tables,
                    ),
                )
            )
    return tuple(result)


def emit(
    rows: list[Form],
    ordered: list[Form],
    mnemonics: list[str],
    tables: vector.Tables,
    index: ET.Element,
) -> list[str]:
    lines = ["use super::{Error, Instruction, Operand, Spelling};"]
    choices: defaultdict[str, dict[str, dict[int, list[Recipe]]]] = defaultdict(dict)
    for f in ordered:
        choices[f.mnemonic][f.name] = {len(f.operands): []}
    spellings = [(f.mnemonic, f.readers) for f in rows]
    indices = {spelling: i for i, spelling in enumerate(spellings)}
    preferred = []
    aliases = [0] * ((len(rows) + 63) // 64)
    for i, f in enumerate(rows):
        if any(a.preferred for a in f.aliases):
            aliases[i >> 6] |= 1 << (i & 63)
    system: defaultdict[str, list[str]] = defaultdict(list)

    # Both tables index the same transfer by size, register class and operation.
    def transfers(group: str):
        section = index.find(f"iclass_sect[@id='{group}']")
        assert section is not None
        keys = [
            c.text
            for c in section.findall("instructiontable/thead/tr/th[@class='bitfields']")
        ]
        assert keys == ["size", "VR", "opc"]
        return {
            tuple(c.text for c in row.findall("td[@class='bitfield']")): row.attrib[
                "encname"
            ].upper()
            for row in section.findall(".//tr[@iformfile]")
        }

    scaled = transfers("ldst_pos")
    unscaled = transfers("ldst_unscaled")
    assert scaled.keys() == unscaled.keys()
    by_name = {f.name: f for f in rows}
    for key, code in scaled.items():
        source = by_name[code]
        other = by_name[unscaled[key]]
        assert source.operands[0] == other.operands[0] or source.selector
        setup = ()
        if source.selector:
            assert other.selector
            missing = set(source.selector.names) - set(other.selector.names)
            setup = tuple(
                f"if matches!(ops[0],Operand::Immediate({value})) {{return Err(Error::Operand);}}"
                for _, value in sorted(missing)
            )
        choices[source.mnemonic][other.name] = {2: [(("ops[0]", "ops[1]"), setup)]}
    for f in ordered:
        check = ()
        if f.tied is not None:
            count = len(f.readers)
            values = tuple(f"ops[{i}]" for i in range(count) if i != f.tied)
            check = (
                f"if !ops[0].same_registers(ops[{f.tied}]) {{return Err(Error::Operand);}}",
            )
            choices[f.mnemonic][f.name][count] = [(values, check)]
        for a in f.aliases:
            variants = choices[a.mnemonic].setdefault(a.code, {})
            count = len(a.read)
            if f.tied is not None:
                assert len(a.read) == len(f.readers) and not a.setup and not a.preferred
                full = a.write[: f.tied] + a.write[f.tied + 1 :]
                variants.setdefault(count, []).append((full, check))
                args = [f"ops[{i}]" for i in range(count - 1)]
                args.insert(f.tied, args[0])
                variants.setdefault(count - 1, []).append(
                    (full, (f"let ops=[{','.join(args)}];",))
                )
                continue
            recipe = a.write, a.setup
            recipes = variants.setdefault(count, [])
            if recipe not in recipes:
                recipes.append(recipe)
            if not a.preferred:
                continue
            spelling = (a.mnemonic, a.read)
            if spelling not in indices:
                indices[spelling] = len(spellings)
                spellings.append(spelling)
            if isinstance(a.preferred, SystemSpelling):
                system[a.code].append(
                    f"(Mnemonic::{a.mnemonic},{str(a.preferred.registers).lower()}) => Spelling({indices[spelling]}),"
                )
                continue
            guard = "" if a.preferred == "true" else f" if {a.preferred}"
            preferred.append(f"Code::{a.code}{guard} => Spelling({indices[spelling]}),")
    for code, cases in system.items():
        preferred.extend(
            [
                f"Code::{code}=>match super::SysOp::spelling(bits,inst.mnemonic()) {{",
                *cases,
                "_=>Spelling(inst.code.0),},",
            ]
        )
    readers: dict[str, int] = {}
    operands = [
        [readers.setdefault(tables.readers.get(e, e), len(readers)) for e in ops]
        for _, ops in spellings
    ]
    width = max(map(len, operands))
    for expr, i in readers.items():
        lines.append(f"fn arg_{i}(inst: &Instruction) -> Operand {{ {expr} }}")
    names = ",".join(f"arg_{i}" for i in readers.values())
    lines.append(
        f"pub(super) static READERS:[fn(&Instruction)->Operand;{len(readers)}]=[{names}];"
    )
    lines.append(f"pub(super) static MNEMONICS: [Mnemonic; {len(spellings)}] = [")
    lines.extend(f"Mnemonic::{name}," for name, _ in spellings)
    lines.extend(
        [
            "];",
            "impl Spelling { #[inline] pub(super) fn operands(self) -> &'static [u16] {",
            f"static OPERANDS: [(u8,[u16;{width}]); {len(spellings)}] = [",
        ]
    )
    for row in operands:
        lines.append(f"({len(row)},{row + [0] * (width - len(row))}),")
    lines.extend(
        [
            "]; let (n,row)=&OPERANDS[self.0 as usize]; &row[..*n as usize] } }",
            f"pub(super) static ALIAS_CODES: [u64; {len(aliases)}] = {aliases};",
            "pub(super) fn preferred(inst: &Instruction) -> Spelling {",
            "let bits = inst.fields; match inst.code {",
            *preferred,
            "_ => Spelling(inst.code.0), } }",
        ]
    )
    lines.extend(candidates(mnemonics, choices, by_name))
    return lines


def candidates(
    mnemonics: list[str],
    choices: dict[str, dict[str, dict[int, list[Recipe]]]],
    forms: dict[str, Form],
) -> list[str]:
    index = []
    entries = []
    overlays = [f for f in forms.values() if f.catch_all]
    groups = {f.group for f in overlays}
    assert all(f.relative is None for f in forms.values() if f.group in groups)
    transforms = {}
    for name in mnemonics:
        if name not in choices:
            assert name.endswith("2") and name[:-1] in choices
            index.append(index[-1])
            continue
        start = len(entries)
        for code, variants in choices[name].items():
            for count, recipes in variants.items():
                identity = tuple(f"ops[{i}]" for i in range(count))
                if forms[code].catch_all:
                    assert not recipes
                    transform = 1
                elif not recipes or recipes == [(identity, ())]:
                    transform = 0
                else:
                    transform = transforms.setdefault(
                        tuple(recipes), len(transforms) + 2
                    )
                # Only unchanged inputs can be tested against the base encoding's first slot.
                direct = count > 0 and all(
                    args[:1] == ("ops[0]",) for args, _ in recipes
                )
                entries.append(
                    f"Candidate::new(Code::{code},{count},{transform},{str(direct).lower()})"
                )
        index.append(f"(Mnemonic::{name},{start},{len(entries)})")
    lines = [
        "use super::alias::Candidate;",
        "pub(super) const fn candidates(name:Mnemonic)->(Mnemonic,&'static [Candidate]){",
        f"static INDEX:[(Mnemonic,u16,u16);{len(index)}]=[{','.join(index)}];",
        f"static ENTRIES:[Candidate;{len(entries)}]=[{','.join(entries)}];",
        "let (base,start,end)=INDEX[name.0 as usize];",
        "(base,ENTRIES.split_at(end as usize).0.split_at(start as usize).1)}",
        "pub(super) const fn construct(name:Mnemonic,code:Code,transform:u8,ops:&[Operand])->Result<Instruction,Error>{match transform{",
        "1=>{let mut inst=pass!(Instruction::from_operands(code,ops));",
        "let selected=match code{",
        *(f"Code::{f.name}=>id_{f.group}(inst.fields)," for f in overlays),
        "_=>unreachable!(),};",
        "let Some(fields)=selected else{return Err(Error::UnknownInstruction)};",
        "(inst.code,inst.fields)=fields;Ok(inst)},",
    ]
    for recipes, transform in transforms.items():
        lines.append(f"{transform}=>{{")
        for i, (values, setup) in enumerate(recipes):
            if i + 1 < len(recipes):
                lines.append(
                    "{const fn attempt(code:Code,ops:&[Operand])->Result<Instruction,Error>{"
                )
            lines.extend(setup)
            lines.append("Instruction::new(code, &[" + ",".join(values) + "])")
            if i + 1 < len(recipes):
                lines.append("} if let Ok(i)=attempt(code,ops){return Ok(i);} }")
        lines.append("}")
    lines.append("_=>unreachable!(),}}")
    return lines
