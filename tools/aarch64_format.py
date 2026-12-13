from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .aarch64 import Form


def generate(rows: list[Form]) -> list[str]:
    flags: defaultdict[int, list[str]] = defaultdict(list)
    for form in rows:
        value = 0
        if ".<cond>" in form.template.split()[0]:
            value |= 1
        if form.group in {"memcms", "memset_go"}:
            terms = form.template.split(maxsplit=1)[1].split(",")
            for i, term in enumerate(terms):
                if term.strip().startswith("["):
                    value |= 1 << (1 + i * 2)
                if term.rstrip().endswith("!"):
                    value |= 1 << (2 + i * 2)
        if (
            form.operands[0:1]
            and "Slot::TileSlice" in form.operands[0]
            and form.template.split(maxsplit=1)[1].lstrip().startswith("{")
        ) or form.group == "mortlach_zero_zt":
            value |= 1 << 9
        if "MUL #<imm>" in form.template:
            value |= 1 << 10
        if (
            form.selector
            and form.selector.kind == "Barrier"
            and not form.selector.names
        ):
            value |= 1 << 11
        if value:
            flags[value].append(form.name)
    lines = ["impl Code {pub(super) fn format_flags(self)->u16 {match self {"]
    lines.extend(
        "|".join(f"Self::{name}" for name in names) + f"=>{value},"
        for value, names in flags.items()
    )
    lines.append("_=>0,}}}")
    names = {
        (alias.mnemonic, field): symbol
        for form in rows
        for alias in form.aliases
        for field, symbol in alias.field_names
    }
    lines.append(
        "impl super::PstateField {pub(super) fn spelling(self,mnemonic:Mnemonic)->&'static str {match (mnemonic,self){"
    )
    lines.extend(
        f'(Mnemonic::{mnemonic},{field})=>"{symbol}",'
        for (mnemonic, field), symbol in names.items()
    )
    return [*lines, "_=>self.name(),}}}"]


def spellings(mnemonics: list[str], registers: dict[str, list[str]]) -> list[str]:
    def lookup(names: list[str], index: str) -> str:
        offsets = [0]
        for name in names:
            offsets.append(offsets[-1] + len(name))
        assert offsets[-1] <= 0xFFFF
        return (
            f"static OFFSETS:[u16;{len(offsets)}]={offsets};"
            f'const TEXT:&str="{"".join(names).lower()}";'
            f"let i={index}; &TEXT[usize::from(OFFSETS[i])..usize::from(OFFSETS[i+1])]"
        )

    lines = [
        "impl Mnemonic { pub(super) fn spelling(self)->&'static str {",
        lookup(mnemonics, "usize::from(self.0)"),
        "} }",
        "impl Register { pub(super) fn spelling(self)->&'static str {",
        "let start:usize=match self.class {",
    ]
    names = []
    for cls, group in registers.items():
        lines.append(f"RegisterClass::{cls}=>{len(names)},")
        names.extend(group)
    lines.extend(["};", lookup(names, "start+usize::from(self.number)"), "} }"])
    return lines
