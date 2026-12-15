import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from .aarch64_effects import branch_test
from .aarch64_memory import Spans, constant, declarations, decode_values
from .aarch64_system import FIELDS, System

if TYPE_CHECKING:
    from .aarch64 import Form


def emit(
    forms: list[Form], max_pl: int, output: Path, system: System, shared: ET.Element
) -> None:
    lengths = next(
        sorted(map(int, m[1].split(",")))
        for node in shared.iter("pstext")
        if (
            m := re.search(
                r"type PredLen of integer\{([\d, ]+)\}", "".join(node.itertext())
            )
        )
    )
    assert lengths[-1] == max_pl
    groups: dict[str, list[str]] = {}
    lines = [
        "use super::*;",
        f"pub(in crate::aarch64) const LENGTHS:[u32;{len(lengths)}]={lengths};",
    ]

    def variants(head: str, entries: Iterator[tuple[Form, str]]) -> None:
        cases: dict[str, list[str]] = {}
        for form, expr in entries:
            if expr:
                cases.setdefault(expr, []).append(f"Code::{form.name}")
        lines.append(f"pub(in crate::aarch64) fn {head}")
        for expr, codes in cases.items():
            lines.append(f"{'|'.join(codes)}=>{expr},")
        lines.append("_=>return None,})}")

    def by_code(name: str, ty: str, entries: Iterator[tuple[Form, str]]) -> None:
        variants(
            f"{name}(code:Code)->Option<{ty}>{{Some(match code{{",
            ((f, f"{ty}::{v}") for f, v in entries if v),
        )

    def by_word(name: str, ty: str, entries: Iterator[tuple[Form, str]]) -> None:
        variants(
            f"{name}(inst:&Instruction)->Option<{ty}>{{let word=inst.fields;Some(match inst.code(){{",
            entries,
        )




    output.write_text("\n".join(lines) + "\n")


def arg(value: int | str) -> int | str:
    if isinstance(value, str) and value.startswith("("):
        depth = 0
        for i, ch in enumerate(value):
            depth += (ch == "(") - (ch == ")")
            if not depth:
                return value[1:-1] if i == len(value) - 1 else value
    return value
