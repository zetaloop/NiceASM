from typing import NamedTuple


class Slot(NamedTuple):
    kind: str
    args: str = ""
    position: int | None = None
    reference: str | None = None

    def __str__(self) -> str:
        if self.reference is not None:
            return f"Slot::{self.kind}(&{self.reference})"
        return f"Slot::{self.kind}{self.args}"
