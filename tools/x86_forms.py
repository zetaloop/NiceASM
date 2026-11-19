from functools import cache
from itertools import combinations, groupby, product
from math import prod

FIELDS = {"UBIT": 2, "PP": 4, "BCRC": 2, "MOD": 4, "REXW": 2, "VL": 4}
U, PREFIX, B, MOD, W, VL = range(len(FIELDS))
READ = (
    "state.ubit",
    "state.pp",
    "state.bcrc",
    "u8::from(state.r#mod == 3)",
    "state.rexw",
    "state.vl",
)

type Key = tuple[int, ...]
type Row = tuple[int, tuple[tuple[str, tuple[int, ...]], ...]]


@cache
def compact(rows: tuple[Row, ...]) -> tuple[Row, ...]:
    fields = ("BCRC", "MOD", "VL")
    # L'L denotes rounding control in a register form with EVEX.b set.
    domain = [
        (b, mod, vl, 4 if b and mod == 3 else vl)
        for b, mod, vl in product(range(2), range(4), range(4))
    ]
    axes = (*fields, "LENGTH")
    result = []
    for (slot, common), run in groupby(
        rows, lambda row: (row[0], tuple(t for t in row[1] if t[0] not in fields))
    ):
        cases = tuple(run)
        if len(cases) == 1:
            result.extend(cases)
            continue
        valid = set()
        for _, tests in cases:
            limits = dict(tests)
            valid.update(
                p
                for p in domain
                if all(
                    f not in limits or v in limits[f]
                    for f, v in zip(fields, p[:3], strict=True)
                )
            )
        levels = [{p[i] for p in valid} for i in range(len(axes))]
        for indexes in (idx for n in range(5) for idx in combinations(range(4), n)):
            if any(
                all(p[i] in levels[i] for i in indexes)
                for p in domain
                if p not in valid
            ):
                continue
            shape = ((axes[i], tuple(sorted(levels[i]))) for i in indexes)
            result.append((slot, tuple(sorted((*common, *shape)))))
            break
        else:
            result.extend(cases)
    return tuple(result)


def condition(field: int, values: set[int]) -> str:
    if len(values) == 1:
        value = next(iter(values))
        if field == MOD:
            return "state.r#mod == 3" if value else "state.r#mod != 3"
        return f"{READ[field]} == {value}"
    if values == set(range(len(values))):
        return f"{READ[field]} < {len(values)}"
    return f"matches!({READ[field]}, {' | '.join(map(str, sorted(values)))})"


def pair_condition(valid: set[Key], invalid: set[Key]) -> str | None:
    for i, j in combinations(range(len(FIELDS)), 2):
        allowed = {(k[i], k[j]) for k in valid}
        denied = {(k[i], k[j]) for k in invalid}
        if not allowed.isdisjoint(denied):
            continue
        negative = len(denied) <= len(allowed)
        pairs = denied if negative else allowed
        if len(pairs) == 1:
            a, b = next(iter(pairs))
            test = f"({condition(i, {a})} && {condition(j, {b})})"
        else:
            pattern = " | ".join(f"({a}, {b})" for a, b in sorted(pairs))
            test = f"matches!(({READ[i]}, {READ[j]}), {pattern})"
        return f"!{test}" if negative else test
    return None


def dense_form(
    slots: dict[Key, int], levels: list[set[int]]
) -> tuple[list[int], list[str]] | None:
    count = len(set(slots.values()))
    axes = [
        i
        for i in (W, VL, MOD, PREFIX, B, U)
        if len(levels[i]) > 1 and max(levels[i]) - min(levels[i]) + 1 == len(levels[i])
    ]
    for n in range(len(axes) + 1):
        for fields in combinations(axes, n):
            if prod(len(levels[i]) for i in fields) != count:
                continue
            # A dense coordinate and an instruction record must identify one another.
            pairs = {(tuple(k[i] for i in fields), slot) for k, slot in slots.items()}
            records = dict(pairs)
            if len(pairs) != count or len(records) != count:
                continue
            steps = [sorted(levels[i], reverse=i == MOD) for i in fields]
            order = [records[point] for point in product(*steps)]
            terms = []
            for j, i in enumerate(fields):
                value = "state.r#mod != 3" if i == MOD else READ[i]
                term = f"u16::from({value})"
                if low := min(levels[i]):
                    term = f"({term} - {low})"
                if (stride := prod(map(len, steps[j + 1 :]))) != 1:
                    term = f"{stride} * {term}"
                terms.append(term)
            return order, terms
    return None


def select(rows: tuple[Row, ...]) -> tuple[str, tuple[int, ...]] | None:
    raw = {}
    for slot, tests in rows:
        limits = dict(tests)
        for key in product(*(limits.get(name, range(n)) for name, n in FIELDS.items())):
            raw.setdefault(key, slot)

    forms: dict[Key, int | None] = {}
    for key in product(*(range(n) for n in FIELDS.values())):
        point = (*key[:MOD], int(key[MOD] == 3), *key[MOD + 1 :])
        slot = raw.get(key)
        if forms.setdefault(point, slot) != slot:
            return None
    order: list[int] = []

    def expression(branch: tuple[str, str]) -> str:
        guard, value = branch
        return f"if {guard} {{ {value} }} else {{ 0 }}" if guard else value

    def emit(domain: set[Key], split: int | None) -> tuple[str, str] | None:
        slots = {k: slot for k in domain if (slot := forms[k]) is not None}
        if not slots:
            return "", "0"
        levels = [{k[i] for k in slots} for i in range(len(FIELDS))]
        checks = []
        for i, values in enumerate(levels):
            within = {k for k in domain if k[i] in values}
            if within != domain:
                checks.append(condition(i, values))
                domain = within

        layout = dense_form(slots, levels)
        if layout and (invalid := domain - slots.keys()):
            if guard := pair_condition(set(slots), invalid):
                checks.append(guard)
            else:
                layout = None
        if layout:
            sequence, terms = layout
            if sequence[0] in order:
                start = order.index(sequence[0])
                if order[start : start + len(sequence)] != sequence:
                    return None
            else:
                start = len(order)
                order.extend(sequence)
            expr = " + ".join(["first", *([str(start)] if start else []), *terms])
        elif split == PREFIX and len(levels[PREFIX]) > 1:
            arms = []
            for pp in sorted(levels[PREFIX]):
                branch = emit({k for k in domain if k[PREFIX] == pp}, B)
                if branch is None:
                    return None
                guard, value = branch
                pattern = f"{pp} if {guard}" if guard else str(pp)
                arms.append(f"{pattern} => {{ {value} }},")
            expr = f"match state.pp {{ {' '.join(arms)} _ => 0 }}"
        elif split is not None:
            # Register forms with embedded rounding can use L'L for the rounding mode.
            rounding = {k for k in domain if k[B] and k[MOD]}
            if not rounding or rounding == domain:
                return None
            yes, no = emit(rounding, None), emit(domain - rounding, None)
            if yes is None or no is None:
                return None
            expr = f"if state.bcrc != 0 && state.r#mod == 3 {{ {expression(yes)} }} else {{ {expression(no)} }}"
        else:
            return None
        return " && ".join(checks), expr

    body = emit(set(forms), PREFIX)
    if body is None or sorted(order) != sorted({slot for slot, _ in rows}):
        return None
    return expression(body), tuple(order)
