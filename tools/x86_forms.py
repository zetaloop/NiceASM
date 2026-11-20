from functools import cache
from itertools import combinations, groupby, product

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
