import json


def index(names: list[str], start: int) -> tuple[int, list[int], list[int]]:
    size = len(names) - start
    buckets = (size + 2) // 3
    for base in range(131, 1 << 32):
        groups: list[list[tuple[int, int]]] = [[] for _ in range(buckets)]
        for i in range(start, len(names)):
            h = 0
            for byte in names[i].encode("ascii"):
                h = (h * base + byte) & 0xFFFFFFFF
            h = (h * 0x9E3779B9) & 0xFFFFFFFF
            groups[h * buckets >> 32].append(((h << 16 & 0xFFFFFFFF) | (h >> 16), i))
        slots = [-1] * size
        factors = [0] * buckets
        # Place the largest buckets first, using one multiplier per bucket.
        for j in sorted(range(buckets), key=lambda j: -len(groups[j])):
            group = groups[j]
            if len({h for h, _ in group}) != len(group):
                break
            for d in range(1, 1 << 16):
                out = [((h * d) & 0xFFFFFFFF) * size >> 32 for h, _ in group]
                if len(set(out)) == len(group) and all(slots[k] < 0 for k in out):
                    factors[j] = d
                    for k, (_, i) in zip(out, group, strict=True):
                        slots[k] = i
                    break
            else:
                break
        else:
            return base, slots, factors
    raise ValueError("Cannot place assembly names in the lookup table")


def storage(names: list[str]) -> str:
    offsets = [0]
    for name in names:
        offsets.append(offsets[-1] + len(name.encode()))
    bits = 16 if offsets[-1] <= 0xFFFF else 32
    return f"""
    #[inline]
    const fn spelling_at(i: usize) -> &'static str {{
        const TEXT: &str = {json.dumps("".join(names))};
        static OFFSETS: [u{bits}; {len(offsets)}] = {offsets};
        TEXT.split_at(OFFSETS[i+1] as usize).0.split_at(OFFSETS[i] as usize).1
    }}
    """


def lookup(
    names: list[str], value: str, start: int = 0, *, uppercase: bool = False
) -> str:
    names = [name.lower() for name in names]
    assert len(set(names)) == len(names)
    base, slots, factors = index(names, start)
    return f"""
    {storage([n.upper() for n in names] if uppercase else names)}
    /// Looks up a name, ignoring ASCII case.
    pub const fn from_name(name:&str)->Option<Self>{{
        match crate::names::candidate(name,&{slots},&{factors},{base},{max(map(len, names))}) {{
            Some(i) if name.eq_ignore_ascii_case(Self::spelling_at(i as usize))=>Some({value}),
            _=>None,
        }}
    }}
    """
