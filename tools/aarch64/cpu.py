import json
from pathlib import Path

type Group = frozenset[str]
type Rule = tuple[Group, str]


def groups(expr: dict, *, premise: bool = True) -> list[Group]:
    """Alternatives of positive feature or revision premises."""
    if expr["_type"] == "AST.Identifier":
        return [frozenset([expr["value"]])]
    if expr.get("op") not in {"||", "&&"}:
        return [] if premise else [frozenset()]
    left = groups(expr["left"], premise=premise)
    right = groups(expr["right"], premise=premise)
    if expr["op"] == "||":
        return left + right
    return [a | b for a in left for b in right]


def closure(seed: Group, rules: set[Rule]) -> Group:
    known = set(seed)
    while True:
        size = len(known)
        for required, result in rules:
            if required <= known:
                known.add(result)
        if size == len(known):
            return frozenset(known)


def dependencies(
    parameters: list[dict],
) -> tuple[list[str], set[Rule], set[tuple[str, str]]]:
    names = {p["name"] for p in parameters}
    features = {name for name in names if name.startswith("FEAT_")}
    versions = names - features
    # Arm ARM A1.5 and A2: these extensions require the SIMD register file.
    rules: set[Rule] = {
        (frozenset([f"FEAT_{name}"]), "FEAT_AdvSIMD")
        for name in ("Crypto", "BF16", "DotProd", "I8MM", "RDM")
    }
    revisions: set[Rule] = set()
    guarded = set()
    exclusions: set[tuple[str, str]] = set()

    def add(given: Group, expr: dict):
        if expr.get("op") == "&&":
            add(given, expr["left"])
            add(given, expr["right"])
            return
        if not given <= names:
            return
        if expr.get("op") == "!" and len(given) == 1 and given <= features:
            other = expr["expr"].get("value")
            if other in features:
                (name,) = given
                exclusions.update(((name, other), (other, name)))
            return
        choices = groups(expr, premise=False)
        if len(choices) == 1:
            for name in choices[0] & versions:
                revisions.add((given, name))
        if given & features and all(
            choice and choice <= features for choice in choices
        ):
            guarded.add((given, tuple(choices)))

    for p in parameters:
        for condition in p["constraints"]:
            if condition.get("op") not in {"==>", "<=>"}:
                continue
            a, b = condition["left"], condition["right"]
            for given in groups(a):
                add(given, b)
            if condition["op"] == "<=>":
                for given in groups(b):
                    add(given, a)
    # A version can discharge its own guard, but cannot enable unrelated extensions.
    while True:
        before = len(rules)
        for required, choices in guarded:
            seed = required & features
            if required - seed and not required <= closure(seed, revisions | rules):
                continue
            common = (
                choices[0]
                if len(choices) == 1
                else frozenset.intersection(
                    *(closure(seed | c, rules) for c in choices)
                )
            )
            rules.update((seed, name) for name in common - seed)
        if len(rules) == before:
            return sorted(features), rules, exclusions


def generate(source: Path, output: Path) -> None:
    names, rules, exclusions = dependencies(
        json.loads(source.read_bytes())["parameters"]
    )
    ids = {name: i for i, name in enumerate(names)}
    offsets = [0]
    implied = []
    single = {name: closure(frozenset([name]), rules) for name in names}
    for name in names:
        implied.extend(sorted(ids[f] for f in single[name]))
        offsets.append(len(implied))
    conflicts = []
    for name in names:
        others = sorted({ids[b] for a, b in exclusions if a in single[name]})
        if others:
            conflicts.append(
                f"Self({ids[name]})=>&[{','.join(f'Self({i})' for i in others)}],"
            )
    assert offsets[-1] < 65536
    combined = sorted(
        (sorted(ids[f] for f in given), ids[target])
        for given, target in rules
        if len(given) > 1 and all(target not in single[v] for v in given)
    )
    lines = [
        "#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)] pub struct Feature(pub(super) u16);",
        "impl Feature {",
        *(
            f"pub const {name.removeprefix('FEAT_').upper()}:Self=Self({i});"
            for name, i in ids.items()
        ),
        f"pub fn all()->impl ExactSizeIterator<Item=Self>{{(0..{len(names)}).map(Self)}}",
        "pub(super) fn excludes(self)->&'static [Self]{match self{",
        *conflicts,
        "_=>&[],}}",
        "pub const fn name(self)->&'static str{match self.0{",
        *(f'{i}=>"{name}",' for name, i in ids.items()),
        "_=>unreachable!(),}}}",
        f"pub(super) const WORDS:usize={(len(names) + 63) // 64};",
        f"pub(super) static OFFSETS:[u16;{len(offsets)}]={offsets};",
        "pub(super) static IMPLIED:&[Feature]=&["
        + ",".join(f"Feature({i})" for i in implied)
        + " ];",
        "pub(super) static COMBINED:&[(&[Feature],Feature)]=&[",
        *(
            "(&[" + ",".join(f"Feature({i})" for i in given) + f"],Feature({target})),"
            for given, target in combined
        ),
        "];",
    ]
    output.write_text("\n".join(lines) + "\n")
