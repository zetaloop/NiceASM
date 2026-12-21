import re


def value(node: dict, variable: str, index: int) -> int:
    expr = node["value"]
    if node["_type"] == "Values.EquationValue":
        assert expr == variable
        (part,) = node["slice"]
        return index >> part["start"] & ((1 << part["width"]) - 1)
    parts = re.findall(r"'[01]+'|\w+\[\d+(?::\d+)?\]", expr)
    assert ":".join(parts) == expr
    result = 0
    for part in parts:
        if part.startswith("'"):
            literal = part.strip("'")
            result = result << len(literal) | int(literal, 2)
        else:
            m = re.fullmatch(r"(\w+)\[(\d+)(?::(\d+))?\]", part)
            assert m is not None and m[1] == variable
            end, start = int(m[2]), int(m[3] or m[2])
            width = end - start + 1
            result = result << width | (index >> start & ((1 << width) - 1))
    return result


def field_mask(entry: dict) -> int:
    mask = 0
    for part in entry["rangeset"]:
        mask |= ((1 << part["width"]) - 1) << part["start"]
    return mask


def register_fields(
    rows: list[dict],
    register: str,
    features: dict[str, int] | None = None,
    *,
    state: str = "AArch64",
) -> dict[str, int]:
    (reg,) = (r for r in rows if r.get("state") == state and r["name"] == register)
    result = {}
    for layout in reg["fieldsets"]:
        for entry in layout["values"]:
            mask = field_mask(entry)
            for f in [entry, *(a["field"] for a in entry.get("fields", ()))]:
                if f.get("name"):
                    result[f["name"]] = mask
            if features is not None:
                for alt in entry.get("fields", ()):
                    if name := alt["field"].get("name"):
                        test = alt["condition"]
                        assert test["name"] == "IsFeatureImplemented"
                        feature = test["arguments"][0]["value"].removeprefix("FEAT_")
                        features[feature] = features.get(feature, 0) | result[name]
    return result


def sync_fields(rows: list[dict], *, aarch32: bool = False) -> list[str]:
    lines = ["pub(super) mod sync {"]
    fields = {
        "SCTLR_EL1": ["EIS", "IESB"],
        "SCTLR2_EL1": ["NMEA"],
        "HCR_EL2": ["TGE"],
        "MDCR_EL2": ["TDE"],
        "HCRX_EL2": ["FnXS", "SCTLR2En"],
        "SCR_EL3": ["HXEn", "SCTLR2En", "EA", "NMEA"],
    }
    if aarch32:
        fields["SCTLR_EL1"].append("CP15BEN")
        fields["HCR_EL2"].append("E2H")
    else:
        fields["SCTLR_EL1"].append("EOS")
        fields["SCTLR2_EL1"].extend(["TEIS", "TEOS"])
        fields["SCR_EL3"].extend(["NS", "EEL2"])
    for reg, names in fields.items():
        bits = register_fields(rows, reg)
        for name in names:
            mask = bits[name]
            assert mask.bit_count() == 1
            lines.append(
                f"pub const {reg.split('_')[0]}_{name.upper()}:u32={mask.bit_length() - 1};"
            )
    return [*lines, "}"]
