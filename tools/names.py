import json


def lookup(names: list[str], value: str, start: int = 0) -> str:
    names = [name.lower() for name in names]
    order = sorted(range(start, len(names)), key=names.__getitem__)
    offsets = [0]
    for name in names:
        offsets.append(offsets[-1] + len(name))
    assert len(set(names)) == len(names) and offsets[-1] <= 0xFFFF
    return f"""
    const NAMES:crate::names::Names=crate::names::Names{{
        text:{json.dumps("".join(names))},offsets:&{offsets},
    }};
    /// Looks up an assembly spelling, ignoring ASCII case.
    pub const fn from_name(name:&str)->Option<Self>{{
        match Self::NAMES.find(name,&{order}) {{
            Some(i)=>Some({value}),
            None=>None,
        }}
    }}
    """
