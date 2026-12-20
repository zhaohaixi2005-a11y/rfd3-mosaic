"""Lower the two-fragment Ho-Yeung input shorthand into the public schema."""

import re

_FRAGMENT = re.compile(r"([A-Za-z]+)([1-9][0-9]*)(?:-([1-9][0-9]*))?")
_LENGTH = re.compile(r"([1-9][0-9]*)(?:-([1-9][0-9]*))?")


def expand_interface_contig(value: object) -> object:
    if not isinstance(value, dict) or value.get("contig") is None:
        return value
    raw = value["contig"]
    if not isinstance(raw, str):
        raise ValueError("contig must be one string: Y211-241/70-100/X165-194")
    text = raw.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    parts = text.split("/")
    if len(parts) != 3:
        raise ValueError(
            "contig requires exactly fragment/linker/fragment; chain breaks and terminal extensions are not supported"
        )
    selectors = []
    chains = []
    for part in (parts[0], parts[2]):
        match = _FRAGMENT.fullmatch(part.strip())
        if match is None:
            raise ValueError(f"Invalid contig fragment: {part!r}")
        chain, start, end = match.groups()
        chain = {"X": "A", "Y": "B"}.get(chain, chain)
        end = end or start
        if int(start) > int(end):
            raise ValueError("contig fragment range is reversed")
        chains.append(chain)
        selectors.append(f"{chain}{start}-{end}")
    if chains[0] == chains[1]:
        raise ValueError("contig requires two different protein chains")
    length = _LENGTH.fullmatch(parts[1].strip())
    if length is None:
        raise ValueError("contig linker must be a positive length or min-max range")
    low = int(length.group(1))
    high = int(length.group(2) or length.group(1))
    if low > high:
        raise ValueError("contig linker range is reversed")
    for key in (
        "generation",
        "constraints",
        "components",
        "ports",
        "interfaces",
        "connections",
        "finite_orbit_action",
    ):
        if value.get(key):
            raise ValueError(
                f"contig cannot be combined with {key}; specify the connection once"
            )
    if value.get("task", "preserve_supplied_geometry") != "preserve_supplied_geometry":
        raise ValueError("interface contig requires task=preserve_supplied_geometry")
    symmetry = value.get("symmetry")
    if (
        not isinstance(symmetry, str)
        or re.fullmatch(r"C[1-9][0-9]*", symmetry) is None
        or int(symmetry[1:]) < 3
    ):
        raise ValueError("Ho-Yeung interface contig currently requires Cn with n >= 3")
    result = dict(value)
    result.pop("contig")
    result["task"] = "preserve_supplied_geometry"
    result["generation"] = [
        {
            "kind": "between",
            "from_selector": selectors[0],
            "to_selector": selectors[1],
            "orbit_offset": "nearest_adjacent",
            "length": {"minimum": low, "maximum": high},
        }
    ]
    result["constraints"] = [
        {
            "kind": "fixed_xyz",
            "selector": selector,
            "coupling_group": "supplied_interface",
        }
        for selector in sorted(selectors)
    ]
    return result
