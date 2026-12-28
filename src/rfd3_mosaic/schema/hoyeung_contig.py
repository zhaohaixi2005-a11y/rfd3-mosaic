"""Lower a two-sided Ho-Yeung interface contig into the public schema."""

import re
from collections.abc import Sequence
from itertools import pairwise

_FRAGMENT = re.compile(r"([A-Za-z]+)([1-9][0-9]*)(?:-([1-9][0-9]*))?")
_LENGTH = re.compile(r"([1-9][0-9]*)(?:-([1-9][0-9]*))?")
_CHAIN_ALIASES = {"X": "A", "Y": "B"}


def parse_fragment(selector: str) -> tuple[str, int, int]:
    """Parse one inclusive range, leaving explicit chain identifiers unchanged."""
    match = _FRAGMENT.fullmatch(selector)
    if match is None:
        raise ValueError(f"Invalid contig fragment: {selector!r}")
    chain, first, last = match.groups()
    start, end = int(first), int(last or first)
    if start > end:
        raise ValueError(f"contig fragment range is reversed: {selector!r}")
    return chain, start, end


def validate_interface_fragments(fragments: Sequence[tuple[str, int, int]]) -> int:
    """Return the zero-based index of the sole cross-chain linker in sequence order."""
    crossings = [
        i for i, (left, right) in enumerate(pairwise(fragments)) if left[0] != right[0]
    ]
    if len(crossings) != 1:
        raise ValueError(
            "contig requires two different protein chains with exactly one chain transition"
        )
    # Sort only for overlap detection. The declared order determines connectivity.
    for (chain, _, end), (other, start, _) in pairwise(sorted(fragments)):
        if chain == other and start <= end:
            raise ValueError(f"contig fragments overlap at {chain}{start}")
    return crossings[0]


def _linker_length(token: str) -> dict[str, int]:
    length = _LENGTH.fullmatch(token)
    if length is None:
        raise ValueError("contig linker must be a positive length or min-max range")
    low = int(length.group(1))
    high = int(length.group(2) or length.group(1))
    if low > high:
        raise ValueError("contig linker range is reversed")
    return {"minimum": low, "maximum": high}


def expand_interface_contig(value: object) -> object:
    if not isinstance(value, dict) or value.get("contig") is None:
        return value
    raw = value["contig"]
    if not isinstance(raw, str):
        raise ValueError("contig must be one string: Y211-241/70-100/X165-194")
    text = raw.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    parts = [part.strip() for part in text.split("/")]
    if len(parts) < 3 or len(parts) % 2 == 0:
        raise ValueError(
            "contig requires fragment/linker/fragment with an explicit linker "
            "between every pair of successive fragments"
        )
    fragments = []
    for part in parts[::2]:
        chain, start, end = parse_fragment(part)
        fragments.append((_CHAIN_ALIASES.get(chain, chain), start, end))
    crossing = validate_interface_fragments(fragments)
    selectors = [f"{chain}{start}-{end}" for chain, start, end in fragments]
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
            "from_selector": selectors[i],
            "to_selector": selectors[i + 1],
            "orbit_offset": "nearest_adjacent" if i == crossing else 0,
            "length": _linker_length(token),
        }
        for i, token in enumerate(parts[1::2])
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
