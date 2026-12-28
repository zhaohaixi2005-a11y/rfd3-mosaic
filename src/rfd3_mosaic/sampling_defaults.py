"""Measured defaults for the supported C3 rigid-drag workflow."""

from collections.abc import Mapping
from typing import Any

from pydantic import TypeAdapter, ValidationError

_BOOLEAN = TypeAdapter(bool)

C3_DRAG_DEFAULTS = {
    "mosaic_denoiser_backend": "padded",
    "mosaic_network_precision": "bf16-mixed",
    "cache_static_atom_pair_bias": False,
    "drag_schedule": "early_stop",
    "drag_pair_pooling": "full",
    "drag_transport": "none",
}


def _boolean_setting(value: object) -> bool | None:
    """Use the public schema's coercion without rewriting explicit values."""
    try:
        return _BOOLEAN.validate_python(value)
    except ValidationError:
        # Leave invalid values for the owning schema to report by field name.
        return None


def apply_c3_drag_defaults(
    sampling: Mapping[str, Any], *, symmetry: object
) -> dict[str, Any]:
    """Fill omitted options; preserve explicit settings and static/Native tasks.

    The GPU acceptance covers C3 full-noise, standard-memory all-copy and
    representative decoder-dependency inference.
    Other geometries and execution modes retain their established defaults.
    A saved, fully resolved experiment never acquires a new protocol on replay.
    """
    result = dict(sampling)
    if isinstance(symmetry, Mapping):
        symmetry = symmetry.get("id")
    elif not isinstance(symmetry, str):
        symmetry = getattr(symmetry, "id", None)
    drag = result.get(
        "enable_rigid_drag", result.get("enable_hoyeung_rigid_drag", False)
    )
    eligible = (
        symmetry == "C3"
        and _boolean_setting(drag) is True
        and result.get("preset", "exact_mosaic") == "exact_mosaic"
        and _boolean_setting(result.get("low_memory_mode", False)) is False
        and result.get("scaffold_artifact") is None
        and (
            result.get("execution_backend", "explicit_all_copy") == "explicit_all_copy"
            or (
                result.get("execution_backend") == "representative_monomer"
                and result.get("representative_hidden_policy") == "decoder_dependencies"
            )
        )
    )
    if not eligible:
        return result

    # A legacy cache or an explicit legacy network remains an intentional
    # choice. Only omitted network choices adopt the measured padded preset.
    result.setdefault("drag_schedule", C3_DRAG_DEFAULTS["drag_schedule"])
    if _boolean_setting(result.get("cache_static_atom_pair_bias")) is True:
        return result
    backend = result.setdefault(
        "mosaic_denoiser_backend", C3_DRAG_DEFAULTS["mosaic_denoiser_backend"]
    )
    if backend == "padded":
        for name, value in C3_DRAG_DEFAULTS.items():
            result.setdefault(name, value)
    return result


def interface_seed_symmetry(payload: Mapping[str, Any]) -> str | None:
    """Recognize the single-orbit interface-seed C3 format without guessing."""
    seed = payload.get("interface_seed")
    if not isinstance(seed, Mapping):
        return None
    symmetry = seed.get("symmetry", {})
    if not isinstance(symmetry, Mapping):
        return None
    transforms = symmetry.get("transform_sets", {})
    orbits = symmetry.get("orbits", {})
    if not isinstance(transforms, Mapping) or not isinstance(orbits, Mapping):
        return None
    if len(transforms) != 1 or len(orbits) != 1:
        return None
    name, transform = next(iter(transforms.items()))
    orbit = next(iter(orbits.values()))
    if (
        not isinstance(transform, Mapping)
        or not isinstance(orbit, Mapping)
        or transform.get("type") != "cyclic"
        or transform.get("order") != 3
        or orbit.get("transform_set") != name
        or len(orbit.get("master_groups", ())) != 1
    ):
        return None
    return "C3"
