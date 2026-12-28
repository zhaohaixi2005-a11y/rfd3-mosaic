"""Prepare two-sided cyclic and experimental dihedral poses for Mosaic.

Based on the public Khmelinskaia-Lab/RFdiffusion_interfaceseed initializer
(e429bab). See docs/rfd3_mosaic/HO_YEUNG_INITIALIZER_BSD_NOTICE.txt.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rfd3_mosaic.sampling_defaults import apply_c3_drag_defaults
from rfd3_mosaic.schema import UserDesignSpec, load_user_design
from rfd3_mosaic.schema.hoyeung_contig import (
    parse_fragment,
    validate_interface_fragments,
)
from rfd3_mosaic.structure.pdb import read_structure_atoms
from rfd3_mosaic.structure.selection import select_atoms

AUTHOR_COMMIT = "e429babbd32ba64394eb1039a3ff952c0f0560c9"
LHD101_INPUTS = frozenset(
    {
        "c4022c0ec09b9bee13bb281ee80d24ab6e28c6e93f0ebf5db317aa5af0c47a63",
        "2048eb976ad3dfa070b4aa78bd11376a9ce886193b1513d0996f266618161d82",
    }
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lhd101(path: Path):
    if digest(path) not in LHD101_INPUTS:
        raise ValueError(
            "Ho-Yeung preparation supports only the pinned public LHD101 interface"
        )
    keys, xyz = [], []
    for line in path.read_text().splitlines():
        if line.startswith("ATOM  "):
            keys.append((line[21], int(line[22:26]), line[12:16].strip()))
            xyz.append([float(line[i : i + 8]) for i in (30, 38, 46)])
    if len(keys) != 496 or len(set(keys)) != 496:
        raise ValueError("Unexpected LHD101 atom map")
    return keys, np.array(xyz, dtype=np.float32)


def read_interface_seed(path: Path, selectors):
    """Read the selected ranges on both sides, excluding intervening residues."""
    atoms = read_structure_atoms(path, mmcif_identifier_namespace="label")
    selected_ids: set[tuple[str, int, str]] = set()
    protein_residues = {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
    for selector in selectors:
        chain, start, end = parse_fragment(selector)
        selected = select_atoms(atoms, f"{chain}/{start}-{end}/*")
        for number in range(start, end + 1):
            residue = [a for a in selected if a.residue_number == number]
            if any(
                a.insertion_code
                or a.residue_name not in protein_residues
                or a.record_type != "ATOM"
                for a in residue
            ):
                raise ValueError(
                    "Selected seed must contain standard protein residues without insertion codes"
                )
            if not {"N", "CA", "C", "O"}.issubset({a.atom_name for a in residue}):
                raise ValueError(
                    f"Incomplete backbone in {chain}{number}; require N, CA, C, O"
                )
        selected_ids.update(
            (a.chain_id, a.residue_number, a.atom_name) for a in selected
        )
    selected = tuple(
        a for a in atoms if (a.chain_id, a.residue_number, a.atom_name) in selected_ids
    )
    keys = [(a.chain_id, a.residue_number, a.atom_name) for a in selected]
    if len(keys) != len(set(keys)):
        raise ValueError("Ambiguous duplicate seed atom identities")
    return keys, np.array([a.coordinate for a in selected], dtype=np.float32)


def xyz_rotation(degrees):
    x, y, z = np.deg2rad(degrees)
    cx, cy, cz = np.cos((x, y, z))
    sx, sy, sz = np.sin((x, y, z))
    return np.array(
        (
            (cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz),
            (cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz),
            (-sy, sx * cy, cx * cy),
        )
    )


def draw_geometry(
    key_xyz, rng, minimum, maximum, *, order=3, from_chain="B", to_chain="A"
):
    """Compute the initial placement using the geometry from ``sample_init``."""
    if type(order) is not int or order < 3:
        raise ValueError("Ho-Yeung preparation requires Cn with n >= 3")
    return _draw_cyclic_geometry(
        key_xyz,
        rng,
        minimum,
        maximum,
        order=order,
        from_chain=from_chain,
        to_chain=to_chain,
    )


def _draw_cyclic_geometry(
    key_xyz, rng, minimum, maximum, *, order, from_chain, to_chain
):
    keys, xyz = key_xyz
    angles = [rng.randint(-180, 180) for _ in range(3)]
    shift = rng.randint(20, 30)
    r = xyz_rotation(angles)
    rotated = np.einsum("nj,kj->nk", xyz, r.astype(np.float32))
    rotated[:, 0] += shift
    copies = np.stack(
        [
            np.einsum(
                "nj,kj->nk",
                rotated,
                xyz_rotation((0, 0, 360 / order * i)).astype(np.float32),
            )
            for i in range(order)
        ]
    )
    a = [i for i, (c, _, atom) in enumerate(keys) if c == to_chain and atom == "N"]
    b = [i for i, (c, _, atom) in enumerate(keys) if c == from_chain and atom == "N"]
    if not a or not b or from_chain == to_chain:
        raise ValueError("Expected N atoms from two different seed fragments")
    a0 = copies[0, a].mean(axis=0)
    d_plus = float(np.sqrt(np.sum((a0 - copies[1, b].mean(axis=0)) ** 2)))
    d_minus = float(np.sqrt(np.sum((a0 - copies[-1, b].mean(axis=0)) ** 2)))
    offset = -1 if d_plus < d_minus else 1  # source(k) -> target(k+offset).
    length = rng.randint(minimum, maximum)
    center = r @ xyz.astype(np.float64).mean(axis=0) + np.array((shift, 0, 0))
    radial = np.hypot(*center[:2])
    direction = (
        [float(center[0] / radial), float(center[1] / radial), 0.0]
        if radial
        else [1.0, 0.0, 0.0]
    )
    pose = {
        "radius": {"minimum": float(radial), "maximum": float(radial)},
        "axial_offset": {"minimum": float(center[2]), "maximum": float(center[2])},
        "radial_direction": direction,
        "orientation": {"method": "fixed", "rotation_deg": angles},
    }
    return {
        "rotation_deg": angles,
        "x_translation_angstrom": shift,
        "d_plus_angstrom": d_plus,
        "d_minus_angstrom": d_minus,
        "orbit_offset": offset,
        **(
            {"B_to_A_orbit_offset": offset}
            if (from_chain, to_chain) == ("B", "A")
            else {}
        ),
        "linker_length": length,
        "initial_pose": pose,
        "coordinates": copies,
    }


def _interface_path(segments, fixed):
    """Order explicit links by connectivity, including unsorted expanded YAML."""
    by_source = {link["from_selector"]: link for link in segments}
    starts = set(by_source) - {link["to_selector"] for link in segments}
    message = "Expected one open N-to-C path through every jointly fixed fragment"
    if len(starts) != 1 or len(by_source) != len(segments):
        raise ValueError(message)
    selectors = [starts.pop()]
    ordered = []
    while selectors[-1] in by_source:
        link = by_source.pop(selectors[-1])
        ordered.append(link)
        selectors.append(link["to_selector"])
    if (
        by_source
        or len(set(selectors)) != len(selectors)
        or set(selectors) != {c["selector"] for c in fixed}
    ):
        raise ValueError(message)
    bridge = validate_interface_fragments([parse_fragment(s) for s in selectors])
    for index, link in enumerate(ordered):
        if index != bridge and link["orbit_offset"] != 0:
            raise ValueError("Within-side linkers require orbit_offset=0")
    return ordered, selectors, bridge


def _linker_bounds(segments):
    """Each tie group gets one draw from the intersection of its bounds."""
    groups = []
    bounds = {}
    for index, segment in enumerate(segments):
        group = segment.get("tie_group", index)
        groups.append(group)
        length = segment["length"]
        if isinstance(length, int):
            low = high = length
        else:
            low, high = length["minimum"], length["maximum"]
        if len(segments) > 1 and low < 1:
            raise ValueError("Discontinuous interface linkers require positive lengths")
        if group in bounds:
            low = max(low, bounds[group][0])
            high = min(high, bounds[group][1])
        if low > high:
            raise ValueError(f"No common linker length for tie_group {group!r}")
        bounds[group] = (low, high)
    return groups, bounds


def _scope(design: UserDesignSpec, *, dihedral=False):
    payload = design.model_dump(mode="json", exclude_none=True)
    segments = payload["generation"]
    fixed = [s for s in payload["constraints"] if s["kind"] == "fixed_xyz"]
    if (
        not isinstance(payload["symmetry"], str)
        or re.fullmatch(
            r"D[1-9][0-9]*" if dihedral else r"C[1-9][0-9]*", payload["symmetry"]
        )
        is None
        or int(payload["symmetry"][1:]) < (2 if dihedral else 3)
        or payload.get("task") != "preserve_supplied_geometry"
        or not segments
        or (dihedral and len(segments) != 1)
        or any(link["kind"] != "between" for link in segments)
        or len(fixed) != len(segments) + 1
        or not fixed[0].get("coupling_group")
        or any(c.get("coupling_group") != fixed[0]["coupling_group"] for c in fixed)
    ):
        raise ValueError(
            "Expected "
            + (
                "Dn (n >= 2), two jointly fixed protein fragments and one directed linker"
                if dihedral
                else "Cn (n >= 3), one jointly fixed two-sided interface and a single linker path"
            )
        )
    payload["generation"], selectors, bridge = _interface_path(segments, fixed)
    if design.components or design.finite_orbit_action or design.conditioning.ligands:
        raise ValueError("Ho-Yeung preparation supports one pure-protein seed orbit")
    sampling = payload["sampling"]
    supported_backend = (
        sampling["execution_backend"],
        sampling["representative_hidden_policy"],
    ) in {
        ("explicit_all_copy", "independent"),
        ("representative_monomer", "decoder_dependencies"),
    }
    legacy_mobility = any(
        c.get("pose", {}).get("mode", "fixed") != "fixed" for c in fixed
    )
    # Apply the default during random pose preparation only. Preserve
    # explicit overrides and the settings of previously prepared tasks.
    if "enable_rigid_drag" not in design.sampling.model_fields_set:
        sampling["enable_rigid_drag"] = (
            supported_backend
            and not sampling["low_memory_mode"]
            and not legacy_mobility
        )
    # Resolve after pose preparation enables drag, while still distinguishing
    # user choices from values populated by the schema's historical defaults.
    requested_sampling = design.sampling.model_dump(
        mode="json", exclude_unset=True, exclude_none=True
    )
    requested_sampling["enable_rigid_drag"] = sampling["enable_rigid_drag"]
    sampling.update(
        apply_c3_drag_defaults(requested_sampling, symmetry=payload["symmetry"])
    )
    if dihedral or sampling["enable_rigid_drag"]:
        if not supported_backend:
            raise ValueError(
                "Use explicit_all_copy with independent or representative_monomer with decoder_dependencies"
            )
        if legacy_mobility:
            raise ValueError(
                "Use fixed interface groups. Legacy pose mobility cannot be combined with Dn or drag"
            )
    if sampling.get("initial_poses") or sampling.get("scaffold_artifact"):
        raise ValueError(
            "Multi-seed pose and complete scaffold modes are not supported here"
        )
    return payload, selectors, bridge


def prepare_hoyeung_poses(config: Path, output: Path, *, count: int, seed: int):
    """Prepare every draw, without scoring, deduplication, or replacement."""
    return _prepare_poses(config, output, count=count, seed=seed, dihedral=False)


def prepare_dihedral_poses(
    config: Path, output: Path, *, count: int, seed: int, axial_offset: float
):
    """Experimental Dn geometry with two cyclic seed-connected components.

    Initialization leaves the interface between the two cyclic components
    unspecified. Assess their contacts and connectivity after generation.
    """
    if not math.isfinite(axial_offset) or axial_offset < 0:
        raise ValueError("Dihedral axial offset must be finite and nonnegative")
    return _prepare_poses(
        config,
        output,
        count=count,
        seed=seed,
        dihedral=True,
        axial_offset=axial_offset,
    )


def draw_dihedral_geometry(
    key_xyz,
    rng,
    minimum,
    maximum,
    *,
    order,
    from_chain="B",
    to_chain="A",
    axial_offset=None,
):
    """Expand one rigid seed under the compiler's exact proper-rotation registry."""
    from rfd3_mosaic.geometry.symmetry_registry import build_dihedral_registry

    if type(order) is not int or order < 2:
        raise ValueError("Experimental dihedral preparation requires n >= 2")
    trial = _draw_cyclic_geometry(
        key_xyz,
        rng,
        minimum,
        maximum,
        order=order,
        from_chain=from_chain,
        to_chain=to_chain,
    )
    registry = build_dihedral_registry(order, secondary_axis=(1.0, 0.0, 0.0))
    master = trial["coordinates"][0].astype(np.float64)
    if axial_offset is not None:
        if not math.isfinite(axial_offset) or axial_offset < 0:
            raise ValueError("Dihedral axial offset must be finite and nonnegative")
        original = trial["initial_pose"]["axial_offset"]["minimum"]
        master[:, 2] += axial_offset - original
        trial["initial_pose"]["axial_offset"] = {
            "minimum": axial_offset,
            "maximum": axial_offset,
        }
        trial["dihedral_axial_offset_angstrom"] = axial_offset
    trial["coordinates"] = np.stack(
        [
            master @ registry.transforms[name][:3, :3].T
            + registry.transforms[name][:3, 3]
            for name in registry.transform_ids
        ]
    )
    trial["transform_ids"] = list(registry.transform_ids)
    trial["seed_contact_components"] = [
        list(range(order)),
        list(range(order, 2 * order)),
    ]
    return trial


def _prepare_poses(
    config: Path,
    output: Path,
    *,
    count: int,
    seed: int,
    dihedral: bool,
    axial_offset=None,
):
    if not 1 <= count <= 4096 or seed < 0:
        raise ValueError("Require 1 <= count <= 4096 and seed >= 0")
    design = load_user_design(config)
    template, selectors, bridge = _scope(design, dihedral=dihedral)
    groups, bounds = _linker_bounds(template["generation"])
    bridge_group = groups[bridge]
    minimum, maximum = bounds[bridge_group]
    key_xyz = read_interface_seed(design.input, selectors)
    order = int(template["symmetry"][1:])
    source, target = selectors[bridge : bridge + 2]
    from_chain, to_chain = parse_fragment(source)[0], parse_fragment(target)[0]
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    suffix = "".join(design.input.suffixes).lower()
    seed_path = output / (
        "7mwr_interface.pdb"
        if digest(design.input) in LHD101_INPUTS
        else "interface_seed" + suffix
    )
    seed_path.write_bytes(design.input.read_bytes())
    input_sha = digest(seed_path)
    if input_sha != digest(design.input):
        raise ValueError("Copied seed failed input digest")
    plan = {
        "mode": "experimental_dihedral_cyclic_subgroup"
        if dihedral
        else "hoyeung_lhd101_c3"
        if input_sha in LHD101_INPUTS
        and order == 3
        and selectors == ["B211-241", "A165-194"]
        else "hoyeung_interface_cn",
        "symmetry": template["symmetry"],
        "from_selector": source,
        "to_selector": target,
        "source_commit": AUTHOR_COMMIT,
        "source_input_sha256": input_sha,
        "template_sha256": digest(config),
        "requested_count": count,
        "pairing_convention": f"{from_chain}(k) to {to_chain}(k+offset)",
        "rng_convention": "separate Python random.Random(base seed + index) per design",
        "pose_scope": "one draw per design",
        "drag_enabled": template["sampling"]["enable_rigid_drag"],
        "execution_backend": template["sampling"]["execution_backend"],
        "atom_order": key_xyz[0],
        "attempts": [],
    }
    if len(selectors) > 2:
        plan.update(fragment_selectors=selectors, bridge_index=bridge)
    if dihedral:
        plan.update(
            mode="experimental_dihedral_cyclic_subgroup",
            scientific_scope="Dn geometric generation only; two seed-connected cyclic components; inter-component binding is not specified",
            representative_hidden_policy=template["sampling"][
                "representative_hidden_policy"
            ],
            seed_contact_component_count=2,
        )
    path = output / "pose_tasks.json"
    with (output / "attempts.jsonl").open("x") as ledger:
        for idx in range(count):
            draw_seed = seed + idx
            row: dict[str, Any] = {"index": idx, "pose_seed": draw_seed}
            try:
                draw = draw_dihedral_geometry if dihedral else draw_geometry
                rng = random.Random(draw_seed)
                trial = draw(
                    key_xyz,
                    rng,
                    minimum,
                    maximum,
                    order=order,
                    from_chain=from_chain,
                    to_chain=to_chain,
                    **({"axial_offset": axial_offset} if dihedral else {}),
                )
                xyz = trial.pop("coordinates")
                row.update(trial)
                data = json.loads(json.dumps(template))
                # Keep the historical bridge draw first. Only that link crosses
                # between adjacent copies. Freeze all lengths for exact replay.
                lengths = {bridge_group: trial["linker_length"]}
                for link, group in zip(data["generation"], groups, strict=True):
                    if group not in lengths:
                        lengths[group] = rng.randint(*bounds[group])
                    length = lengths[group]
                    link["length"] = {"minimum": length, "maximum": length}
                data["generation"][bridge]["orbit_offset"] = trial["orbit_offset"]
                if len(groups) > 1:
                    row["linker_lengths"] = [lengths[g] for g in groups]
                data["sampling"].update(
                    initial_pose=trial["initial_pose"],
                    designs=1,
                    seed=template["sampling"]["seed"] + idx,
                )
                data["sampling"].pop("replicates_per_pose", None)
                task_name = f"{design.name}-hy-{idx:04d}"
                data.update(name=task_name, input=str(seed_path))
                if data.get("output"):
                    data["output"]["campaign"] = task_name
                UserDesignSpec.model_validate(data)
                folder = output / f"trial-{idx:04d}"
                folder.mkdir()
                task = folder / "mosaic.yaml"
                task.write_text(yaml.safe_dump(data, sort_keys=False))
                coords = folder / "expected_pre_model_seed.npy"
                np.save(coords, xyz, allow_pickle=False)
                row.update(
                    status="staged",
                    task=str(task),
                    task_sha256=digest(task),
                    coordinates_sha256=digest(coords),
                )
            except (OSError, TypeError, ValueError) as err:
                row.update(status="failed", reason=f"{type(err).__name__}: {err}")
            plan["attempts"].append(row)
            ledger.write(json.dumps(row, allow_nan=False) + "\n")
            ledger.flush()
    path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    return plan
