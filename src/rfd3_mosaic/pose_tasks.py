"""Prepare distinct, reproducible task inputs without running diffusion.

The distance spectrum is invariant to overall rigid motion and copy labels.
It is a conservative descriptor, not an RMSD alignment or a complete shape
invariant: different shapes (including mirror images) can share a spectrum.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rfd3_mosaic.compile import (
    _rotation_matrix_quaternion_xyzw,
    build_master_group_transforms,
)
from rfd3_mosaic.design_compiler import lower_user_design
from rfd3_mosaic.output.standalone import compile_standalone
from rfd3_mosaic.pose_ensemble import _joint_sample_overrides
from rfd3_mosaic.pose_optimizer import _evaluation_from_manifest, _write_assembly
from rfd3_mosaic.sampling_plan import compile_sampling_plan, pose_plan_is_stochastic
from rfd3_mosaic.schema import UserDesignSpec, load_user_design
from rfd3_mosaic.structure import read_structure_atoms


def pose_distance_spectrum(coordinates: np.ndarray, groups: list[str]) -> np.ndarray:
    """Sorted distances between CA atoms in different rigid seed instances."""
    xyz = np.asarray(coordinates, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(groups) != len(xyz):
        raise ValueError("Pose coordinates and rigid-group identities disagree")
    if not np.isfinite(xyz).all():
        raise ValueError("Pose coordinates must be finite")
    if len(xyz) > 4096:
        raise ValueError("Pose spectrum supports at most 4096 seed CA atoms")
    labels = np.asarray(groups)
    distances = [
        np.linalg.norm(
            xyz[index + 1 :][labels[index + 1 :] != group] - xyz[index], axis=1
        )
        for index, group in enumerate(groups)
    ]
    spectrum = np.sort(np.concatenate(distances)) if distances else np.empty(0)
    if not spectrum.size:
        raise ValueError("Pose diversity requires at least two rigid seed instances")
    return spectrum


def spectrum_distance(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape or not left.size:
        raise ValueError("Cannot compare pose spectra with different atom counts")
    return float(np.sqrt(np.mean(np.square(left - right))))


def _rotation_xyz_degrees(rotation: Any) -> list[float]:
    """Invert the compiler's Rz @ Ry @ Rx convention, including gimbal lock."""
    matrix = np.asarray(rotation, dtype=float)
    y = math.asin(float(np.clip(-matrix[2, 0], -1.0, 1.0)))
    if abs(math.cos(y)) > 1e-8:
        x = math.atan2(matrix[2, 1], matrix[2, 2])
        z = math.atan2(matrix[1, 0], matrix[0, 0])
    else:
        x = math.atan2(-matrix[1, 2], matrix[1, 1])
        z = 0.0
    return np.degrees([x, y, z]).tolist()


def _freeze_pose(design: UserDesignSpec, samples: dict[str, Any]) -> UserDesignSpec:
    payload = design.model_dump(mode="json", exclude_none=True)
    sampling = payload["sampling"]
    sampling.pop("replicates_per_pose", None)
    sampling.pop("initial_pose", None)
    sampling.pop("initial_poses", None)
    poses = {}
    for group, sample in samples.items():
        radius = sample["sampled_radius"]
        axial = sample["sampled_axial_offset"]
        poses[group] = {
            "seed": sample["random_seed"],
            "radius": {"minimum": radius, "maximum": radius},
            "axial_offset": {"minimum": axial, "maximum": axial},
            "radial_direction": sample["radial_direction"],
            "orientation": {
                "method": "fixed",
                "rotation_deg": _rotation_xyz_degrees(sample["rotation_matrix"]),
            },
        }
    if design.sampling.initial_poses:
        # Compiler motion-group IDs differ from public coupling-group IDs.
        # Candidate construction assigns each declared group its own seed;
        # the compiler records that seed alongside the realized transform.
        remapped = {}
        for component, initial in design.sampling.initial_poses.items():
            matches = [
                group
                for group, sample in samples.items()
                if sample["random_seed"] == initial.seed
            ]
            if len(matches) != 1:
                raise ValueError(
                    "Cannot freeze an ambiguous component-to-motion-group mapping"
                )
            remapped[component] = poses[matches[0]]
        if len(remapped) != len(poses):
            raise ValueError(
                "Every sampled rigid group must have a public pose declaration"
            )
        sampling["initial_poses"] = remapped
    elif len(poses) == 1:
        sampling["initial_pose"] = next(iter(poses.values()))
    else:
        raise ValueError("Multiple seed groups require an explicit component graph")
    return UserDesignSpec.model_validate(payload)


def _compile_pose(
    design: UserDesignSpec,
    directory: Path,
    *,
    sample_overrides=None,
    include_identity: bool = False,
):
    directory.mkdir(parents=True)
    specification = directory / "assembly.yaml"
    proposal_samples = None
    if sample_overrides is not None:
        # Bind the sampled transform BEFORE public lowering resolves any
        # nearest_adjacent wiring. Applying overrides to an already lowered
        # graph could choose neighbours using a different, RNG-sampled pose.
        proposal_samples = {}
        lowered = lower_user_design(design)
        build_master_group_transforms(
            lowered.specification,
            base_directory=design.input.parent,
            sample_metadata=proposal_samples,
            sample_overrides=sample_overrides,
        )
        design = _freeze_pose(design, proposal_samples)
    _write_assembly(design, specification)
    outputs = compile_standalone(
        specification,
        directory / "compiled",
        base_directory=design.input.parent,
        strict_validation=False,
    )
    manifest = json.loads(outputs.manifest_path.read_text())
    if proposal_samples is not None:
        manifest["initialization_samples"] = proposal_samples
    mapping = json.loads(outputs.mapping_path.read_text())
    atoms = read_structure_atoms(
        outputs.structure_path, mmcif_identifier_namespace="label"
    )
    if len(atoms) != len(mapping["atom_mappings"]):
        raise ValueError("Compiled structure and atom mapping disagree")
    coordinates, groups = [], []
    for atom, record in zip(atoms, mapping["atom_mappings"], strict=True):
        if record["source"]["atom_name"] == "CA":
            coordinates.append(atom.coordinate)
            groups.append(record["instance"]["motion_group_instance_id"])
    compiled = (
        manifest,
        np.asarray(coordinates),
        groups,
        np.asarray([atom.coordinate for atom in atoms]),
    )
    # Historical campaign helpers unpack four values. Identity evidence is an
    # explicit addition for the new preparation/replay path, not an API break.
    if not include_identity:
        return compiled
    return (
        *compiled,
        {
            "atom_mappings": mapping["atom_mappings"],
            "interface_edges": manifest["interface_edges"],
            "scaffold_links": manifest["scaffold_links"],
            "source_polymer_paths": mapping["source_polymer_paths"],
            "sequence_conditioning": mapping["sequence_conditioning"],
        },
    )


def exact_pose_identity(coordinates: np.ndarray, identity: dict[str, Any]) -> str:
    """Identity-sensitive exact coordinate/topology hash, not a shape proxy.

    No alignment, tolerance, distance-spectrum or quaternion cut-off is used.
    Copy/atom ownership, interfaces, polymer connections and all atoms are kept.
    """
    xyz = np.asarray(coordinates, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Exact pose identity requires finite atom coordinates")
    payload = {"coordinates": xyz.tolist(), "identity": identity}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _coverage_distance(left: dict, right: dict, ranges: dict) -> float:
    """Dimensionless pose-space distance used only for coverage allocation."""
    distance = 0.0
    for group in sorted(ranges):
        a, b = left[group], right[group]
        radial_width, axial_width = ranges[group]
        if radial_width > 0:
            distance += (
                (a["sampled_radius"] - b["sampled_radius"]) / radial_width
            ) ** 2
        if axial_width > 0:
            distance += (
                (a["sampled_axial_offset"] - b["sampled_axial_offset"]) / axial_width
            ) ** 2
        qa = a["coverage_quaternion_xyzw"]
        qb = b["coverage_quaternion_xyzw"]
        cosine = float(np.clip(abs(np.dot(qa, qb)), 0.0, 1.0))
        distance += (2 * math.acos(cosine) / math.pi) ** 2
    return math.sqrt(distance / max(1, len(ranges)))


def _select_candidates(feasible, *, count, seed, selection, ranges, minimum_separation):
    # Exact identity is checked independently of the legacy shape descriptor.
    unique, seen = [], {}
    for row in sorted(feasible, key=lambda row: row[1]):
        identity = row[4]["pose_identity_sha256"]
        if identity in seen:
            row[4]["reason"] = "exact_duplicate_pose"
            row[4]["duplicate_of_candidate_seed"] = seen[identity]
        else:
            seen[identity] = row[1]
            unique.append(row)
    selected = []
    if selection == "legacy_geometry":
        for row in sorted(unique, key=lambda row: (row[0], row[1])):
            separation = min(
                (spectrum_distance(row[3], prior[3]) for prior in selected),
                default=None,
            )
            row[4]["minimum_selected_separation_angstrom"] = separation
            if separation is not None and separation < minimum_separation:
                row[4]["reason"] = "duplicate_pose_geometry"
            elif len(selected) < count:
                selected.append(row)
            else:
                row[4]["reason"] = "requested_count_reached"
    else:
        # Start from a seed-chosen candidate, then farthest-first over ALL
        # feasible, exact-unique candidates. CPU quality scores never truncate
        # this pool or serve as tie breakers.
        for row in unique:
            for sample in row[4]["initialization_samples"].values():
                sample["coverage_quaternion_xyzw"] = _rotation_matrix_quaternion_xyzw(
                    np.asarray(sample["rotation_matrix"])
                ).tolist()
        pool = list(unique)
        distances = [float("inf")] * len(pool)
        if pool:
            index = int(np.random.default_rng(seed).integers(len(pool)))
            selected.append(pool.pop(index))
            distances.pop(index)
        while pool and len(selected) < count:
            # Update only against the newest selection: O(candidates * count),
            # with rotations converted once, rather than O(candidates * count^2).
            newest = selected[-1][4]["initialization_samples"]
            distances = [
                min(
                    prior,
                    _coverage_distance(
                        row[4]["initialization_samples"], newest, ranges
                    ),
                )
                for prior, row in zip(distances, pool, strict=True)
            ]
            index = max(range(len(pool)), key=lambda i: (distances[i], -pool[i][1]))
            row = pool.pop(index)
            row[4]["minimum_selected_coverage_distance"] = distances.pop(index)
            selected.append(row)
        for row in pool:
            row[4]["reason"] = "requested_count_reached"
    for order, row in enumerate(selected):
        row[4]["accepted"] = True
        row[4]["selection_order"] = order
    return selected


def _budget_value(name, new, old, default):
    if new is not None and old is not None:
        raise ValueError(
            f"Declare {name} once; do not combine its new and legacy aliases"
        )
    return new if new is not None else old if old is not None else default


def prepare_pose_tasks(
    config: Path,
    output_directory: Path,
    *,
    count: int | None = None,
    candidates: int | None = None,
    n_selected_poses: int | None = None,
    n_pose_candidates: int | None = None,
    designs_per_pose: int | None = None,
    seed: int = 0,
    minimum_separation: float | None = None,
    sampling_strategy: str = "latin_hypercube",
    selection: str = "coverage",
    diffusion_seed_mode: str = "independent",
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Prepare coverage-selected, exact-replayed public task inputs on CPU.

    Necessary compiler geometry remains mandatory. Heuristic geometry scores
    are recorded but do not remove candidates from the coverage selection pool.
    No radius prior, model change, runtime motion or diffusion is introduced.
    """
    count = _budget_value("n_selected_poses", n_selected_poses, count, 4)
    candidates = _budget_value("n_pose_candidates", n_pose_candidates, candidates, 32)
    if not 1 <= count <= candidates <= 4096 or seed < 0:
        raise ValueError(
            "Require 1 <= selected poses <= pose candidates <= 4096 and seed >= 0"
        )
    if selection not in {"coverage", "legacy_geometry"}:
        raise ValueError("selection must be coverage or legacy_geometry")
    if sampling_strategy not in {"random", "latin_hypercube"}:
        raise ValueError("sampling_strategy must be random or latin_hypercube")
    if diffusion_seed_mode not in {"independent", "paired"}:
        raise ValueError("diffusion_seed_mode must be independent or paired")
    if minimum_separation is not None and selection != "legacy_geometry":
        raise ValueError("minimum_separation applies only to selection=legacy_geometry")
    separation_threshold = 1.0 if minimum_separation is None else minimum_separation
    if not math.isfinite(separation_threshold) or separation_threshold <= 0:
        raise ValueError("minimum_separation must be a positive finite angstrom value")
    design = load_user_design(config)
    if design.sampling.initial_pose is None and not design.sampling.initial_poses:
        raise ValueError(
            "Declare sampling.initial_pose.radius or sampling.initial_poses with an explicit "
            "radius interval and orientation. prepare-poses does not guess a radius."
        )
    if not pose_plan_is_stochastic(compile_sampling_plan(design)):
        raise ValueError(
            "prepare-poses needs an explicitly variable radius, axial offset or orientation"
        )
    designs = design.sampling.designs if designs_per_pose is None else designs_per_pose
    if not 1 <= designs <= 10000:
        raise ValueError("designs_per_pose must be between 1 and 10000")
    source_sha = hashlib.sha256(config.read_bytes()).hexdigest()
    input_sha = hashlib.sha256(design.input.read_bytes()).hexdigest()
    output = output_directory.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite pose task directory: {output}")
    specification = lower_user_design(design).specification
    group_ids = sorted(specification.initialization)
    ranges = {
        group: (
            2 * specification.initialization[group].placement.radius.range,
            2 * specification.initialization[group].placement.axial_offset.range,
        )
        for group in group_ids
    }
    overrides = (
        _joint_sample_overrides(group_ids, sample_count=candidates, random_seed=seed)
        if sampling_strategy == "latin_hypercube"
        else [None] * candidates
    )
    emit = progress or (lambda message: None)
    records, feasible = [], []
    with tempfile.TemporaryDirectory(prefix="mosaic-pose-tasks-") as temporary:
        root = Path(temporary)
        for index in range(candidates):
            candidate_seed = seed + index
            emit(f"pose candidate {index + 1}/{candidates}")
            payload = design.model_dump(mode="json", exclude_none=True)
            sampling = payload["sampling"]
            if sampling.get("initial_pose"):
                sampling["initial_pose"]["seed"] = candidate_seed
            else:
                for group, pose in sampling["initial_poses"].items():
                    digest = hashlib.sha256(
                        f"{candidate_seed}:{group}".encode()
                    ).digest()
                    pose["seed"] = int.from_bytes(digest[:4], "big")
            candidate = UserDesignSpec.model_validate(payload)
            record = {
                "candidate_seed": candidate_seed,
                "accepted": False,
                "sample_overrides": overrides[index],
            }
            records.append(record)
            try:
                manifest, xyz, groups, all_xyz, identity = _compile_pose(
                    candidate,
                    root / str(index),
                    sample_overrides=overrides[index],
                    include_identity=True,
                )
                evaluation = _evaluation_from_manifest(manifest)
                record["geometry"] = evaluation.to_dict()
                record["geometry"]["score"] = [
                    v if math.isfinite(v) else None for v in evaluation.score
                ]
                record["initialization_samples"] = manifest["initialization_samples"]
                if not evaluation.feasible:
                    record["reason"] = "hard_geometry_failure"
                    continue
                frozen = _freeze_pose(candidate, manifest["initialization_samples"])
                replay, replay_xyz, replay_groups, replay_all_xyz, replay_identity = (
                    _compile_pose(
                        frozen, root / f"replay-{index}", include_identity=True
                    )
                )
                if (
                    groups != replay_groups
                    or identity != replay_identity
                    or xyz.shape != replay_xyz.shape
                    or all_xyz.shape != replay_all_xyz.shape
                    or not np.allclose(all_xyz, replay_all_xyz, atol=1e-5, rtol=0)
                    or not np.allclose(xyz, replay_xyz, atol=1e-5, rtol=0)
                ):
                    raise ValueError(
                        "Frozen pose does not reproduce candidate coordinates/identity/topology"
                    )
                if not _evaluation_from_manifest(replay).feasible:
                    raise ValueError("Frozen pose failed geometry replay")
                signature = (
                    pose_distance_spectrum(replay_xyz, replay_groups)
                    if selection == "legacy_geometry"
                    else None
                )
                record["feasible"] = True
                record["pose_identity_sha256"] = exact_pose_identity(
                    replay_all_xyz, replay_identity
                )
                record["replay_maximum_atom_error_angstrom"] = float(
                    np.max(np.abs(all_xyz - replay_all_xyz))
                )
                feasible.append(
                    (evaluation.score, candidate_seed, frozen, signature, record)
                )
            except (ValueError, NotImplementedError) as error:
                record["reason"] = str(error)
        selected = _select_candidates(
            feasible,
            count=count,
            seed=seed,
            selection=selection,
            ranges=ranges,
            minimum_separation=separation_threshold,
        )
        if (
            hashlib.sha256(config.read_bytes()).hexdigest() != source_sha
            or hashlib.sha256(design.input.read_bytes()).hexdigest() != input_sha
        ):
            raise ValueError(
                "Source design or structure changed during pose preparation"
            )
        output.mkdir(parents=True)
        inputs = output / "inputs"
        inputs.mkdir()
        frozen_input = inputs / design.input.name
        shutil.copy2(design.input, frozen_input)
        tasks = []
        for index, (_, candidate_seed, frozen, _, record) in enumerate(selected):
            task_id = f"pose-{index:03d}-s{candidate_seed}"
            payload = frozen.model_dump(mode="json", exclude_none=True)
            payload["name"] = task_id
            payload["input"] = str(frozen_input)
            payload["sampling"].pop("replicates_per_pose", None)
            payload["sampling"]["designs"] = designs
            diffusion_seed = design.sampling.seed + (
                index * designs if diffusion_seed_mode == "independent" else 0
            )
            payload["sampling"]["seed"] = diffusion_seed
            payload["output"] = {
                "root": str(
                    design.output.root
                    if design.output is not None
                    else config.resolve().parent / "runs" / "rfd3-mosaic"
                ),
                "campaign": task_id,
            }
            task_path = output / f"{task_id}.yaml"
            UserDesignSpec.model_validate(payload)
            task_path.write_text(yaml.safe_dump(payload, sort_keys=False))
            tasks.append(
                {
                    "task": str(task_path),
                    "task_id": task_id,
                    "candidate_seed": candidate_seed,
                    "task_sha256": hashlib.sha256(task_path.read_bytes()).hexdigest(),
                    "pose_identity_sha256": record["pose_identity_sha256"],
                    "designs": designs,
                    "diffusion_seed_start": diffusion_seed,
                    "diffusion_seed_end": diffusion_seed + designs - 1,
                    "minimum_selected_separation_angstrom": record.get(
                        "minimum_selected_separation_angstrom"
                    ),
                    "minimum_selected_coverage_distance": record.get(
                        "minimum_selected_coverage_distance"
                    ),
                }
            )
        report = {
            "schema_version": 2,
            "pose_scope": "task",
            "source": str(config.resolve()),
            "source_sha256": source_sha,
            "frozen_input": str(frozen_input),
            "input_sha256": input_sha,
            "requested_tasks": count,
            "selected_tasks": len(tasks),
            "candidate_count": candidates,
            "n_pose_candidates": candidates,
            "n_feasible_candidates": len(feasible),
            "n_selected_poses": len(tasks),
            "requested_selected_poses": count,
            "designs_per_pose": designs,
            "requested_trajectories": count * designs,
            "planned_trajectories": len(tasks) * designs,
            "diffusion_seed_mode": diffusion_seed_mode,
            "seed": seed,
            "sampling_strategy": sampling_strategy,
            "selection": selection,
            "minimum_separation_angstrom": separation_threshold
            if selection == "legacy_geometry"
            else None,
            "distance_metric": (
                "RMS difference of sorted inter-seed CA pair distances"
                if selection == "legacy_geometry"
                else "range-normalized radius/axial and SO(3) coverage distance; not designability"
            ),
            "deduplication": "exact all-atom coordinates, atom ownership and compiled topology identity",
            "hard_checks": [
                "inter-group hard atom clashes",
                "required interfaces",
                "linker maximum contour",
                "required objectives",
                "frozen all-atom/ownership/topology replay",
            ],
            "ranking_only": [
                "linker crowding",
                "straight-chord obstruction",
                "terminal tangent",
                "optional objective penalties",
            ],
            "limitations": "CPU necessary geometry is not backbone designability. Coverage does not predict folding. Runtime mobility is unchanged and may reduce final pose diversity.",
            "tasks": tasks,
            "candidates": records,
        }
        (output / "pose_tasks.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    return report
