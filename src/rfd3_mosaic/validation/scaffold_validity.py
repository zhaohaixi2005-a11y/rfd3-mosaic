"""Model-independent geometry checks for generated protein scaffolds."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from rfd3_mosaic.structure import AtomRecord
from rfd3_mosaic.validation.assembly_morphology import (
    audit_assembly_morphology,
)


def _point_to_segment_distances(
    points: np.ndarray,
    segment_start: np.ndarray,
    segment_end: np.ndarray,
) -> np.ndarray:
    direction = segment_end - segment_start
    offset = points[:, None, :] - segment_start[None, :, :]
    denominator = np.maximum(np.sum(direction * direction, axis=-1), 1e-12)
    fraction = np.sum(offset * direction[None, :, :], axis=-1) / denominator
    fraction = np.clip(fraction, 0.0, 1.0)
    closest = segment_start[None, :, :] + fraction[..., None] * direction[None, :, :]
    return np.linalg.norm(points[:, None, :] - closest, axis=-1)


def _segment_to_segment_distances(
    left_start: np.ndarray,
    left_end: np.ndarray,
    right_start: np.ndarray,
    right_end: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return distance plus the unconstrained interior closest approach."""

    candidates = [
        _point_to_segment_distances(left_start, right_start, right_end),
        _point_to_segment_distances(left_end, right_start, right_end),
        _point_to_segment_distances(
            right_start,
            left_start,
            left_end,
        ).T,
        _point_to_segment_distances(
            right_end,
            left_start,
            left_end,
        ).T,
    ]
    left_direction = left_end - left_start
    right_direction = right_end - right_start
    relative = left_start[:, None, :] - right_start[None, :, :]
    a = np.sum(left_direction * left_direction, axis=-1)[:, None]
    b = np.sum(
        left_direction[:, None, :] * right_direction[None, :, :],
        axis=-1,
    )
    c = np.sum(right_direction * right_direction, axis=-1)[None, :]
    d = np.sum(left_direction[:, None, :] * relative, axis=-1)
    e = np.sum(right_direction[None, :, :] * relative, axis=-1)
    determinant = a * c - b * b
    safe_determinant = np.maximum(determinant, 1e-12)
    left_fraction = (b * e - c * d) / safe_determinant
    right_fraction = (a * e - b * d) / safe_determinant
    valid = (
        (determinant > 1e-12)
        & (left_fraction >= 0.0)
        & (left_fraction <= 1.0)
        & (right_fraction >= 0.0)
        & (right_fraction <= 1.0)
    )
    left_closest = (
        left_start[:, None, :] + left_fraction[..., None] * left_direction[:, None, :]
    )
    right_closest = (
        right_start[None, :, :]
        + right_fraction[..., None] * right_direction[None, :, :]
    )
    interior = np.linalg.norm(left_closest - right_closest, axis=-1)
    candidates.append(np.where(valid, interior, np.inf))
    return (
        np.min(np.stack(candidates, axis=0), axis=0),
        interior,
        valid,
    )


def audit_scaffold_geometry(
    atoms: tuple[AtomRecord, ...],
    *,
    min_cn_distance: float = 1.0,
    max_cn_distance: float = 2.0,
    max_ca_step: float = 4.5,
    max_chain_ca_rg: float = 25.0,
    gate_compactness: bool = True,
    ca_clash_distance: float = 3.0,
    ca_segment_collision_distance: float = 1.0,
    expected_symmetry_multiplicity: int | None = None,
    expected_symmetry_transforms: tuple[np.ndarray, ...] | None = None,
    expected_symmetry_chain_layout: tuple[dict[str, Any], ...] | None = None,
    max_chain_distance_matrix_rmsd: float = 0.01,
    max_chain_distance_matrix_error: float = 0.03,
    max_symmetry_coordinate_rmsd: float = 0.01,
    max_symmetry_coordinate_error: float = 0.03,
) -> dict[str, Any]:
    """Audit continuity, compactness, clashes, and optional orbit closure."""

    residues: dict[tuple[str, int, str], dict[str, np.ndarray]] = defaultdict(dict)
    for atom in atoms:
        if atom.record_type != "ATOM":
            continue
        name = atom.atom_name.upper()
        if name in {"N", "CA", "C"}:
            residues[atom.residue_id][name] = np.asarray(atom.coordinate, dtype=float)

    by_chain: dict[str, list[tuple[tuple[str, int, str], dict[str, np.ndarray]]]] = (
        defaultdict(list)
    )
    for residue_id, backbone in residues.items():
        by_chain[residue_id[0]].append((residue_id, backbone))
    for chain_residues in by_chain.values():
        chain_residues.sort(key=lambda item: (item[0][1], item[0][2]))

    chains: list[dict[str, Any]] = []
    ca_coordinates_by_chain: dict[str, np.ndarray] = {}
    ca_segments_by_chain: dict[
        str,
        list[tuple[int, int, np.ndarray, np.ndarray]],
    ] = {}
    ca_records: list[tuple[str, int, np.ndarray]] = []
    # Preserve the chain order emitted by the compiler.  Lexicographic
    # sorting is incorrect once chain identifiers pass Z (AA sorts before B)
    # and breaks the one-to-one correspondence with a preexpanded mixed-orbit
    # layout.
    for chain_id, chain_residues in by_chain.items():
        backbone_atom_completeness_evaluated = any(
            "N" in backbone or "C" in backbone for _, backbone in chain_residues
        )
        cn_distances: list[float] = []
        ca_steps: list[float] = []
        breaks: list[dict[str, Any]] = []
        peptide_geometry_flags: list[dict[str, Any]] = []
        missing_backbone_atoms: list[dict[str, Any]] = []
        ca_coordinates: list[np.ndarray] = []
        ca_segments: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for index, (residue_id, backbone) in enumerate(chain_residues):
            missing = (
                sorted({"N", "CA", "C"} - set(backbone))
                if backbone_atom_completeness_evaluated
                else []
            )
            if missing:
                missing_backbone_atoms.append(
                    {
                        "residue": residue_id[1],
                        "missing_atoms": missing,
                    }
                )
            if "CA" in backbone:
                ca_coordinates.append(backbone["CA"])
                ca_records.append((chain_id, index, backbone["CA"]))
            if index == 0:
                continue
            previous_id, previous = chain_residues[index - 1]
            residue_numbers_are_contiguous = (
                residue_id[1] == previous_id[1] + 1
                and not previous_id[2]
                and not residue_id[2]
            )
            cn = (
                float(np.linalg.norm(previous["C"] - backbone["N"]))
                if "C" in previous and "N" in backbone
                else None
            )
            ca = (
                float(np.linalg.norm(previous["CA"] - backbone["CA"]))
                if "CA" in previous and "CA" in backbone
                else None
            )
            if cn is not None:
                cn_distances.append(cn)
            if ca is not None:
                ca_steps.append(ca)
                if residue_numbers_are_contiguous and ca <= max_ca_step:
                    ca_segments.append(
                        (
                            previous_id[1],
                            residue_id[1],
                            previous["CA"],
                            backbone["CA"],
                        )
                    )
            failed_continuity = (
                not residue_numbers_are_contiguous or ca is None or ca > max_ca_step
            )
            if failed_continuity:
                breaks.append(
                    {
                        "previous_residue": previous_id[1],
                        "next_residue": residue_id[1],
                        "residue_numbers_are_contiguous": (
                            residue_numbers_are_contiguous
                        ),
                        "cn_distance": cn,
                        "ca_distance": ca,
                    }
                )
            if (
                residue_numbers_are_contiguous
                and cn is not None
                and not min_cn_distance <= cn <= max_cn_distance
            ):
                peptide_geometry_flags.append(
                    {
                        "previous_residue": previous_id[1],
                        "next_residue": residue_id[1],
                        "cn_distance": cn,
                        "ca_distance": ca,
                    }
                )
        ca_array = np.asarray(ca_coordinates, dtype=float)
        ca_coordinates_by_chain[chain_id] = ca_array
        ca_segments_by_chain[chain_id] = ca_segments
        ca_rg = (
            float(
                np.sqrt(
                    np.mean(
                        np.sum(
                            (ca_array - ca_array.mean(axis=0)) ** 2,
                            axis=1,
                        )
                    )
                )
            )
            if len(ca_array)
            else float("inf")
        )
        chains.append(
            {
                "chain_id": chain_id,
                "residue_count": len(chain_residues),
                "ca_count": len(ca_coordinates),
                "ca_radius_of_gyration": ca_rg,
                "maximum_cn_distance": max(cn_distances, default=None),
                "maximum_ca_step": max(ca_steps, default=None),
                "chain_breaks": breaks,
                "peptide_geometry_flags": peptide_geometry_flags,
                "missing_backbone_atoms": missing_backbone_atoms,
                "passed_continuity": not breaks,
                "passed_peptide_geometry": not peptide_geometry_flags,
                "backbone_atom_completeness_evaluated": (
                    backbone_atom_completeness_evaluated
                ),
                "passed_backbone_atom_completeness": (not missing_backbone_atoms),
                "passed_compactness": ca_rg <= max_chain_ca_rg,
            }
        )

    ca_clashes: list[dict[str, Any]] = []
    for left_index, (left_chain, left_seq, left_coord) in enumerate(ca_records):
        for right_chain, right_seq, right_coord in ca_records[left_index + 1 :]:
            if left_chain == right_chain and abs(left_seq - right_seq) <= 2:
                continue
            distance = float(np.linalg.norm(left_coord - right_coord))
            if distance < ca_clash_distance:
                ca_clashes.append(
                    {
                        "left_chain": left_chain,
                        "left_index": left_seq,
                        "right_chain": right_chain,
                        "right_index": right_seq,
                        "distance": distance,
                    }
                )

    passed_continuity = bool(chains) and all(
        chain["passed_continuity"] for chain in chains
    )
    passed_peptide_geometry = bool(chains) and all(
        chain["passed_peptide_geometry"] for chain in chains
    )
    passed_backbone_atom_completeness = bool(chains) and all(
        chain["passed_backbone_atom_completeness"] for chain in chains
    )
    passed_compactness = bool(chains) and all(
        chain["passed_compactness"] for chain in chains
    )
    passed_clashes = not ca_clashes
    # A high-order assembly can contain millions of advisory segment pairs.
    # Counts remain exact, but JSON detail is deliberately bounded so a
    # report for I symmetry cannot consume all host memory merely by
    # materialising repeated symmetry-equivalent observations.
    segment_detail_limit = 1_000
    cross_chain_ca_segment_proximities: list[dict[str, Any]] = []
    cross_chain_ca_segment_collisions: list[dict[str, Any]] = []
    cross_chain_ca_segment_proximity_count = 0
    cross_chain_ca_segment_collision_count = 0
    minimum_cross_chain_ca_segment_distance = float("inf")
    chain_ids = list(ca_segments_by_chain)
    for left_chain_index, left_chain in enumerate(chain_ids):
        left_segments = ca_segments_by_chain[left_chain]
        if not left_segments:
            continue
        left_start = np.asarray([item[2] for item in left_segments])
        left_end = np.asarray([item[3] for item in left_segments])
        for right_chain in chain_ids[left_chain_index + 1 :]:
            right_segments = ca_segments_by_chain[right_chain]
            if not right_segments:
                continue
            right_start = np.asarray([item[2] for item in right_segments])
            right_end = np.asarray([item[3] for item in right_segments])
            distances, interior_distances, interior_valid = (
                _segment_to_segment_distances(
                    left_start,
                    left_end,
                    right_start,
                    right_end,
                )
            )
            minimum_cross_chain_ca_segment_distance = min(
                minimum_cross_chain_ca_segment_distance,
                float(np.min(distances)),
            )
            proximity_indices = np.argwhere(distances < ca_clash_distance)
            cross_chain_ca_segment_proximity_count += len(proximity_indices)
            remaining_proximity_details = max(
                segment_detail_limit - len(cross_chain_ca_segment_proximities),
                0,
            )
            for left_segment_index, right_segment_index in proximity_indices[
                :remaining_proximity_details
            ]:
                left_item = left_segments[int(left_segment_index)]
                right_item = right_segments[int(right_segment_index)]
                cross_chain_ca_segment_proximities.append(
                    {
                        "left_chain": left_chain,
                        "left_residues": [left_item[0], left_item[1]],
                        "right_chain": right_chain,
                        "right_residues": [right_item[0], right_item[1]],
                        "distance": float(
                            distances[left_segment_index, right_segment_index]
                        ),
                    }
                )
            collision_indices = np.argwhere(
                interior_valid & (interior_distances < ca_segment_collision_distance)
            )
            cross_chain_ca_segment_collision_count += len(collision_indices)
            remaining_collision_details = max(
                segment_detail_limit - len(cross_chain_ca_segment_collisions),
                0,
            )
            for left_segment_index, right_segment_index in collision_indices[
                :remaining_collision_details
            ]:
                left_item = left_segments[int(left_segment_index)]
                right_item = right_segments[int(right_segment_index)]
                cross_chain_ca_segment_collisions.append(
                    {
                        "left_chain": left_chain,
                        "left_residues": [left_item[0], left_item[1]],
                        "right_chain": right_chain,
                        "right_residues": [right_item[0], right_item[1]],
                        "distance": float(
                            interior_distances[
                                left_segment_index,
                                right_segment_index,
                            ]
                        ),
                    }
                )
    passed_cross_chain_topology = cross_chain_ca_segment_collision_count == 0
    copy_internal_comparisons: list[dict[str, Any]] = []
    transform_comparisons: list[dict[str, Any]] = []
    symmetry_failures: list[str] = []
    validated_symmetry_transforms: tuple[np.ndarray, ...] | None = None
    if expected_symmetry_multiplicity is not None:
        if expected_symmetry_multiplicity < 2:
            raise ValueError("expected_symmetry_multiplicity must be at least two")
        if expected_symmetry_transforms is None:
            symmetry_failures.append("expected symmetry transforms were not provided")
        elif len(expected_symmetry_transforms) != expected_symmetry_multiplicity:
            symmetry_failures.append(
                "symmetry transform count does not match expected "
                f"multiplicity {expected_symmetry_multiplicity}"
            )
        else:
            normalized_transforms: list[np.ndarray] = []
            homogeneous_row = np.asarray([0.0, 0.0, 0.0, 1.0])
            for transform_index, raw_transform in enumerate(
                expected_symmetry_transforms
            ):
                transform = np.asarray(raw_transform, dtype=float)
                if transform.shape != (4, 4) or not np.isfinite(transform).all():
                    symmetry_failures.append(
                        "expected symmetry transform "
                        f"{transform_index} must be a finite 4x4 matrix"
                    )
                    continue
                rotation = transform[:3, :3]
                orthogonality_error = float(
                    np.max(np.abs(rotation.T @ rotation - np.eye(3)))
                )
                determinant = float(np.linalg.det(rotation))
                if not np.allclose(
                    transform[3],
                    homogeneous_row,
                    atol=1e-6,
                ):
                    symmetry_failures.append(
                        "expected symmetry transform "
                        f"{transform_index} has an invalid homogeneous row"
                    )
                    continue
                if orthogonality_error > 1e-5 or abs(determinant - 1.0) > 1e-5:
                    symmetry_failures.append(
                        "expected symmetry transform "
                        f"{transform_index} is not a proper rigid rotation"
                    )
                    continue
                normalized_transforms.append(transform)
            if len(normalized_transforms) == expected_symmetry_multiplicity:
                validated_symmetry_transforms = tuple(normalized_transforms)
        ordered_chain_ids = list(ca_coordinates_by_chain)
        orbit_chain_layouts: list[list[tuple[str, int, bool]]] = []
        if expected_symmetry_chain_layout is not None:
            if len(expected_symmetry_chain_layout) != len(ordered_chain_ids):
                symmetry_failures.append(
                    "declared preexpanded chain layout length does not match "
                    f"output chain count: {len(expected_symmetry_chain_layout)} "
                    f"!= {len(ordered_chain_ids)}"
                )
            else:
                by_entity: dict[int, list[tuple[str, int, bool]]] = defaultdict(list)
                for chain_id, record in zip(
                    ordered_chain_ids,
                    expected_symmetry_chain_layout,
                    strict=True,
                ):
                    try:
                        entity_id = int(record["entity_id"])
                        transform_index = int(record["transform_index"])
                    except (KeyError, TypeError, ValueError):
                        symmetry_failures.append(
                            "preexpanded chain layout records require integer "
                            "entity_id and transform_index"
                        )
                        break
                    if not 0 <= transform_index < expected_symmetry_multiplicity:
                        symmetry_failures.append(
                            f"chain {chain_id} has out-of-range transform "
                            f"index {transform_index}"
                        )
                        continue
                    by_entity[entity_id].append(
                        (
                            chain_id,
                            transform_index,
                            bool(record.get("is_asu", False)),
                        )
                    )
                for entity_id, records in sorted(by_entity.items()):
                    if len({item[1] for item in records}) != len(records):
                        symmetry_failures.append(
                            f"preexpanded entity {entity_id} repeats a "
                            "symmetry transform"
                        )
                        continue
                    asu_records = [item for item in records if item[2]]
                    if len(asu_records) != 1:
                        symmetry_failures.append(
                            f"preexpanded entity {entity_id} requires exactly "
                            f"one ASU chain; observed {len(asu_records)}"
                        )
                        continue
                    reference = asu_records[0]
                    orbit_chain_layouts.append(
                        [reference] + [item for item in records if item != reference]
                    )
        elif (
            len(ordered_chain_ids) == 0
            or len(ordered_chain_ids) % expected_symmetry_multiplicity != 0
        ):
            symmetry_failures.append(
                "chain count is not divisible by expected symmetry "
                f"multiplicity {expected_symmetry_multiplicity}"
            )
        else:
            asu_chain_count = len(ordered_chain_ids) // expected_symmetry_multiplicity
            orbit_chain_layouts = [
                [
                    (
                        ordered_chain_ids[
                            copy_index * asu_chain_count + asu_chain_index
                        ],
                        copy_index,
                        copy_index == 0,
                    )
                    for copy_index in range(expected_symmetry_multiplicity)
                ]
                for asu_chain_index in range(asu_chain_count)
            ]

        for orbit_chain_layout in orbit_chain_layouts:
            reference_id, reference_transform_index, _ = orbit_chain_layout[0]
            reference_coordinates = ca_coordinates_by_chain[reference_id]
            if not len(reference_coordinates):
                symmetry_failures.append(
                    f"reference chain {reference_id} has no CA atoms"
                )
                continue
            reference_distances = np.linalg.norm(
                reference_coordinates[:, None, :] - reference_coordinates[None, :, :],
                axis=-1,
            )
            for observed_id, transform_index, _ in orbit_chain_layout[1:]:
                observed_coordinates = ca_coordinates_by_chain[observed_id]
                if observed_coordinates.shape != reference_coordinates.shape:
                    symmetry_failures.append(
                        f"chains {reference_id} and {observed_id} "
                        "have different CA counts"
                    )
                    continue
                observed_distances = np.linalg.norm(
                    observed_coordinates[:, None, :] - observed_coordinates[None, :, :],
                    axis=-1,
                )
                difference = observed_distances - reference_distances
                rmsd = float(np.sqrt(np.mean(np.square(difference))))
                maximum = float(np.max(np.abs(difference)))
                passed = (
                    rmsd <= max_chain_distance_matrix_rmsd
                    and maximum <= max_chain_distance_matrix_error
                )
                copy_internal_comparisons.append(
                    {
                        "reference_chain": reference_id,
                        "observed_chain": observed_id,
                        "ca_count": len(reference_coordinates),
                        "distance_matrix_rmsd": rmsd,
                        "maximum_distance_matrix_error": maximum,
                        "passed": passed,
                    }
                )
                if validated_symmetry_transforms is None:
                    continue
                reference_transform = np.asarray(
                    validated_symmetry_transforms[reference_transform_index],
                    dtype=float,
                )
                observed_transform = np.asarray(
                    validated_symmetry_transforms[transform_index],
                    dtype=float,
                )
                relative_transform = observed_transform @ np.linalg.inv(
                    reference_transform
                )
                expected_coordinates = (
                    reference_coordinates @ relative_transform[:3, :3].T
                    + relative_transform[:3, 3]
                )
                coordinate_errors = np.linalg.norm(
                    observed_coordinates - expected_coordinates,
                    axis=-1,
                )
                coordinate_rmsd = float(np.sqrt(np.mean(np.square(coordinate_errors))))
                coordinate_maximum = float(np.max(coordinate_errors))
                transform_passed = (
                    coordinate_rmsd <= max_symmetry_coordinate_rmsd
                    and coordinate_maximum <= max_symmetry_coordinate_error
                )
                transform_comparisons.append(
                    {
                        "reference_chain": reference_id,
                        "observed_chain": observed_id,
                        "runtime_transform_id": transform_index,
                        "ca_count": len(reference_coordinates),
                        "coordinate_rmsd": coordinate_rmsd,
                        "maximum_coordinate_error": coordinate_maximum,
                        "passed": transform_passed,
                    }
                )
                if not transform_passed:
                    symmetry_failures.append(
                        f"chains {reference_id}/{observed_id} do not "
                        "satisfy the declared symmetry transform"
                    )
    passed_symmetry = (
        True
        if expected_symmetry_multiplicity is None
        else not symmetry_failures and bool(transform_comparisons)
    )
    morphology: dict[str, Any] = {
        "enabled": False,
        "passed": True,
        "measurement_only": True,
        "diagnostic_only": True,
        "summary": None,
        "axes": [],
        "failures": [],
    }
    if validated_symmetry_transforms is not None:
        morphology = audit_assembly_morphology(
            atoms,
            symmetry_transforms=validated_symmetry_transforms,
        )
        morphology["enabled"] = True
    morphology_summary = morphology.get("summary") or {}
    return {
        "audit": "rfd3_mosaic.scaffold_geometry",
        # Morphology is an additive diagnostics block; keep the existing
        # scaffold-report schema compatible for old run consumers.
        "schema_version": 3,
        "passed": (
            passed_continuity
            and passed_backbone_atom_completeness
            and (passed_compactness or not gate_compactness)
            and passed_clashes
            and passed_cross_chain_topology
            and passed_symmetry
        ),
        "summary": {
            "chain_count": len(chains),
            "chain_break_count": sum(len(chain["chain_breaks"]) for chain in chains),
            "peptide_geometry_flag_count": sum(
                len(chain["peptide_geometry_flags"]) for chain in chains
            ),
            "missing_backbone_atom_count": sum(
                len(item["missing_atoms"])
                for chain in chains
                for item in chain["missing_backbone_atoms"]
            ),
            "maximum_chain_ca_radius_of_gyration": max(
                (chain["ca_radius_of_gyration"] for chain in chains),
                default=float("inf"),
            ),
            "ca_clash_count": len(ca_clashes),
            "cross_chain_ca_segment_proximity_count": (
                cross_chain_ca_segment_proximity_count
            ),
            "cross_chain_ca_segment_proximity_details_truncated": (
                cross_chain_ca_segment_proximity_count
                > len(cross_chain_ca_segment_proximities)
            ),
            "minimum_cross_chain_ca_segment_distance": (
                minimum_cross_chain_ca_segment_distance
                if np.isfinite(minimum_cross_chain_ca_segment_distance)
                else None
            ),
            "cross_chain_ca_segment_proximity_is_advisory": True,
            "cross_chain_ca_segment_collision_count": (
                cross_chain_ca_segment_collision_count
            ),
            "cross_chain_ca_segment_collision_details_truncated": (
                cross_chain_ca_segment_collision_count
                > len(cross_chain_ca_segment_collisions)
            ),
            "passed_continuity": passed_continuity,
            "passed_peptide_geometry": passed_peptide_geometry,
            "peptide_geometry_is_advisory": True,
            "passed_backbone_atom_completeness": (passed_backbone_atom_completeness),
            "backbone_atom_completeness_evaluated": any(
                chain["backbone_atom_completeness_evaluated"] for chain in chains
            ),
            "passed_compactness": passed_compactness,
            "passed_clashes": passed_clashes,
            "passed_cross_chain_topology": passed_cross_chain_topology,
            "passed_symmetry": passed_symmetry,
            "maximum_copy_internal_distance_matrix_rmsd": max(
                (
                    comparison["distance_matrix_rmsd"]
                    for comparison in copy_internal_comparisons
                ),
                default=0.0,
            ),
            "maximum_copy_internal_distance_matrix_error": max(
                (
                    comparison["maximum_distance_matrix_error"]
                    for comparison in copy_internal_comparisons
                ),
                default=0.0,
            ),
            "maximum_symmetry_coordinate_rmsd": max(
                (comparison["coordinate_rmsd"] for comparison in transform_comparisons),
                default=0.0,
            ),
            "maximum_symmetry_coordinate_error": max(
                (
                    comparison["maximum_coordinate_error"]
                    for comparison in transform_comparisons
                ),
                default=0.0,
            ),
            "assembly_morphology_available": bool(
                morphology.get("enabled") and morphology.get("summary") is not None
            ),
            "assembly_morphology_measurement_only": bool(
                morphology.get("measurement_only", True)
            ),
            "assembly_central_pore_diameter": morphology_summary.get(
                "central_pore_diameter"
            ),
            "assembly_central_pore_diameter_p05": morphology_summary.get(
                "central_pore_diameter_p05"
            ),
            "assembly_outer_radial_diameter": morphology_summary.get(
                "outer_radial_diameter"
            ),
            "assembly_outer_radial_diameter_p95": morphology_summary.get(
                "outer_radial_diameter_p95"
            ),
            "assembly_spherical_inner_diameter": morphology_summary.get(
                "spherical_inner_diameter"
            ),
            "assembly_spherical_outer_diameter": morphology_summary.get(
                "spherical_outer_diameter"
            ),
            "assembly_principal_axis_unique": morphology_summary.get(
                "principal_axis_unique"
            ),
        },
        "thresholds": {
            "min_cn_distance": min_cn_distance,
            "max_cn_distance": max_cn_distance,
            "max_ca_step": max_ca_step,
            "max_chain_ca_radius_of_gyration": max_chain_ca_rg,
            "compactness_gate_enabled": gate_compactness,
            "ca_clash_distance": ca_clash_distance,
            "ca_segment_collision_distance": (ca_segment_collision_distance),
            "cross_chain_ca_segment_detail_limit": segment_detail_limit,
            "expected_symmetry_multiplicity": (expected_symmetry_multiplicity),
            "expected_symmetry_chain_layout": (
                list(expected_symmetry_chain_layout)
                if expected_symmetry_chain_layout is not None
                else None
            ),
            "max_chain_distance_matrix_rmsd": (max_chain_distance_matrix_rmsd),
            "max_chain_distance_matrix_error": (max_chain_distance_matrix_error),
            "max_symmetry_coordinate_rmsd": (max_symmetry_coordinate_rmsd),
            "max_symmetry_coordinate_error": (max_symmetry_coordinate_error),
        },
        "chains": chains,
        "ca_clashes": ca_clashes,
        "cross_chain_ca_segment_proximities": (cross_chain_ca_segment_proximities),
        "cross_chain_ca_segment_collisions": (cross_chain_ca_segment_collisions),
        "symmetry": {
            "enabled": expected_symmetry_multiplicity is not None,
            "passed": passed_symmetry,
            "method": "declared_transform_coordinate_residual",
            "transform_comparisons": transform_comparisons,
            "copy_internal_congruence": {
                "hard_gate": False,
                "comparisons": copy_internal_comparisons,
            },
            "failures": symmetry_failures,
        },
        "morphology": morphology,
    }
