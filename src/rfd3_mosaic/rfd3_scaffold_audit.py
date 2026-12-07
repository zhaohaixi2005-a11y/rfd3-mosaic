"""Command-line scaffold geometry audit for RFD3 output structures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rfd3_mosaic.rfd3_seed_audit import _derive_structure_path
from rfd3_mosaic.structure import read_structure_atoms
from rfd3_mosaic.validation.generated_route_ownership import (
    audit_generated_route_ownership,
)
from rfd3_mosaic.validation.scaffold_validity import audit_scaffold_geometry


def _declared_assembly_shape(input_path: Path) -> dict | None:
    """Read the compiler-owned final-size contract, if one was declared."""

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or len(payload) != 1:
        raise ValueError("RFD3 input must contain exactly one example for shape audit")
    example = next(iter(payload.values()))
    shape = (example.get("extra") or {}).get("assembly_shape")
    if shape is None:
        return None
    if not isinstance(shape, dict):
        raise ValueError("Compiled assembly_shape must be a mapping")
    return shape


def _evaluate_assembly_shape_contract(
    summary: dict,
    shape: dict | None,
) -> dict:
    """Compare final CA morphology to the ordinary user's size intent."""

    if shape is None:
        return {
            "declared": False,
            "passed": True,
            "checks": [],
        }
    observed_outer = summary.get("assembly_spherical_outer_diameter")
    if observed_outer is None:
        observed_outer = summary.get("assembly_outer_radial_diameter")
    observed_cavity = summary.get("assembly_spherical_inner_diameter")
    if observed_cavity is None:
        observed_cavity = summary.get("assembly_central_pore_diameter")
    checks = []
    for field, observed in (
        ("diameter_angstrom", observed_outer),
        ("cavity_diameter_angstrom", observed_cavity),
    ):
        requested = shape.get(field)
        if requested is None:
            continue
        if not isinstance(requested, dict):
            raise ValueError(f"assembly_shape.{field} must be a mapping")
        minimum = float(requested["minimum"])
        maximum = float(requested["maximum"])
        finite_observed = isinstance(observed, (int, float)) and np.isfinite(
            float(observed)
        )
        passed = bool(finite_observed and minimum <= float(observed) <= maximum)
        checks.append(
            {
                "field": field,
                "requested_minimum": minimum,
                "requested_maximum": maximum,
                "observed": (float(observed) if finite_observed else None),
                "passed": passed,
            }
        )
    if not checks:
        raise ValueError("Compiled assembly_shape contains no size bounds")
    return {
        "declared": True,
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
        "measurement": ("final_output_ca_morphology_about_declared_symmetry_center"),
    }


def _effective_chain_rg_limit(
    *,
    explicit_limit: float | None,
    fixed_geometry_floor: float,
    automatic_margin: float = 2.0,
) -> float:
    """Resolve the compactness gate without invalidating fixed geometry.

    An explicit user limit remains authoritative.  The automatic policy only
    raises the historical 25 A default far enough to accommodate geometry
    that the hard projector makes immutable.  Every input is checked here so
    a malformed audit configuration cannot silently disable compactness.
    """

    values = {
        "fixed_geometry_floor": fixed_geometry_floor,
        "automatic_margin": automatic_margin,
    }
    if explicit_limit is not None:
        values["explicit_limit"] = explicit_limit
    for label, value in values.items():
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{label} must be a finite number")
        if value < 0.0:
            raise ValueError(f"{label} must be non-negative")
    if explicit_limit is not None:
        return float(explicit_limit)
    return max(25.0, float(fixed_geometry_floor + automatic_margin))


def _load_declared_symmetry_transforms(
    input_path: Path,
) -> tuple[tuple[object, ...], int, tuple[dict, ...] | None]:
    """Load the adapter's prevalidated runtime-ordered transform registry."""

    import numpy as np

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or len(payload) != 1:
        raise ValueError(
            "RFD3 input must contain exactly one example for scaffold audit"
        )
    specification = next(iter(payload.values()))
    extra = specification.get("extra") or {}
    order = list(extra.get("registry_transform_order") or ())
    matrices = extra.get("registry_transform_matrices") or {}
    if not order or set(order) != set(matrices):
        raise ValueError(
            "RFD3 input lacks a complete runtime-ordered transform registry"
        )
    transforms = tuple(
        np.asarray(matrices[transform_id], dtype=float) for transform_id in order
    )
    multiplicity = int(extra.get("symmetry_multiplicity", len(order)))
    if len(transforms) != multiplicity:
        raise ValueError(
            "Declared transform count does not match symmetry multiplicity"
        )
    raw_layout = extra.get("preexpanded_chain_layout")
    if raw_layout is not None and not isinstance(raw_layout, list):
        raise ValueError("preexpanded_chain_layout must be a list")
    chain_layout = (
        tuple(dict(record) for record in raw_layout) if raw_layout is not None else None
    )
    return transforms, multiplicity, chain_layout


def _build_runtime_input(input_path: Path):
    """Reconstruct annotated, fully expanded input without running inference."""

    from rfd3.inference.input_parsing import (
        DesignInputSpecification,
        ensure_input_is_abspath,
    )

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or len(payload) != 1:
        raise ValueError("RFD3 input must contain exactly one example")
    raw_spec = ensure_input_is_abspath(dict(next(iter(payload.values()))), input_path)
    return DesignInputSpecification.safe_init(**raw_spec).build()


def _fixed_geometry_chain_rg_floor(input_path: Path, *, atom_array=None) -> float:
    """Return the largest CA Rg already forced by the compiled fixed target.

    A universal 25 A chain-Rg gate is invalid when an immutable multi-fragment
    seed already spans a larger distance.  Build the exact RFD3 runtime input
    and measure only fixed CA atoms, grouped by physical output chain.  This
    is a lower bound on the generated chain size, not a quality relaxation.
    """

    import numpy as np

    if atom_array is None:
        atom_array = _build_runtime_input(input_path)
    fixed = np.asarray(
        atom_array.is_motif_atom_with_fixed_coord,
        dtype=bool,
    )
    ca = np.asarray(atom_array.atom_name) == "CA"
    chain_ids = np.asarray(atom_array.chain_id)
    radii = []
    for chain_id in np.unique(chain_ids[fixed & ca]):
        coordinates = np.asarray(
            atom_array.coord[fixed & ca & (chain_ids == chain_id)],
            dtype=float,
        )
        if not len(coordinates):
            continue
        center = coordinates.mean(axis=0)
        radii.append(
            float(np.sqrt(np.mean(np.sum(np.square(coordinates - center), axis=-1))))
        )
    return max(radii, default=0.0)


def _audit_final_generated_route_ownership(
    *,
    input_path: Path | None,
    output_atoms: tuple,
    atom_array=None,
    result_metadata=None,
) -> dict:
    """Measure declared route ownership from final coordinates, not logs."""

    if input_path is None:
        return {"declared": False, "applicable": False, "passed": True}
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or len(payload) != 1:
        raise ValueError("RFD3 input must contain exactly one example")
    extra = next(iter(payload.values())).get("extra") or {}
    contract = extra.get("mosaic_scaffold_contract")
    plan = extra.get("generated_cross_chain_topology_guidance")
    if contract is None and not isinstance(plan, dict):
        return {"declared": False, "applicable": False, "required": False, "passed": True}
    if atom_array is None:
        atom_array = _build_runtime_input(input_path)
    protein = getattr(atom_array, "is_protein", None)
    if protein is None:
        # Input parsing returns a Biotite AtomArray before the model feature
        # transform adds is_protein. Identify amino-acid residues here rather
        # than assuming inference feature annotations already exist.
        from biotite.structure import filter_amino_acids

        protein = filter_amino_acids(atom_array)
    ca = (np.asarray(atom_array.atom_name) == "CA") & np.asarray(protein, dtype=bool)
    input_chain_ids = np.asarray(atom_array.chain_id)[ca]
    input_residues = np.asarray(atom_array.res_id)[ca]
    input_fixed = np.asarray(atom_array.is_motif_atom_with_fixed_coord, dtype=bool)[ca]
    input_chains = list(dict.fromkeys(input_chain_ids.tolist()))
    output_ca = [
        atom
        for atom in output_atoms
        if atom.record_type == "ATOM" and atom.atom_name.upper() == "CA"
    ]
    output_chains = list(dict.fromkeys(atom.chain_id for atom in output_ca))
    if len(input_chains) != len(output_chains):
        raise ValueError("Route audit input/output protein chain counts differ")
    coordinates, chains, residues, fixed = [], [], [], []
    for input_chain, output_chain in zip(input_chains, output_chains, strict=True):
        selection = input_chain_ids == input_chain
        observed = [atom for atom in output_ca if atom.chain_id == output_chain]
        observed_residues = [atom.residue_number for atom in observed]
        if observed_residues != input_residues[selection].tolist() or any(
            atom.insertion_code for atom in observed
        ):
            raise ValueError(
                "Route audit cannot align input/output protein CA identities for "
                f"chains {input_chain!r}/{output_chain!r}"
            )
        coordinates.extend(atom.coordinate for atom in observed)
        chains.extend(
            [input_chain if contract is not None else output_chain] * len(observed)
        )
        residues.extend(observed_residues)
        fixed.extend(input_fixed[selection].tolist())
    if contract is not None:
        from rfd3_mosaic.validation.scaffold_contract import audit_scaffold_contract

        transport = extra.get("mosaic_reference_transport")
        transport_report = None
        if transport is not None:
            from rfd3_mosaic.validation.reference_transport import (
                replay_reference_transport,
            )
            diagnostic = (result_metadata or {}).get("scaffold_contract_diagnostics") or {}
            history = diagnostic.get("reference_transport")
            if not isinstance(history, dict):
                raise ValueError("Mobile scaffold output lacks required reference transport history")
            contract, transforms = replay_reference_transport(contract, transport, history)
            mapping = dict(zip(input_chains, output_chains, strict=True))
            output_lookup = {(a.chain_id, a.residue_number, a.atom_name): np.asarray(a.coordinate)
                             for a in output_atoms if a.record_type == "ATOM"}
            ordinal = {(r["chain_id"], r["residue_number"]): i for i, r in enumerate(contract["residues"])}
            fixed_error = 0.0
            for atom in transport["fixed_atoms"]:
                transform = transforms[ordinal[(atom["chain_id"], atom["residue_number"])]]
                expected = transform[:3, :3] @ np.asarray(atom["coordinate"]) + transform[:3, 3]
                key = (mapping[atom["chain_id"]], atom["residue_number"], atom["atom_name"])
                if key not in output_lookup:
                    raise ValueError("Transported fixed atom is missing from final structure")
                fixed_error = max(fixed_error, float(np.linalg.norm(output_lookup[key]-expected)))
            if fixed_error > contract["limits"]["fixed_ca_tolerance"]:
                raise ValueError("Final fixed atoms disagree with replayed seed rigid motions")
            transport_report = {"replayed": True, "accepted_transition_count": len(history["accepted_transitions"]),
                                "maximum_fixed_atom_error_angstrom": fixed_error}

        backbone_arguments = {}
        if contract.get("schema_version") == 2:
            from rfd3_mosaic.validation.generated_backbone import backbone_from_atoms

            backbone, names = backbone_from_atoms(
                output_atoms,
                contract,
                chain_mapping=dict(zip(input_chains, output_chains, strict=True)),
            )
            backbone_arguments = {
                "backbone_coordinates": backbone,
                "residue_names": names,
            }
        report = audit_scaffold_contract(
            contract=contract,
            coordinates=np.asarray(coordinates, dtype=float),
            chain_ids=chains,
            residue_numbers=residues,
            fixed_mask=fixed,
            align_fixed=transport is None,
            **backbone_arguments,
        )
        report["replaces_straight_chord_ownership"] = True
        report["required"] = True
        if transport_report is not None:
            report["reference_transport"] = transport_report
        report["fixed_mask_source"] = (
            "reconstructed_frozen_input_protein_ca_annotations"
        )
        return report
    report = audit_generated_route_ownership(
        coordinates=np.asarray(coordinates, dtype=float).reshape(-1, 3),
        chain_ids=chains,
        residue_numbers=residues,
        fixed_mask=fixed,
        routing_clearance=float(plan.get("routing_clearance", 3.2)),
        routing_anchor_taper_residues=float(
            plan.get("routing_anchor_taper_residues", 2.0)
        ),
        routing_tolerance=float(plan.get("routing_tolerance", 1e-3)),
    )
    report["declared"] = True
    report["required"] = plan.get("enabled") is True
    report["policy"] = "required" if report["required"] else "advisory"
    report["interpretation"] = (
        "Endpoint-chord route ownership is a spatial prior, not a physical "
        "chain-crossing test; curved valid backbones can violate it."
    )
    report["fixed_mask_source"] = "reconstructed_frozen_input_protein_ca_annotations"
    report["anchor_coordinate_source"] = "final_output"
    report["residue_alignment"] = "chain_encounter_order_and_exact_residue_numbers"
    return report


def _compactness_gate_enabled(input_path: Path | None) -> bool:
    """Only the frozen opt-in Hoyeung cohort protocol defers Rg selection."""
    if input_path is None:
        return True
    examples = json.loads(input_path.read_text(encoding="utf-8"))
    return not (bool(examples) and all(
        (example.get("extra", {}).get("result_screening") or {}).get("protocol")
        == "hoyeung_cohort" for example in examples.values()
    ))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-json", required=True, type=Path)
    parser.add_argument("--result-structure", type=Path)
    parser.add_argument("--rfd3-input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-chain-ca-rg", type=float)
    parser.add_argument("--expected-symmetry-multiplicity", type=int)
    parser.add_argument(
        "--max-chain-distance-matrix-rmsd",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--max-chain-distance-matrix-error",
        type=float,
        default=0.03,
    )
    parser.add_argument("--report-only", action="store_true")
    arguments = parser.parse_args()

    expected_transforms = None
    expected_chain_layout = None
    runtime_input = None
    fixed_geometry_chain_rg_floor = 0.0
    if arguments.rfd3_input is not None:
        (
            expected_transforms,
            declared_multiplicity,
            expected_chain_layout,
        ) = _load_declared_symmetry_transforms(arguments.rfd3_input.resolve())
        if (
            arguments.expected_symmetry_multiplicity is not None
            and arguments.expected_symmetry_multiplicity != declared_multiplicity
        ):
            raise ValueError(
                "--expected-symmetry-multiplicity disagrees with --rfd3-input"
            )
        arguments.expected_symmetry_multiplicity = declared_multiplicity
        runtime_input = _build_runtime_input(arguments.rfd3_input.resolve())
        fixed_geometry_chain_rg_floor = _fixed_geometry_chain_rg_floor(
            arguments.rfd3_input.resolve(),
            atom_array=runtime_input,
        )
    elif arguments.expected_symmetry_multiplicity is not None:
        raise ValueError("--rfd3-input is required for transform-aware symmetry audit")

    result_json = arguments.result_json.resolve()
    structure = (
        arguments.result_structure.resolve()
        if arguments.result_structure
        else _derive_structure_path(result_json)
    )
    effective_max_chain_ca_rg = _effective_chain_rg_limit(
        explicit_limit=arguments.max_chain_ca_rg,
        fixed_geometry_floor=fixed_geometry_chain_rg_floor,
    )
    output_atoms = read_structure_atoms(structure, mmcif_identifier_namespace="label")
    report = audit_scaffold_geometry(
        output_atoms,
        max_chain_ca_rg=effective_max_chain_ca_rg,
        gate_compactness=_compactness_gate_enabled(arguments.rfd3_input),
        expected_symmetry_multiplicity=(arguments.expected_symmetry_multiplicity),
        expected_symmetry_transforms=expected_transforms,
        expected_symmetry_chain_layout=expected_chain_layout,
        max_chain_distance_matrix_rmsd=(arguments.max_chain_distance_matrix_rmsd),
        max_chain_distance_matrix_error=(arguments.max_chain_distance_matrix_error),
    )
    shape_contract = _evaluate_assembly_shape_contract(
        report["summary"],
        (
            _declared_assembly_shape(arguments.rfd3_input.resolve())
            if arguments.rfd3_input is not None
            else None
        ),
    )
    report["assembly_shape_contract"] = shape_contract
    report["summary"]["passed_assembly_shape"] = shape_contract["passed"]
    report["passed"] = bool(report["passed"] and shape_contract["passed"])
    routing = _audit_final_generated_route_ownership(
        input_path=(arguments.rfd3_input.resolve() if arguments.rfd3_input else None),
        output_atoms=output_atoms,
        atom_array=runtime_input,
        result_metadata=json.loads(result_json.read_text(encoding="utf-8")),
    )
    report["generated_route_ownership"] = routing
    report["summary"]["passed_generated_route_ownership"] = routing["passed"]
    report["summary"]["generated_route_ownership_applicable"] = routing["applicable"]
    report["summary"]["generated_route_ownership_required"] = routing.get("required", False)
    if routing.get("measurement") == "explicit_full_scaffold_contract":
        report["scaffold_contract"] = routing
        report["summary"]["passed_scaffold_contract"] = routing["passed"]
        report["summary"]["generated_route_contract_kind"] = "explicit_full_scaffold"
    report["passed"] = bool(
        report["passed"] and (not routing.get("required", False) or routing["passed"])
    )
    report["inputs"] = {
        "result_json": str(result_json),
        "result_structure": str(structure),
        "rfd3_input": (
            str(arguments.rfd3_input.resolve())
            if arguments.rfd3_input is not None
            else None
        ),
    }
    report["compactness_calibration"] = {
        "gate_enabled": _compactness_gate_enabled(arguments.rfd3_input),
        "selection": "cohort_medians" if not _compactness_gate_enabled(arguments.rfd3_input) else "per_structure_limit",
        "mode": (
            "explicit"
            if arguments.max_chain_ca_rg is not None
            else "fixed_geometry_lower_bound"
        ),
        "fixed_geometry_chain_ca_rg_floor": (fixed_geometry_chain_rg_floor),
        "effective_max_chain_ca_rg": effective_max_chain_ca_rg,
        "automatic_margin": (None if arguments.max_chain_ca_rg is not None else 2.0),
    }
    output = arguments.output.resolve()
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = report["summary"]
    print(f"Scaffold audit: {'PASSED' if report['passed'] else 'FAILED'}")
    print(f"chains:              {summary['chain_count']}")
    print(f"chain breaks:        {summary['chain_break_count']}")
    print(
        "peptide geometry:    "
        f"{summary.get('peptide_geometry_flag_count', 0)} advisory flag(s)"
    )
    print(
        f"maximum chain CA Rg: {summary['maximum_chain_ca_radius_of_gyration']:.3f} A"
    )
    print(
        "allowed chain CA Rg: "
        f"{effective_max_chain_ca_rg:.3f} A "
        f"(fixed-target floor {fixed_geometry_chain_rg_floor:.3f} A)"
    )
    print(f"CA clashes:          {summary['ca_clash_count']}")
    if routing.get("measurement") == "explicit_full_scaffold_contract":
        print(
            "scaffold contract:  "
            f"{'PASSED' if routing['passed'] else 'FAILED'} (explicit reference geometry)"
        )
    elif routing["declared"]:
        print(
            "route ownership:    "
            f"{routing['violated_sample_count']}/{routing['checked_sample_count']} "
            "CA/midpoint samples outside declared regions"
        )
    if arguments.expected_symmetry_multiplicity is not None:
        print(
            "symmetry DM RMSD:   "
            f"{summary['maximum_copy_internal_distance_matrix_rmsd']:.6f} A"
        )
        print(
            "symmetry DM max:    "
            f"{summary['maximum_copy_internal_distance_matrix_error']:.6f} A"
        )
        print(
            f"symmetry xyz RMSD:  {summary['maximum_symmetry_coordinate_rmsd']:.6f} A"
        )
        print(
            f"symmetry xyz max:   {summary['maximum_symmetry_coordinate_error']:.6f} A"
        )
        if summary.get("assembly_morphology_available"):
            pore = summary.get("assembly_central_pore_diameter")
            outer = summary.get("assembly_outer_radial_diameter")
            spherical_outer = summary.get("assembly_spherical_outer_diameter")
            if pore is not None and outer is not None:
                print(f"central CA pore:    {pore:.3f} A diameter")
                print(f"outer CA radial:   {outer:.3f} A diameter")
            elif spherical_outer is not None:
                spherical_inner = summary.get("assembly_spherical_inner_diameter")
                if spherical_inner is not None:
                    print(f"central CA sphere: {spherical_inner:.3f} A inner diameter")
                print(
                    "outer CA sphere:   "
                    f"{spherical_outer:.3f} A diameter "
                    "(no unique principal axis)"
                )
    print(f"report: {output}")
    if not report["passed"] and not arguments.report_only:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
