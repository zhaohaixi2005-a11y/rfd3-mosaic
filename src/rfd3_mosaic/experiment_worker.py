"""Execute one frozen RFD3-Mosaic experiment inside an allocated job."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from rfd3_mosaic.advisory_screening import write_advisory_screening
from rfd3_mosaic.assembly_compiler import compile_experiment_assembly
from rfd3_mosaic.decision_explanation import write_decision_explanation
from rfd3_mosaic.design_preferences import ResolvedDesignPreferences
from rfd3_mosaic.output_chemical_status import joint_task_and_chemical_status
from rfd3_mosaic.provenance.software import (
    collect_runtime_provenance,
    verify_file_identities,
    verify_repository_identity,
)
from rfd3_mosaic.provenance.source_snapshot import (
    verify_source_snapshot_tree,
)
from rfd3_mosaic.result_auditing import (
    gate_result_audits,
    run_result_audits,
    validate_result_artifacts,
)
from rfd3_mosaic.run_index import update_run_state
from rfd3_mosaic.sampling_plan import (
    DesignSamplingAssignment,
    compile_sampling_plan,
    design_sampling_assignments,
    pose_plan_is_stochastic,
)
from rfd3_mosaic.schema import load_user_design
from rfd3_mosaic.structure_archive import (
    GeneratedCifMirror,
    create_generated_cif_archive,
)

_AUTHORING_SOURCE_ROLES = frozenset(
    {
        "experiment source",
        "execution profile",
        "Foundry compatibility manifest",
    }
)


class ExistingRunError(RuntimeError):
    """This worker is not a resume command and must not replace a prior run."""


def _load(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return payload


def _run(command: list[str]) -> None:
    print("+ " + shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _design_example_id(assignment: DesignSamplingAssignment) -> str:
    return (
        f"design_{assignment.design_index:05d}"
        f"_pose_{assignment.pose_index:05d}_rep_{assignment.replicate_index:03d}"
    )


def _initial_outcome_ledger(
    assignments: tuple[DesignSamplingAssignment, ...],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "running",
        "requested_designs": len(assignments),
        "expected_example_ids": [_design_example_id(item) for item in assignments],
        "designs": {
            _design_example_id(item): {
                **item.__dict__,
                "example_id": _design_example_id(item),
                "generation_status": "pending",
                "result_jsons": [],
            }
            for item in assignments
        },
    }


def _reconcile_design_outcomes(
    run_dir: Path,
    example_assignments: dict[str, DesignSamplingAssignment],
    *,
    inference_error: str | None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Verify identities and committed files even after the native process fails."""
    ledger = _initial_outcome_ledger(tuple(example_assignments.values()))
    ledger_path = run_dir / "design_outcomes.json"
    if ledger_path.is_file():
        try:
            native = json.loads(ledger_path.read_text())
            if set(native["expected_example_ids"]) != set(example_assignments) or set(
                native["designs"]
            ) != set(example_assignments):
                raise ValueError(
                    "Native outcome identities disagree with frozen assignments"
                )
            for key in example_assignments:
                ledger["designs"][key].update(native["designs"][key])
            if "stop_reason" in native:
                ledger["stop_reason"] = native["stop_reason"]
        except (OSError, ValueError, TypeError, KeyError) as error:
            ledger["ledger_error"] = str(error)
    candidates: dict[str, list[Path]] = {key: [] for key in example_assignments}
    unexpected: list[str] = []
    for path in sorted(run_dir.glob("*model_0.json")):
        matches = [
            key
            for key in candidates
            if re.search(rf"(?:^|_){re.escape(key)}(?:_0)?_model_0\.json$", path.name)
        ]
        if len(matches) == 1:
            candidates[matches[0]].append(path)
        else:
            unexpected.append(str(path))
    valid: dict[str, Path] = {}
    for key, paths in candidates.items():
        row = ledger["designs"][key]
        row["result_jsons"] = [str(path) for path in paths]
        if not paths:
            previous = row["generation_status"]
            row["generation_status"] = (
                "failed"
                if previous in ("running", "generated", "failed")
                else "not_run"
            )
            row.setdefault("reason", "no_committed_output")
            continue
        try:
            if len(paths) != 1:
                raise ValueError("Multiple output files claim the same design identity")
            path = paths[0]
            validate_result_artifacts(path, allow_pdb=False)
            valid[key] = path
            row["output_present"] = True
            # An explicit native failure stays visible, even if a partial
            # publication left an independently auditable coordinate file.
            if row["generation_status"] != "failed":
                row["generation_status"] = "generated"
        except (OSError, EOFError, ValueError, TypeError) as error:
            row.update(
                generation_status="failed",
                stage="output_validation",
                error_type=type(error).__name__,
                error=str(error),
            )
    ledger["unexpected_results"] = unexpected
    if inference_error is not None:
        ledger["inference_error"] = inference_error
    states = [row["generation_status"] for row in ledger["designs"].values()]
    for state in ("generated", "failed", "not_run"):
        ledger[f"{state}_designs"] = states.count(state)
    complete = (
        states.count("generated") == len(states)
        and not unexpected
        and not ledger.get("ledger_error")
        and inference_error is None
    )
    ledger["status"] = "completed" if complete else ("partial" if valid else "failed")
    _atomic_json(ledger_path, ledger)
    return ledger, valid


def _audit_generated_design(
    run_dir: Path,
    example_id: str,
    result_json: Path,
    assignment: DesignSamplingAssignment,
    assembly: Any,
    screening_config: dict[str, Any],
) -> dict[str, Any]:
    """Audit one committed design; a broken audit cannot hide other outputs."""
    design_id = result_json.stem.removesuffix("_model_0")
    audit_directory = run_dir / "audits" / design_id
    record = {
        **assignment.__dict__,
        "example_id": example_id,
        "design_id": design_id,
        "compiled_input": str(assembly.input_path),
        "result_json": str(result_json),
        "generated": True,
        "contract_met": False,
        "contract_status": "not_evaluated",
        "chemical_status": "not_evaluated",
        "chemical_geometry": {"status": "not_evaluated", "passed": None},
        "task_and_chemical_status": "not_evaluated",
        "task_and_chemical_passed": None,
        "recommendation": "review_required",
        "accepted": False,
        "reports": [],
        "mobility_trajectory": None,
        "audit_status": "failed",
        "rejection_reason": None,
    }
    try:
        audit_outcome = run_result_audits(
            run_directory=run_dir,
            rfd3_input=assembly.input_path,
            result_json=result_json,
            semantic_audits=assembly.semantic_audits,
            output_directory=audit_directory,
            python=sys.executable,
            command_runner=_run,
        )
        record["reports"] = [str(path) for path in audit_outcome.reports]
        if audit_outcome.mobility_trajectory is not None:
            record["mobility_trajectory"] = str(audit_outcome.mobility_trajectory)
        accepted = True
        try:
            gate_result_audits(
                audit_outcome.reports, python=sys.executable, command_runner=_run
            )
        except RuntimeError as error:
            accepted = False
            record["rejection_reason"] = str(error)
        screening_path = audit_directory / "screening_advice.json"
        screening = write_advisory_screening(
            screening_path,
            audit_outcome.reports,
            mode=str(screening_config.get("mode", "advisory")),
            protocol=str(screening_config.get("protocol", "auto")),
            result_json=result_json,
        )
        decision_path = write_decision_explanation(
            audit_directory / "decision_explanation.json",
            result_json=result_json,
            compiled_input=assembly.input_path,
            reports=audit_outcome.reports,
            screening=screening,
        )
        contract_status = screening["contract_status"]
        chemical_geometry = screening.get(
            "chemical_geometry", {"status": "not_evaluated", "passed": None}
        )
        joint_status = joint_task_and_chemical_status(
            contract_status, chemical_geometry
        )
        record.update(
            contract_met=contract_status == "met",
            contract_status=contract_status,
            chemical_status=screening.get("chemical_status", "not_evaluated"),
            chemical_geometry=chemical_geometry,
            task_and_chemical_status=joint_status["status"],
            task_and_chemical_passed=joint_status["passed"],
            recommendation=screening["recommendation"],
            screening_advice=str(screening_path),
            decision_explanation=str(decision_path),
            accepted=accepted,
            audit_status="completed",
        )
    except Exception as error:
        record.update(
            audit_error_type=type(error).__name__,
            audit_error=str(error),
            rejection_reason=f"Audit did not complete: {error}",
        )
    return record


def _sampling_assignments(
    config: dict[str, Any],
) -> tuple[DesignSamplingAssignment, ...]:
    """Resolve pose/diffusion semantics for current and legacy frontends."""

    topology = config["topology"]
    sampling = config["sampling"]
    requested = int(sampling.get("designs", 1))
    if topology["kind"] == "user_design":
        design = load_user_design(topology["config"])
        assignments = design_sampling_assignments(compile_sampling_plan(design))
        if len(assignments) != requested:
            raise ValueError(
                "Frozen public design and execution envelope disagree on "
                "sampling.designs"
            )
        return assignments

    # Compatibility topologies did not declare a pose distribution.  Keep
    # their one-pose behavior but make every diffusion trajectory explicit.
    return tuple(
        DesignSamplingAssignment(
            design_index=index,
            pose_index=0,
            replicate_index=index,
            pose_seed=None,
            diffusion_seed=int(sampling["seed"]) + index,
        )
        for index in range(requested)
    )


def _uses_stochastic_pose_sampling(config: dict[str, Any]) -> bool:
    """Return whether this run intentionally varies assembly-level pose."""

    topology = config["topology"]
    if topology["kind"] != "user_design":
        return False
    design = load_user_design(topology["config"])
    return pose_plan_is_stochastic(compile_sampling_plan(design))


def _merged_rfd3_input(
    destination: Path,
    *,
    assemblies: dict[int, Any],
    assignments: tuple[DesignSamplingAssignment, ...],
) -> tuple[Path, dict[str, DesignSamplingAssignment]]:
    """Create one multi-example RFD3 input without duplicating user YAMLs."""

    resolved_destination = destination.resolve()
    colliding_inputs = [
        assembly.input_path
        for assembly in assemblies.values()
        if assembly.input_path.resolve() == resolved_destination
    ]
    if len(assignments) > 1 and colliding_inputs:
        raise ValueError(
            "Merged RFD3 input must not overwrite a pose-specific compiled "
            f"input: {resolved_destination}"
        )

    merged: dict[str, Any] = {}
    by_example: dict[str, DesignSamplingAssignment] = {}
    for assignment in assignments:
        assembly = assemblies[assignment.pose_index]
        payload = json.loads(assembly.input_path.read_text(encoding="utf-8"))
        source = next(iter(payload.values()))
        source_input = Path(str(source["input"]))
        if not source_input.is_absolute():
            source_input = (assembly.input_path.parent / source_input).resolve()
        source["input"] = str(source_input)
        source["extra"] = dict(source.get("extra") or {})
        mapping = source["extra"].get("fixed_input_mapping")
        if mapping is not None:
            mapping_path = Path(mapping["file"])
            if not mapping_path.is_absolute():
                # The merged JSON lives above the pose-specific compiler
                # directory. Keep its precision identity sidecar bound to
                # the same source file as the original one-example input.
                source["extra"]["fixed_input_mapping"] = {
                    **mapping,
                    "file": str((assembly.input_path.parent / mapping_path).resolve()),
                }
        source["extra"].update(
            {
                "mosaic_design_index": assignment.design_index,
                "mosaic_pose_index": assignment.pose_index,
                "mosaic_pose_seed": assignment.pose_seed,
                "mosaic_diffusion_seed": assignment.diffusion_seed,
                "mosaic_replicate_index": assignment.replicate_index,
                "mosaic_batch_protocol": 1,
                "mosaic_example_id": _design_example_id(assignment),
            }
        )
        example_id = _design_example_id(assignment)
        merged[example_id] = source
        by_example[example_id] = assignment

    _atomic_json(destination, merged)
    return destination, by_example


def _sampler_example(rfd3_input: Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(rfd3_input, dict):
        return rfd3_input
    payload = json.loads(rfd3_input.read_text(encoding="utf-8"))
    return next(iter(payload.values()))


def _motif_mobility_runtime(rfd3_input: Path | dict[str, Any]) -> tuple[bool, str]:
    """Resolve sampler switches from compiler-emitted orbit mobility."""

    example = _sampler_example(rfd3_input)
    orbits = (example.get("extra") or {}).get("motif_constraint_orbits", [])
    mobile = [orbit for orbit in orbits if orbit.get("mobility_mode") == "orbit_rigid"]
    if not mobile:
        return False, "denoiser"
    proposals = {orbit.get("mobility_proposal") for orbit in mobile}
    if proposals == {"denoiser_fit"}:
        return True, "denoiser"
    if proposals == {"hoyeung_ca_rigid"}:
        return True, "hoyeung_ca_rigid"
    if proposals == {"scaffold_objectives"}:
        return True, "scaffold_boundary"
    raise ValueError(
        "One RFD3 run cannot mix or omit motif mobility proposal sources: "
        f"{sorted(str(value) for value in proposals)}"
    )


def _graph_interface_guidance_runtime(rfd3_input: Path | dict[str, Any]) -> bool:
    """Enable the shared sampler field for output-stage contact edges."""

    example = _sampler_example(rfd3_input)
    relations = (example.get("extra") or {}).get("assembly_interface_relations", [])
    return any(
        bool(relation.get("required", True))
        and relation.get("satisfaction_stage") == "output"
        and (relation.get("target_geometry") or {}).get("mode")
        == "geometric_constraints"
        for relation in relations
    )


def _symmetric_scaffold_packing_runtime(rfd3_input: Path | dict[str, Any]) -> bool:
    """Enable explicit generated-scaffold packing for cyclic seed designs."""

    example = _sampler_example(rfd3_input)
    plan = (example.get("extra") or {}).get("automatic_symmetric_scaffold_packing")
    return isinstance(plan, dict) and plan.get("mode") == "symmetric_generated"


def _generated_polymer_continuity_runtime(
    rfd3_input: Path | dict[str, Any],
) -> dict[str, Any] | None:
    """Resolve compiler-owned generated-chain geometry protection."""

    example = _sampler_example(rfd3_input)
    plan = (example.get("extra") or {}).get("generated_polymer_continuity_guidance")
    if not isinstance(plan, dict) or not bool(plan.get("enabled")):
        return None
    return plan


def _generated_cross_chain_topology_runtime(
    rfd3_input: Path | dict[str, Any],
) -> dict[str, Any] | None:
    """Resolve compiler-owned generated-run routing protection."""

    example = _sampler_example(rfd3_input)
    plan = (example.get("extra") or {}).get("generated_cross_chain_topology_guidance")
    if not isinstance(plan, dict) or not bool(plan.get("enabled")):
        return None
    return plan


def _resolved_guidance_overrides(
    rfd3_input: Path | dict[str, Any],
) -> tuple[str, ...]:
    """Read all compiler-resolved guidance values from the frozen input."""

    example = _sampler_example(rfd3_input)
    preferences = (example.get("extra") or {}).get("resolved_design_preferences")
    if not preferences:
        return ()
    return ResolvedDesignPreferences.model_validate(preferences).hydra_overrides()


def _sampler_dispatch_overrides(
    sampling: dict[str, Any], rfd3_input: Path | dict[str, Any]
) -> dict[str, Any]:
    """Resolve the same sampler overrides for CPU preflight and inference.

    In particular, the official control must retain legacy/independent flags;
    the preflight must not silently substitute public exact-Mosaic defaults.
    Compiler guidance overrides precede the explicit minimal ablation policy.
    Both preflight and inference consume this one final mapping.
    """

    if sampling.get("preset") == "exact_minimal" and isinstance(rfd3_input, Path):
        from rfd3_mosaic.minimal_control import resolve_minimal_control

        for example in json.loads(rfd3_input.read_text()).values():
            resolve_minimal_control(sampling, example, {})
    rfd3_input = _sampler_example(rfd3_input)
    mobility_enabled, proposal = _motif_mobility_runtime(rfd3_input)
    sampler = {
        **sampling["sampler"],
        **({"num_timesteps": sampling["timesteps"]} if "timesteps" in sampling else {}),
        "symmetry_execution_backend": sampling["execution_backend"],
        **({"symmetry_neighbour_radius": sampling["neighbour_radius"]} if "neighbour_radius" in sampling else {}),
        "enable_orbit_rigid_motif_mobility": mobility_enabled,
        "motif_mobility_proposal_source": proposal,
        "motif_mobility_apply_updates": True,
        "enable_graph_interface_guidance": _graph_interface_guidance_runtime(rfd3_input),
        "enable_symmetric_scaffold_packing": _symmetric_scaffold_packing_runtime(rfd3_input),
    }
    exact = (
        sampler["symmetry_state_mode"] == "orbit_average"
        and sampler["symmetry_noise_mode"] == "coupled"
    )
    # The official legacy control must not inherit optional exact-Mosaic
    # geometry safeguards from compiler metadata.
    continuity = _generated_polymer_continuity_runtime(rfd3_input) if exact else None
    topology = _generated_cross_chain_topology_runtime(rfd3_input) if exact else None
    sampler["enable_generated_polymer_continuity_guidance"] = continuity is not None
    sampler["enable_generated_cross_chain_topology_guidance"] = topology is not None
    if continuity is not None:
        sampler.update({
            "generated_polymer_continuity_target_ca_distance": continuity.get("target_ca_distance", 3.8),
            "generated_polymer_continuity_tolerance": continuity.get("tolerance", 0.5),
            "generated_polymer_continuity_iterations": continuity.get("projection_iterations", 64),
        })
    if topology is not None:
        sampler["generated_routing_ownership_weight"] = topology.get("routing_ownership_weight", 1.0)
        for name, default in (("routing_clearance", 3.2), ("routing_anchor_taper_residues", 2.0),
                              ("routing_tolerance", 1e-3)):
            sampler["generated_" + name] = topology.get(name, default)
    for argument in _resolved_guidance_overrides(rfd3_input):
        name, value = argument.removeprefix("++inference_sampler.").split("=", 1)
        sampler[name] = yaml.safe_load(value)
    if proposal == "hoyeung_ca_rigid":
        sampler.update(enable_graph_interface_guidance=False, enable_symmetric_scaffold_packing=False, enable_assembly_robust_capture=False, assembly_capture_weight=0.0, scaffold_core_intra_chain_weight=0.0, scaffold_core_inter_chain_excess_penalty=0.0, interface_seed_compactness_weight=0.0, measure_scaffold_core=False)
    if sampling.get("control_diagnostics", False):
        sampler["enable_control_diagnostics"] = True
    if sampling.get("preset") == "exact_minimal":
        from rfd3_mosaic.minimal_control import resolve_minimal_control

        sampler = resolve_minimal_control(sampling, rfd3_input, sampler)
    return sampler


def _sampler_inference_arguments(sampling: dict[str, Any], rfd3_input: Path) -> list[str]:
    """Serialize the already-prevalidated mapping using native Hydra syntax."""
    existing = {"kind", "num_timesteps", "allow_realignment"}
    return [
        ("" if name in existing else "++") + "inference_sampler." + name + "="
        + ("null" if value is None else str(value))
        for name, value in _sampler_dispatch_overrides(sampling, rfd3_input).items()
    ]


def _requires_assembly_pose_feasibility(rfd3_input: Path) -> bool:
    """Return whether compiler-resolved semantics require the finite-group gate."""

    payload = json.loads(rfd3_input.read_text(encoding="utf-8"))
    example = next(iter(payload.values()))
    extra = example.get("extra") or {}
    cross_chain_topology = extra.get("generated_cross_chain_topology_guidance")
    # A two-anchor generated route has a compiler-declared chain owner even
    # when every supplied component is absolutely locked.  In that case the
    # pre-RFD3 pose gate is *more* important, not less: runtime SE(3) capture
    # cannot move the anchors out of an impossible corridor.  Previously this
    # gate was coupled only to movable-orbit robust capture, which allowed
    # locked poses already diagnosed as crossing the axis, another fixed
    # component, or an incompatible terminal tangent to enter diffusion.
    if isinstance(cross_chain_topology, dict) and bool(
        cross_chain_topology.get("enabled")
    ):
        return True
    preferences = extra.get("resolved_design_preferences")
    if not preferences:
        return False
    resolved = ResolvedDesignPreferences.model_validate(preferences)
    return bool(
        resolved.sampler_overrides.get("enable_assembly_robust_capture", False)
        or resolved.sampler_overrides.get(
            "enable_supplied_interface_robust_capture", False
        )
    )


def _requires_supplied_interface_pose_feasibility(rfd3_input: Path) -> bool:
    """Backward-compatible name for the generic assembly pose gate."""

    return _requires_assembly_pose_feasibility(rfd3_input)


def _require_compiled_pose_feasibility(
    compiled_input: Path,
    manifest_path: Path,
) -> dict[str, Any] | None:
    """Fail one sampled pose before RFD3 when its required geometry is invalid."""

    payload = json.loads(compiled_input.read_text(encoding="utf-8"))
    example = next(iter(payload.values()))
    extra = example.get("extra") or {}
    if (
        extra.get("mosaic_scaffold_contract") is not None
        or extra.get("scaffold_input") is not None
    ):
        from rfd3_mosaic.scaffold_input import audit_prepared_scaffold_input

        return audit_prepared_scaffold_input(
            example, input_directory=compiled_input.parent
        )
    if not _requires_assembly_pose_feasibility(compiled_input):
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = manifest.get("validation") or {}
    report = validation.get("assembly_pose_feasibility") or validation.get(
        "supplied_interface_pose_feasibility"
    )
    if not isinstance(report, dict) or not bool(report.get("evaluated")):
        raise ValueError(
            "Assembly pose feasibility was required but the compiler could "
            "not identify a finite-group rigid orbit"
        )
    if not bool(report.get("passed")):
        reasons = report.get("failure_reasons") or ["unspecified geometry failure"]
        raise ValueError("Pre-RFD3 assembly pose rejected: " + "; ".join(reasons))
    return report


def _record_worker_state(
    config: dict[str, Any],
    run_dir: Path,
    state: str,
    *,
    error: str | None = None,
) -> None:
    """Update the optional operational index without risking science output."""

    try:
        output = config["output"]
        update_run_state(
            root=output["root"],
            job_id=run_dir.name,
            state=state,
            experiment=str(config["name"]),
            campaign=str(output["campaign"]),
            run_directory=run_dir,
            error=error,
        )
    except (KeyError, OSError, TypeError, ValueError) as index_error:
        print(
            f"WARNING: could not update the RFD3-Mosaic run index: {index_error}",
            flush=True,
        )


def _verify_render_identity(
    config: dict[str, Any],
    *,
    source_root: Path | None = None,
) -> None:
    """Reject queued work whose source, inputs, or checkpoint changed."""

    provenance = config.get("provenance") or {}
    identity = provenance.get("render_identity")
    if not isinstance(identity, dict):
        raise RuntimeError(
            "Resolved configuration lacks the required render_identity contract"
        )
    if int(identity.get("schema_version", 0)) != 1:
        raise RuntimeError("Unsupported render_identity schema version")
    expected_repository = identity.get("repository")
    if not isinstance(expected_repository, dict):
        raise RuntimeError("render_identity lacks repository provenance")
    source_snapshot = identity.get("source_snapshot")
    if source_snapshot is None:
        verify_repository_identity(
            expected_repository,
            Path(config["project_directory"]),
        )
    else:
        if not isinstance(source_snapshot, dict):
            raise RuntimeError("Invalid source_snapshot identity")
        if int(source_snapshot.get("schema_version", 0)) != 1:
            raise RuntimeError("Unsupported source_snapshot schema version")
        archive = source_snapshot.get("archive")
        if not isinstance(archive, dict):
            raise RuntimeError("source_snapshot lacks archive identity")
        verify_file_identities([archive])
        if source_root is None:
            raise RuntimeError(
                "A source_root is required for snapshot-backed execution"
            )
        verify_source_snapshot_tree(
            source_root,
            expected_manifest_sha256=str(source_snapshot["manifest_sha256"]),
        )
    records = identity.get("files")
    if not isinstance(records, list) or not records:
        raise RuntimeError("render_identity lacks frozen runtime dependencies")
    # Authoring inputs are provenance once their values have been resolved;
    # they are not runtime dependencies.  In particular, editing an
    # experiment/profile while an older job is queued must not invalidate the
    # already frozen job.  Keep compatibility with schema-v1 render records
    # that still placed these roles in ``files``.
    runtime_records = [
        record
        for record in records
        if str(record.get("role")) not in _AUTHORING_SOURCE_ROLES
    ]
    if not runtime_records:
        raise RuntimeError("render_identity lacks executable runtime dependencies")
    verify_file_identities(runtime_records)
    checkpoint_record = identity.get("checkpoint")
    if not isinstance(checkpoint_record, dict):
        raise RuntimeError("render_identity lacks checkpoint identity")
    resources = config["resources"]
    if (
        Path(str(checkpoint_record.get("path"))).resolve()
        != Path(resources["checkpoint"]).resolve()
    ):
        raise RuntimeError("Resolved checkpoint path differs from render identity")
    if checkpoint_record.get("sha256") != resources.get("checkpoint_sha256"):
        raise RuntimeError("Resolved checkpoint digest differs from render identity")
    verify_file_identities([checkpoint_record])


def execute(
    resolved_config: Path,
    run_dir: Path,
    *,
    source_root: Path | None = None,
) -> None:
    if (run_dir / "input").exists() or (run_dir / "design_outcomes.json").exists():
        raise ExistingRunError(
            "Run directory already contains frozen inputs or a design ledger; "
            "retain it for audit and submit remaining designs to a new run directory"
        )
    config = _load(resolved_config)
    run_dir.mkdir(parents=True, exist_ok=True)
    frozen = run_dir / "resolved_config.yaml"
    shutil.copy2(resolved_config, frozen)
    source_provenance = resolved_config.with_name("provenance.json")
    if not source_provenance.is_file():
        raise RuntimeError(f"Submission provenance is missing: {source_provenance}")
    submission_provenance = json.loads(source_provenance.read_text(encoding="utf-8"))
    expected_resolved_sha = submission_provenance.get("resolved_config_sha256")
    observed_resolved_sha = _sha256(resolved_config)
    if expected_resolved_sha != observed_resolved_sha:
        raise RuntimeError(
            "Resolved configuration changed after render: "
            f"{expected_resolved_sha!r} != {observed_resolved_sha!r}"
        )
    _verify_render_identity(config, source_root=source_root)
    shutil.copy2(source_provenance, run_dir / "provenance.json")

    resources = config["resources"]
    runtime_provenance_path = run_dir / "runtime_provenance.json"
    runtime_provenance = collect_runtime_provenance(
        Path(config["project_directory"]),
        checkpoint=Path(resources["checkpoint"]),
        checkpoint_sha256=resources.get("checkpoint_sha256"),
    )
    runtime_provenance["execution_source_root"] = (
        str(source_root) if source_root is not None else None
    )
    runtime_provenance["source_snapshot"] = config["provenance"]["render_identity"].get(
        "source_snapshot"
    )
    runtime_provenance_path.write_text(
        json.dumps(runtime_provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    started = {
        "status": "running",
        "experiment": config["name"],
        "topology": config["topology"]["kind"],
        "resolved_config_sha256": _sha256(frozen),
        "runtime_provenance": str(runtime_provenance_path),
    }
    summary_path = run_dir / "experiment_summary.json"
    _atomic_json(summary_path, started)
    _record_worker_state(config, run_dir, "running")

    topology = config["topology"]
    sampling = config["sampling"]
    project = Path(config["project_directory"])
    input_directory = run_dir / "input"
    input_directory.mkdir()

    kind = topology["kind"]
    assignments = _sampling_assignments(config)
    _atomic_json(run_dir / "design_outcomes.json", _initial_outcome_ledger(assignments))
    stochastic_pose_sampling = _uses_stochastic_pose_sampling(config)
    unique_pose_indices = sorted({assignment.pose_index for assignment in assignments})
    stochastic_pose_population = len(unique_pose_indices) > 1
    assemblies: dict[int, Any] = {}
    accepted_pose_seeds: dict[int, int | None] = {}
    accepted_pose_feasibility: dict[int, dict[str, Any] | None] = {}
    prevalidation_reports: list[Path] = []
    for pose_index in unique_pose_indices:
        assignment = next(item for item in assignments if item.pose_index == pose_index)
        maximum_attempts = 64 if assignment.pose_seed is not None else 1
        # Even a completely fixed arrangement may have several diffusion
        # replicates.  Keep its one-example compiler input separate from the
        # merged multi-example engine input so every result audit can read
        # the exact one-example contract it was compiled from.
        isolate_compiled_pose = len(assignments) > 1
        pose_directory = (
            input_directory / f"pose_{pose_index:05d}"
            if stochastic_pose_population or isolate_compiled_pose
            else input_directory
        )
        for attempt in range(maximum_attempts):
            # A rejected proposal must not leave compiler artifacts that can
            # leak into its replacement.  This also covers a one-design run
            # whose declared pose distribution is stochastic.
            if pose_directory.exists() and stochastic_pose_sampling:
                shutil.rmtree(pose_directory)
            pose_directory.mkdir(parents=True, exist_ok=True)
            candidate_seed = (
                assignment.pose_seed + attempt * 1_000_003
                if assignment.pose_seed is not None
                else None
            )
            try:
                assembly = compile_experiment_assembly(
                    topology,
                    pose_directory,
                    project_directory=project,
                    experiment_name=config["name"],
                    pose_seed=candidate_seed,
                    example_id=f"pose_{pose_index:05d}",
                )
                feasibility = _require_compiled_pose_feasibility(
                    assembly.input_path,
                    pose_directory / "manifest.json",
                )
                prevalidation_report = pose_directory / "rfd3_prevalidation.json"
                sampler_config = pose_directory / "prevalidation_sampler.json"
                _atomic_json(
                    sampler_config,
                    _sampler_dispatch_overrides(sampling, assembly.input_path),
                )
                _run(
                    [
                        sys.executable,
                        "-m",
                        "rfd3_mosaic.rfd3_prevalidate",
                        "--input",
                        str(assembly.input_path),
                        "--report",
                        str(prevalidation_report),
                        "--sampler-config",
                        str(sampler_config),
                    ]
                )
            except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError):
                if attempt + 1 >= maximum_attempts:
                    raise
                continue
            assemblies[pose_index] = assembly
            accepted_pose_seeds[pose_index] = candidate_seed
            accepted_pose_feasibility[pose_index] = feasibility
            prevalidation_reports.append(prevalidation_report)
            break

    assignments = tuple(
        replace(
            assignment,
            pose_seed=accepted_pose_seeds[assignment.pose_index],
        )
        for assignment in assignments
    )
    rfd3_input, example_assignments = _merged_rfd3_input(
        input_directory / "rfd3_input.json",
        assemblies=assemblies,
        assignments=assignments,
    )
    pose_manifest_path = run_dir / "pose_manifest.json"
    pose_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "selection_method": (
                    "seeded_hard_feasibility_rejection"
                    if stochastic_pose_sampling
                    else "fixed_pose_reuse"
                ),
                "distribution": (
                    "declared_radius_axial_times_haar_so3"
                    if stochastic_pose_sampling
                    else "fixed_input_pose"
                ),
                "requested_designs": len(assignments),
                "pose_scope": "task",
                "input_pose_shared_across_designs": len(assemblies) == 1,
                "runtime_mobility_independent_of_input_pose": True,
                "compiled_pose_count": len(assemblies),
                "model_load_count": 1,
                "assignments": [
                    {
                        **assignment.__dict__,
                        "compiled_input": str(
                            assemblies[assignment.pose_index].input_path
                        ),
                        "compiled_input_sha256": _sha256(
                            assemblies[assignment.pose_index].input_path
                        ),
                        "pre_rfd3_pose_feasibility": accepted_pose_feasibility[
                            assignment.pose_index
                        ],
                    }
                    for assignment in assignments
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    _atomic_json(
        run_dir / "sampling_manifest.json",
        {
            "schema_version": 1,
            "requested_designs": len(assignments),
            "assignments": [
                {
                    **assignment.__dict__,
                    "example_id": example_id,
                    "compiled_input": str(assemblies[assignment.pose_index].input_path),
                }
                for example_id, assignment in example_assignments.items()
            ],
        },
    )
    # Preserve the long-standing top-level report location while retaining
    # every pose-specific prevalidation beside its compiled input.
    if len(prevalidation_reports) == 1:
        shutil.copy2(
            prevalidation_reports[0],
            run_dir / "rfd3_prevalidation.json",
        )
    else:
        (run_dir / "rfd3_prevalidation.json").write_text(
            json.dumps(
                {
                    "passed": True,
                    "compiled_pose_count": len(prevalidation_reports),
                    "reports": [str(path) for path in prevalidation_reports],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    requested_designs = int(sampling.get("designs", 1))
    effective_sampler = _sampler_dispatch_overrides(sampling, assemblies[0].input_path)
    _atomic_json(
        run_dir / "effective_sampler.json",
        {
            "preset": sampling.get("preset"),
            "sampler": effective_sampler,
            "resolution_order": "preset, compiler, final minimal policy when requested",
        },
    )
    inference_command = [
        sys.executable,
        "-m",
        "rfd3.run_inference",
        *_sampler_inference_arguments(sampling, assemblies[0].input_path),
        f"out_dir={run_dir}",
        f"inputs={rfd3_input}",
        f"ckpt_path={resources['checkpoint']}",
        f"seed={sampling['seed']}",
        "diffusion_batch_size=1",
        "n_batches=1",
        f"low_memory_mode={sampling['low_memory_mode']}",
        "skip_existing=False",
        f"dump_trajectories={sampling['dump_trajectories']}",
        "prevalidate_inputs=True",
    ]
    plain_cif_directory = run_dir / "generated_structures_cif"
    inference_error = None
    try:
        with GeneratedCifMirror(run_dir, plain_cif_directory):
            _run(inference_command)
    except Exception as error:
        # The subprocess may have committed many designs before failing. Audit
        # those designs and preserve its error independently of audit outcomes.
        inference_error = f"{type(error).__name__}: {error}"
    ledger, valid_results = _reconcile_design_outcomes(
        run_dir,
        example_assignments,
        inference_error=inference_error,
    )
    expected_designs = requested_designs
    result_jsons = tuple(valid_results.values())
    design_results: list[dict[str, Any]] = []
    all_reports: list[Path] = []
    mobility_trajectories: list[Path] = []
    screening_config = config["sampling"].get("screening") or {
        "mode": "advisory",
        "protocol": "auto",
        "retain_all_outputs": True,
    }
    for example_id, result_json in valid_results.items():
        assignment = example_assignments[example_id]
        record = _audit_generated_design(
            run_dir,
            example_id,
            result_json,
            assignment,
            assemblies[assignment.pose_index],
            screening_config,
        )
        design_results.append(record)
        all_reports.extend(Path(path) for path in record["reports"])
        if record["mobility_trajectory"] is not None:
            mobility_trajectories.append(Path(record["mobility_trajectory"]))
        ledger["designs"][example_id].update(
            audit_status=record["audit_status"],
            contract_status=record["contract_status"],
            chemical_status=record["chemical_status"],
            chemical_geometry=record["chemical_geometry"],
            task_and_chemical_status=record["task_and_chemical_status"],
            task_and_chemical_passed=record["task_and_chemical_passed"],
        )
        if record.get("audit_error"):
            ledger["designs"][example_id]["audit_error"] = record["audit_error"]
        _atomic_json(run_dir / "design_outcomes.json", ledger)
    design_results.sort(key=lambda item: int(item["design_index"]))

    accepted_count = sum(bool(record["accepted"]) for record in design_results)
    rejected_count = len(design_results) - accepted_count
    contract_met_count = sum(bool(record["contract_met"]) for record in design_results)
    contract_flagged_count = sum(
        record["contract_status"] == "flagged" for record in design_results
    )
    contract_unevaluated_count = (
        len(design_results) - contract_met_count - contract_flagged_count
    )
    recommended_count = sum(
        record["recommendation"] == "recommended_for_next_stage"
        for record in design_results
    )
    chemical_pass_count = sum(
        record["chemical_geometry"].get("passed") is True
        for record in design_results
    )
    joint_pass_count = sum(
        record["task_and_chemical_passed"] is True for record in design_results
    )
    joint_failed_count = sum(
        record["task_and_chemical_passed"] is False for record in design_results
    )
    archive_error = None
    try:
        structure_archive = create_generated_cif_archive(
            result_jsons,
            run_dir / "generated_structures_cif.zip",
            requested_designs=expected_designs,
        )
    except Exception as error:
        structure_archive = None
        archive_error = f"{type(error).__name__}: {error}"
    audit_failed_count = sum(
        record["audit_status"] != "completed" for record in design_results
    )
    completed = (
        ledger["status"] == "completed"
        and audit_failed_count == 0
        and archive_error is None
    )
    status = "completed" if completed else ("partial" if design_results else "failed")

    completion = {
        "status": status,
        "generation_status": ledger["status"],
        "execution_completed": completed,
        "design_outcomes": str(run_dir / "design_outcomes.json"),
        "failed_designs": ledger["failed_designs"],
        "not_run_designs": ledger["not_run_designs"],
        "audit_execution": {
            "status": "failed" if audit_failed_count else "completed",
            "audited_designs": len(design_results) - audit_failed_count,
            "failed_designs": audit_failed_count,
        },
        "inference_error": inference_error,
        "archive_error": archive_error,
        "experiment": config["name"],
        "topology": kind,
        "resolved_config_sha256": _sha256(frozen),
        "requested_designs": expected_designs,
        "compiled_pose_count": len(assemblies),
        "pose_manifest": str(pose_manifest_path),
        "model_load_count": 1,
        "produced_designs": len(design_results),
        "generated_designs": ledger["generated_designs"],
        "contract_met_designs": contract_met_count,
        "contract_flagged_designs": contract_flagged_count,
        "contract_not_evaluated_designs": contract_unevaluated_count,
        "independent_chemical_pass_designs": chemical_pass_count,
        "independent_chemical_not_passed_designs": (
            len(design_results) - chemical_pass_count
        ),
        "joint_task_and_chemical_pass_designs": joint_pass_count,
        "joint_task_and_chemical_failed_designs": joint_failed_count,
        "joint_task_and_chemical_not_evaluated_designs": (
            len(design_results) - joint_pass_count - joint_failed_count
        ),
        "recommended_designs": recommended_count,
        "review_designs": len(design_results) - recommended_count,
        "screening": {
            **screening_config,
            "semantics": "advisory_non_destructive",
        },
        # Compatibility aliases retained for pre-advisory collectors.
        "accepted_designs": accepted_count,
        "rejected_designs": rejected_count,
        "design_results": design_results,
        "result_json": (str(result_jsons[0]) if len(result_jsons) == 1 else None),
        "result_jsons": [str(path) for path in result_jsons],
        "structure_archive": structure_archive,
        "plain_cif_directory": str(plain_cif_directory),
        "plain_cif_manifest": str(plain_cif_directory / "manifest.json"),
        "reports": [str(path) for path in all_reports],
        "runtime_provenance": str(runtime_provenance_path),
        "mobility_trajectory": (
            str(mobility_trajectories[0]) if len(mobility_trajectories) == 1 else None
        ),
        "mobility_trajectories": [str(path) for path in mobility_trajectories],
    }
    _atomic_json(summary_path, completion)
    _record_worker_state(config, run_dir, status)
    print(
        f"RFD3-Mosaic experiment {status}: "
        f"generated={len(design_results)}/{expected_designs} "
        f"contract_met={contract_met_count} "
        f"recommended={recommended_count}",
        flush=True,
    )
    if not completed:
        raise RuntimeError(
            f"Mosaic run {status}: generated={ledger['generated_designs']}/{expected_designs}, "
            f"failed={ledger['failed_designs']}, not_run={ledger['not_run_designs']}, "
            f"audit_failed={audit_failed_count}; see experiment_summary.json and design_outcomes.json"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolved-config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--source-root", type=Path)
    arguments = parser.parse_args()
    run_dir = arguments.run_dir.resolve()
    try:
        execute(
            arguments.resolved_config.resolve(),
            run_dir,
            source_root=(
                arguments.source_root.resolve()
                if arguments.source_root is not None
                else None
            ),
        )
    except ExistingRunError:
        # Do not let a mistaken rerun replace the original run's summary.
        raise
    except Exception as error:
        summary_path = run_dir / "experiment_summary.json"
        failed: dict[str, Any] = {
            "status": "failed",
            "execution_completed": False,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                if existing.get("status") == "partial":
                    failed["status"] = "partial"
                failed = {**existing, **failed}
        run_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = run_dir / "design_outcomes.json"
        if ledger_path.is_file():
            ledger = json.loads(ledger_path.read_text())
            for row in ledger.get("designs", {}).values():
                if row.get("generation_status") in ("pending", "running"):
                    row.update(
                        generation_status=(
                            "failed"
                            if row["generation_status"] == "running"
                            else "not_run"
                        ),
                        reason="worker_stopped",
                    )
            states = [
                row["generation_status"] for row in ledger.get("designs", {}).values()
            ]
            for state in ("generated", "failed", "not_run"):
                ledger[f"{state}_designs"] = states.count(state)
            if ledger.get("status") == "running":
                ledger["status"] = "partial" if "generated" in states else "failed"
            _atomic_json(ledger_path, ledger)
            failed.update(
                requested_designs=len(states),
                generated_designs=states.count("generated"),
                failed_designs=states.count("failed"),
                not_run_designs=states.count("not_run"),
                generation_status=ledger["status"],
                design_outcomes=str(ledger_path),
            )
        _atomic_json(summary_path, failed)
        try:
            config = _load(arguments.resolved_config.resolve())
        except (OSError, TypeError, ValueError):
            config = None
        if config is not None:
            _record_worker_state(config, run_dir, failed["status"], error=str(error))
        raise


if __name__ == "__main__":
    main()
