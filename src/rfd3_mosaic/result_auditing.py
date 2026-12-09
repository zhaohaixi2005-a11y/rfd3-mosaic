"""Shared result-audit lifecycle for live and already completed RFD3 runs."""

from __future__ import annotations

import gzip
import json
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from rfd3_mosaic.assembly_compiler import (
    CompiledAudit,
    compile_audit_requirements,
)
from rfd3_mosaic.assembly_frontends import AuditRequirement
from rfd3_mosaic.audit_evidence import BINDING_NAME, audit_evidence
from rfd3_mosaic.rfd3_audit_gate import failed_audit_paths
from rfd3_mosaic.rfd3_mobility_audit import write_mobility_trajectory

CommandRunner = Callable[[list[str]], None]


def validate_result_artifacts(result_json: Path, *, allow_pdb: bool = True) -> Path:
    """Require one readable, nonempty final structure beside result metadata."""
    if not isinstance(json.loads(result_json.read_text(encoding="utf-8")), dict):
        raise ValueError("Result metadata must be a JSON object")
    suffixes = (".cif.gz", ".cif", ".pdb") if allow_pdb else (".cif.gz", ".cif")
    structures = [
        path
        for suffix in suffixes
        if (path := result_json.with_suffix(suffix)).is_file()
    ]
    if len(structures) != 1:
        raise ValueError("A generated design requires exactly one final structure")
    structure = structures[0]
    opener = gzip.open if structure.suffix == ".gz" else open
    total = 0
    with opener(structure, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            total += len(block)
    if not total:
        raise ValueError("Generated structure is empty")
    return structure


@dataclass(frozen=True)
class ResultAuditOutcome:
    """Artifacts written by one topology-neutral post-inference audit pass."""

    reports: tuple[Path, ...]
    mobility_trajectory: Path | None


def run_command(command: list[str]) -> None:
    """Run one audit command with the same visible contract as the worker."""

    print("+ " + shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def find_result_jsons(run_directory: str | Path) -> tuple[Path, ...]:
    """Return every independently sampled result metadata file in order."""

    root = Path(run_directory)
    candidates = tuple(sorted(root.glob("*model_0.json")))
    if not candidates:
        raise RuntimeError(
            "Expected at least one model_0 metadata JSON, observed "
            f"{[str(path) for path in candidates]}"
        )
    return candidates


def find_result_json(run_directory: str | Path) -> Path:
    """Require one result for compatibility with one-design callers."""

    candidates = find_result_jsons(run_directory)
    if len(candidates) != 1:
        raise RuntimeError(
            "Expected exactly one model_0 metadata JSON, observed "
            f"{[str(path) for path in candidates]}"
        )
    return candidates[0]


def generation_completeness(
    run_directory: Path,
    result_jsons: tuple[Path, ...],
    *,
    resolved_config: Mapping[str, Any],
    previous_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Check the frozen requested cohort, independently of audit success.

    Modern runs bind every result to a pose-manifest assignment. Older runs
    without assignments retain count-based compatibility, explicitly labelled
    as such; auditing an available subset never changes the requested count.
    """
    requested = (resolved_config.get("sampling") or {}).get(
        "designs", previous_summary.get("requested_designs", 1)
    )
    if type(requested) is not int or requested < 1:
        raise ValueError("Frozen requested design count must be a positive integer")
    expected: list[str] = []
    manifest_path = run_directory / "sampling_manifest.json"
    if not manifest_path.is_file():
        manifest_path = run_directory / "pose_manifest.json"
    source = "legacy_requested_count"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assignments = manifest.get("assignments")
        if not isinstance(assignments, list) or not assignments:
            raise ValueError("Frozen pose manifest has no design assignments")
        for item in assignments:
            values = [
                item.get(key)
                for key in ("design_index", "pose_index", "replicate_index")
            ]
            if any(type(value) is not int or value < 0 for value in values):
                raise ValueError("Frozen pose assignment has invalid design identity")
            canonical = (
                f"design_{values[0]:05d}_pose_{values[1]:05d}_rep_{values[2]:03d}"
            )
            if item.get("example_id", canonical) != canonical:
                raise ValueError(
                    "Frozen assignment example_id disagrees with its indices"
                )
            expected.append(canonical)
        if len(set(expected)) != len(expected) or len(expected) != requested:
            raise ValueError("Frozen pose assignments disagree with requested designs")
        source = manifest_path.name + ".assignments"
    else:
        payload = json.loads(
            find_compiled_input(run_directory).read_text(encoding="utf-8")
        )
        if payload and all(
            re.fullmatch(r"design_\d+_pose_\d+_rep_\d+", key) for key in payload
        ):
            expected = list(payload)
            if len(expected) != requested:
                raise ValueError(
                    "Frozen compiled examples disagree with requested designs"
                )
            source = "compiled_example_ids"
    missing: list[str] = []
    duplicates: list[str] = []
    unexpected: list[str] = []
    result_identities: dict[str, str] = {}
    if expected:
        counts = dict.fromkeys(expected, 0)
        for result in result_jsons:
            match = re.search(
                r"(?:^|_)(design_\d+_pose_\d+_rep_\d+)(?:_0)?_model_0\.json$",
                result.name,
            )
            if match is None or match[1] not in counts:
                unexpected.append(result.name)
            else:
                counts[match[1]] += 1
                result_identities[result.name] = match[1]
        missing = [key for key, count in counts.items() if count == 0]
        duplicates = [key for key, count in counts.items() if count > 1]
    ledger_incomplete: list[str] = []
    ledger_errors: dict[str, Any] = {}
    ledger_path = run_directory / "design_outcomes.json"
    if ledger_path.is_file():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        ledger_ids = ledger.get("expected_example_ids")
        if (
            not expected
            or not isinstance(ledger_ids, list)
            or len(ledger_ids) != len(expected)
            or set(ledger_ids) != set(expected)
        ):
            raise ValueError("Design outcome ledger disagrees with frozen assignments")
        outcomes = ledger.get("designs") or {}
        ledger_incomplete = [
            key
            for key in expected
            if (outcomes.get(key) or {}).get("generation_status") != "generated"
        ]
        ledger_errors = {
            key: ledger[key]
            for key in ("inference_error", "ledger_error", "unexpected_results")
            if ledger.get(key)
        }
        if ledger.get("status") != "completed":
            ledger_errors["generation_status"] = ledger.get("status")
    artifact_errors = {}
    for result in result_jsons:
        try:
            validate_result_artifacts(result)
        except (OSError, EOFError, ValueError) as error:
            artifact_errors[result.name] = str(error)
    return {
        "complete": len(result_jsons) == requested
        and not (
            missing
            or duplicates
            or unexpected
            or ledger_incomplete
            or ledger_errors
            or artifact_errors
        ),
        "identity_verified": bool(expected),
        "source": source,
        "expected_count": requested,
        "observed_count": len(result_jsons),
        "missing_example_ids": missing,
        "duplicate_example_ids": duplicates,
        "unexpected_results": unexpected,
        "incomplete_outcome_ids": ledger_incomplete,
        "ledger_errors": ledger_errors,
        "artifact_errors": artifact_errors,
        "result_example_ids": result_identities,
    }


def find_compiled_input(run_directory: str | Path) -> Path:
    """Locate one frozen compiler input across current and legacy layouts."""

    root = Path(run_directory)
    candidates = [
        path
        for path in (
            root / "input" / "rfd3_input.json",
            root / "adapter" / "rfd3_input.json",
            root / "rfd3_input.json",
        )
        if path.is_file()
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            "Expected exactly one frozen rfd3_input.json, observed "
            f"{[str(path) for path in candidates]}"
        )
    return candidates[0].resolve()


def symmetry_multiplicity(rfd3_input: str | Path) -> int:
    payload = json.loads(Path(rfd3_input).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or len(payload) != 1:
        raise ValueError("Compiled RFD3 input must contain exactly one example")
    example = next(iter(payload.values()))
    return int(example["extra"]["symmetry_multiplicity"])


def run_result_audits(
    *,
    run_directory: str | Path,
    rfd3_input: str | Path,
    result_json: str | Path,
    semantic_audits: tuple[CompiledAudit, ...],
    output_directory: str | Path | None = None,
    python: str = sys.executable,
    command_runner: CommandRunner = run_command,
) -> ResultAuditOutcome:
    """Write every compiler-selected audit plus the universal scaffold audit."""

    root = Path(run_directory).resolve()
    input_path = Path(rfd3_input).resolve()
    if root != input_path and root not in input_path.parents:
        raise ValueError(
            "Post-hoc auditing requires the compiled input frozen inside "
            f"the run directory: {input_path}"
        )
    result_path = Path(result_json).resolve()
    report_root = (
        Path(output_directory).resolve() if output_directory is not None else root
    )
    if report_root != root and root not in report_root.parents:
        raise ValueError(
            "Result audit output must remain inside the frozen run directory: "
            f"{report_root}"
        )
    report_root.mkdir(parents=True, exist_ok=True)
    before = audit_evidence(
        compiled_input=input_path,
        result_json=result_path,
        reports=(),
        semantic_audits=semantic_audits,
    )
    # Stage the entire pass in a fresh directory.  Report existence then
    # proves this invocation wrote it, and an interrupted re-audit preserves
    # the previous complete report set instead of mixing two generations.
    with tempfile.TemporaryDirectory(
        prefix=".audit-pass-", dir=report_root
    ) as temporary:
        staged = _run_result_audits_staged(
            root=root,
            input_path=input_path,
            result_path=result_path,
            semantic_audits=semantic_audits,
            report_root=Path(temporary),
            python=python,
            command_runner=command_runner,
        )
        for report in staged.reports:
            payload = json.loads(report.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or type(payload.get("passed")) is not bool:
                raise ValueError(
                    f"Audit report lacks a boolean passed verdict: {report.name}"
                )
        evidence = audit_evidence(
            compiled_input=input_path,
            result_json=result_path,
            reports=staged.reports,
            semantic_audits=semantic_audits,
        )
        if {**evidence, "reports": {}} != before:
            raise RuntimeError(
                "Audit input or result changed while the audits were running"
            )
        binding = Path(temporary) / BINDING_NAME
        binding.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        for path in staged.reports:
            path.replace(report_root / path.name)
        trajectory = report_root / "mobility_trajectory.json"
        if staged.mobility_trajectory is not None:
            staged.mobility_trajectory.replace(trajectory)
        else:
            trajectory.unlink(missing_ok=True)
        # Publish the binding last: any interrupted publication is detected
        # by the next reuse attempt, even if its individual reports exist.
        binding.replace(report_root / BINDING_NAME)
        return ResultAuditOutcome(
            reports=tuple(report_root / path.name for path in staged.reports),
            mobility_trajectory=trajectory if staged.mobility_trajectory else None,
        )


def _run_result_audits_staged(
    *,
    root: Path,
    input_path: Path,
    result_path: Path,
    semantic_audits: tuple[CompiledAudit, ...],
    report_root: Path,
    python: str,
    command_runner: CommandRunner,
) -> ResultAuditOutcome:
    trajectory = report_root / "mobility_trajectory.json"
    has_trajectory = write_mobility_trajectory(
        result_json=result_path,
        output=trajectory,
    )
    reports: list[Path] = []
    for audit in semantic_audits:
        report = report_root / audit.report_name
        command_runner(
            audit.command(
                python=python,
                result_json=result_path,
                output_report=report,
            )
        )
        if not report.is_file():
            raise RuntimeError(
                f"Audit command did not write its required report: {report}"
            )
        reports.append(report)

    scaffold_report = report_root / "scaffold_validity_audit.json"
    command_runner(
        [
            python,
            "-m",
            "rfd3_mosaic.rfd3_scaffold_audit",
            "--result-json",
            str(result_path),
            "--rfd3-input",
            str(input_path),
            "--output",
            str(scaffold_report),
            "--expected-symmetry-multiplicity",
            str(symmetry_multiplicity(input_path)),
            "--report-only",
        ]
    )
    if not scaffold_report.is_file():
        raise RuntimeError(
            "Scaffold audit command did not write its required report: "
            f"{scaffold_report}"
        )
    reports.append(scaffold_report)
    return ResultAuditOutcome(
        reports=tuple(reports),
        mobility_trajectory=trajectory if has_trajectory else None,
    )


def gate_result_audits(
    reports: tuple[Path, ...],
    *,
    python: str = sys.executable,
    command_runner: CommandRunner = run_command,
) -> None:
    """Apply the canonical fail-closed audit gate to a complete report set."""

    # Keep these compatibility keyword arguments while the worker and older
    # callers transition from the subprocess gate.  The actual decision uses
    # the same function as ``python -m rfd3_mosaic.rfd3_audit_gate``.
    del python, command_runner
    if not reports:
        raise ValueError("A result audit pass produced no required reports")
    failed = failed_audit_paths(list(reports))
    if failed:
        raise RuntimeError(
            "Required result audits failed: " + ", ".join(path.name for path in failed)
        )
    print(
        "Required result audits: PASSED ("
        + ", ".join(path.name for path in reports)
        + ")",
        flush=True,
    )


def _single_compiled_example(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or len(payload) != 1:
        raise ValueError("Compiled RFD3 input must contain exactly one example")
    example = next(iter(payload.values()))
    if not isinstance(example, dict):
        raise ValueError("Compiled RFD3 example must be a JSON object")
    return example


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return payload


def _interface_seed_specification(
    *,
    compiled_directory: Path,
    config: Mapping[str, Any],
    extra: Mapping[str, Any],
) -> Path:
    """Find the frozen legacy interface-seed specification, fail closed."""

    candidates = [
        compiled_directory / "assembly_specification.yaml",
    ]
    topology = config.get("topology") or {}
    for value in (
        topology.get("config") if isinstance(topology, Mapping) else None,
        extra.get("interface_seed_config"),
    ):
        if value:
            candidates.append(Path(str(value)).expanduser())
    for candidate in candidates:
        if not candidate.is_file():
            continue
        payload = _load_yaml_mapping(candidate)
        if "interface_seed" in payload:
            return candidate.resolve()
    raise FileNotFoundError(
        "The frozen legacy interface-seed specification is unavailable; "
        "post-hoc auditing refuses to guess it"
    )


def infer_existing_run_audits(
    *,
    run_directory: str | Path,
    rfd3_input: str | Path,
    resolved_config: Mapping[str, Any],
) -> tuple[CompiledAudit, ...]:
    """Recover the audit plan from immutable run artifacts.

    The rules intentionally mirror ``lower_experiment_topology``.  No audit is
    inferred from whichever reports happen to exist, because an earlier crash
    may have occurred before writing the complete required set.
    """

    input_path = Path(rfd3_input).resolve()
    example = _single_compiled_example(input_path)
    extra = example.get("extra") or {}
    if not isinstance(extra, dict):
        raise ValueError("Compiled RFD3 extra metadata must be a mapping")
    topology = resolved_config.get("topology") or {}
    if not isinstance(topology, Mapping):
        raise ValueError("Resolved topology must be a mapping")
    kind = topology.get("kind")

    if kind == "interface_seed":
        requirements = [AuditRequirement.INTERFACE_GEOMETRY]
    elif kind in {"central_motif", "user_design"}:
        requirements = [AuditRequirement.EXACT_CONSTRAINT_ORBIT]
    else:
        raise ValueError(f"Unsupported or missing frozen topology kind {kind!r}")

    if kind == "user_design":
        relations = extra.get("assembly_interface_relations") or []
        if not isinstance(relations, list):
            raise ValueError("assembly_interface_relations must be a frozen list")
        if any(not isinstance(relation, dict) for relation in relations):
            raise ValueError(
                "Every frozen assembly interface relation must be a mapping"
            )
        if relations:
            requirements.append(AuditRequirement.ASSEMBLY_INTERFACE_RELATIONS)
        if any(
            bool(relation.get("required", True))
            and relation.get("satisfaction_stage") == "output"
            and (relation.get("target_geometry") or {}).get("mode")
            == "geometric_constraints"
            for relation in relations
        ):
            requirements.append(AuditRequirement.GRAPH_INTERFACE_GUIDANCE)
        automatic_packing = extra.get("automatic_symmetric_scaffold_packing")
        if (
            isinstance(automatic_packing, dict)
            and automatic_packing.get("mode") == "symmetric_generated"
        ):
            if AuditRequirement.GRAPH_INTERFACE_GUIDANCE not in requirements:
                requirements.append(AuditRequirement.GRAPH_INTERFACE_GUIDANCE)
        core_plan = extra.get("scaffold_core_guidance")
        # Backward-compatible discovery for runs frozen before the independent
        # scaffold-core plan was serialized.
        if not isinstance(core_plan, dict) and isinstance(automatic_packing, dict):
            if (
                float(automatic_packing.get("intra_chain_weight", 0.0)) > 0.0
                or float(automatic_packing.get("inter_chain_weight", 1.0)) < 1.0
            ):
                core_plan = automatic_packing
        if isinstance(core_plan, dict):
            if AuditRequirement.SCAFFOLD_CORE_GUIDANCE not in requirements:
                requirements.append(AuditRequirement.SCAFFOLD_CORE_GUIDANCE)
        orbits = extra.get("motif_constraint_orbits") or []
        if not isinstance(orbits, list):
            raise ValueError("motif_constraint_orbits must be a frozen list")
        if any(not isinstance(orbit, dict) for orbit in orbits):
            raise ValueError("Every frozen motif constraint orbit must be a mapping")
        if any(orbit.get("mobility_mode") == "orbit_rigid" for orbit in orbits):
            requirements.append(AuditRequirement.BOUNDED_COMPONENT_MOBILITY)

    mapping = input_path.parent / "mapping.json"
    specification: Path | None = None
    if kind == "interface_seed":
        if not mapping.is_file():
            raise FileNotFoundError(f"Frozen adapter mapping is missing: {mapping}")
        specification = _interface_seed_specification(
            compiled_directory=input_path.parent,
            config=resolved_config,
            extra=extra,
        )
    return compile_audit_requirements(
        tuple(requirements),
        compiled_input=input_path,
        adapter_mapping=mapping if kind == "interface_seed" else None,
        specification=specification,
        base_directory=resolved_config.get("project_directory"),
    )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


__all__ = [
    "ResultAuditOutcome",
    "find_compiled_input",
    "find_result_json",
    "find_result_jsons",
    "gate_result_audits",
    "infer_existing_run_audits",
    "run_result_audits",
    "symmetry_multiplicity",
    "utc_now",
]
