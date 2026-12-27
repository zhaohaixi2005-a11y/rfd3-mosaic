"""Run discovery, status aggregation and self-contained HTML reporting."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

from rfd3_mosaic.advisory_screening import build_advisory_screening
from rfd3_mosaic.run_artifacts import resolve_run_artifact
from rfd3_mosaic.run_index import read_run_record, valid_run_id
from rfd3_mosaic.run_layout import dated_run_directory

SCHEMA_VERSION = 1
AUDIT_GLOBS = (
    "rfd3_prevalidation.json",
    "*_audit.json",
)


@dataclass(frozen=True)
class RunReference:
    """Resolved connection between a scheduler job and its run artifacts."""

    job_id: str | None
    run_directory: Path | None
    submission_directory: Path | None = None


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON mapping in {path}")
    return payload


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return payload


def _run_directory_from_submission(directory: Path, job_id: str) -> Path:
    receipt_path = directory / "submission.json"
    if receipt_path.is_file():
        receipt = _load_json(receipt_path)
        expected = receipt.get("expected_run_directory")
        if expected:
            return Path(str(expected)).expanduser().resolve()
    resolved = _load_yaml(directory / "resolved_config.yaml")
    output = resolved.get("output") or {}
    root = Path(str(output["root"])).expanduser()
    run_date = output.get("run_date")
    if run_date:
        return dated_run_directory(
            root,
            run_day=str(run_date),
            experiment=str(resolved["name"]),
            job_id=job_id,
        )
    return (root / str(output["campaign"]) / str(resolved["name"]) / job_id).resolve()


def _reference_from_submission(directory: Path) -> RunReference:
    receipt = _load_json(directory / "submission.json")
    job_id = str(receipt.get("job_id") or "").strip()
    if not job_id:
        raise ValueError(f"Submission receipt has no job_id: {directory}")
    run_directory = _run_directory_from_submission(directory, job_id)
    return RunReference(
        job_id=job_id,
        run_directory=run_directory if run_directory.is_dir() else None,
        submission_directory=directory.resolve(),
    )


def _candidate_root(root: str | Path | None) -> Path:
    value = root or os.environ.get("RFD3_MOSAIC_RUN_ROOT")
    if value is None:
        raise ValueError("A run ID requires --root or RFD3_MOSAIC_RUN_ROOT")
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Run root does not exist: {path}")
    return path


def resolve_run_reference(
    target: str | Path,
    *,
    root: str | Path | None = None,
) -> RunReference:
    """Resolve a run directory, submission receipt, or executor run ID."""

    raw = str(target)
    path = Path(raw).expanduser()
    if path.exists():
        path = path.resolve()
        if path.is_file():
            if path.name != "submission.json":
                raise ValueError(
                    "A file run reference must be a submission.json receipt"
                )
            return _reference_from_submission(path.parent)
        if (path / "submission.json").is_file():
            return _reference_from_submission(path)
        job_id = path.name if valid_run_id(path.name) else None
        if (path / "experiment_summary.json").is_file() or job_id:
            return RunReference(job_id=job_id, run_directory=path)
        raise ValueError(f"Directory is neither a run nor submission directory: {path}")

    if not valid_run_id(raw):
        raise FileNotFoundError(f"Run reference does not exist: {path}")
    search_root = _candidate_root(root)
    indexed = read_run_record(search_root, raw)
    if indexed is not None:
        indexed_run = Path(str(indexed["run_directory"])).resolve()
        submission_value = indexed.get("submission_directory")
        indexed_submission = (
            Path(str(submission_value)).resolve() if submission_value else None
        )
        return RunReference(
            job_id=raw,
            run_directory=indexed_run if indexed_run.is_dir() else None,
            submission_directory=indexed_submission,
        )
    run_candidates = sorted(
        candidate.resolve()
        for candidate in search_root.rglob(raw)
        if candidate.is_dir()
        and candidate.name == raw
        and "software" not in candidate.parts
    )
    if len(run_candidates) > 1:
        raise ValueError(
            f"JobID {raw} matched multiple run directories: "
            + ", ".join(str(path) for path in run_candidates)
        )
    if run_candidates:
        return RunReference(job_id=raw, run_directory=run_candidates[0])

    submission_candidates = []
    for receipt_path in search_root.rglob("submission.json"):
        try:
            receipt = _load_json(receipt_path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if str(receipt.get("job_id")) == raw:
            submission_candidates.append(receipt_path.parent.resolve())
    if len(submission_candidates) > 1:
        raise ValueError(
            f"JobID {raw} matched multiple submission receipts: "
            + ", ".join(str(path) for path in submission_candidates)
        )
    if submission_candidates:
        return _reference_from_submission(submission_candidates[0])
    raise FileNotFoundError(
        f"No run directory or submission receipt for JobID {raw} under {search_root}"
    )


def _run_scheduler(command: list[str]) -> str | None:
    if shutil.which(command[0]) is None:
        return None
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    output = completed.stdout.strip()
    return output or None


def query_scheduler(job_id: str | None) -> dict[str, Any] | None:
    """Read Slurm without making scheduler state a reporting dependency."""

    if not job_id or job_id.startswith("local-"):
        return None
    output = _run_scheduler(
        [
            "sacct",
            "-j",
            job_id,
            "--starttime",
            "1970-01-01",
            "--format=JobIDRaw,JobName,Partition,State,ExitCode,Elapsed,NodeList",
            "-n",
            "-P",
        ]
    )
    if output:
        for line in output.splitlines():
            fields = line.split("|")
            if len(fields) >= 7 and fields[0] == job_id:
                return {
                    "source": "sacct",
                    "job_id": fields[0],
                    "job_name": fields[1],
                    "partition": fields[2],
                    "state": fields[3].split()[0],
                    "exit_code": fields[4],
                    "elapsed": fields[5],
                    "node_list": fields[6],
                }
    output = _run_scheduler(
        [
            "squeue",
            "-h",
            "-j",
            job_id,
            "-o",
            "%i|%j|%P|%T|%M|%N|%R",
        ]
    )
    if output:
        fields = output.splitlines()[0].split("|")
        if len(fields) >= 7:
            return {
                "source": "squeue",
                "job_id": fields[0],
                "job_name": fields[1],
                "partition": fields[2],
                "state": fields[3].upper(),
                "exit_code": None,
                "elapsed": fields[4],
                "node_list": fields[5],
                "reason": fields[6],
            }
    return None


def _audit_paths(run_directory: Path, worker: dict[str, Any]) -> list[Path]:
    paths: dict[Path, None] = {}
    declared_reports = list(worker.get("reports") or [])
    for value in declared_reports:
        path = resolve_run_artifact(run_directory, str(value), worker)
        paths[path.resolve()] = None
    # Once a worker or post-hoc audit writes an authoritative report list,
    # older same-named audits may still remain elsewhere in the immutable run
    # tree.  Do not mix those stale decisions back into current status.  The
    # prevalidation report is not part of result-audit lists, so retain one
    # canonical (shallowest) instance for execution provenance.
    patterns = ("rfd3_prevalidation.json",) if declared_reports else AUDIT_GLOBS
    for pattern in patterns:
        candidates: list[Path] = []
        for path in run_directory.rglob(pattern):
            if "software" not in path.parts:
                candidates.append(path.resolve())
        if pattern == "rfd3_prevalidation.json" and candidates:
            canonical = min(
                candidates,
                key=lambda path: (
                    len(path.relative_to(run_directory.resolve()).parts),
                    str(path),
                ),
            )
            paths[canonical] = None
        else:
            for path in candidates:
                paths[path] = None
    return sorted(paths)


def _audit_record(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": path.name,
        "path": str(path),
        "exists": path.is_file(),
        "passed": False,
    }
    if not path.is_file():
        record["error"] = "declared report is missing"
        return record
    try:
        payload = _load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        record["error"] = str(error)
        return record
    passed = payload.get("passed")
    if passed is None:
        passed = payload.get("status") == "passed"
        if payload.get("status") not in {"passed", "failed"}:
            record["error"] = "audit report has no valid decision"
            return record
    elif not isinstance(passed, bool):
        record["error"] = "audit report decision is not boolean"
        return record
    record.update(
        {
            "passed": passed is True,
            "status": payload.get("status"),
            "summary": payload.get("summary"),
            "assembly_shape_contract": payload.get("assembly_shape_contract"),
        }
    )
    return record


def _logical_state(
    worker: dict[str, Any],
    scheduler: dict[str, Any] | None,
) -> str:
    worker_state = str(worker.get("status") or "").lower()
    if worker_state in {"completed", "failed", "partial"}:
        return worker_state
    scheduler_state = str((scheduler or {}).get("state") or "").upper()
    if scheduler_state in {"PENDING", "CONFIGURING", "SUSPENDED"}:
        return "queued"
    if scheduler_state in {"RUNNING", "COMPLETING"}:
        return "running"
    if scheduler_state == "COMPLETED":
        return "completed_without_worker_summary"
    if scheduler_state:
        return "failed"
    if worker_state == "running":
        return "running"
    return "submitted" if scheduler is None else "unknown"


def _run_design_context(run_directory: Path | None) -> dict[str, Any] | None:
    """Recover the human-facing design identity from frozen run artifacts.

    A run name is not a sufficient provenance explanation.  In particular,
    engineering canaries may use repository reference inputs that are not the
    user's current biological target.  Prefer the frozen compiled input and
    provenance copied with the run so reports remain useful off-cluster.
    """

    if run_directory is None or not run_directory.is_dir():
        return None
    context: dict[str, Any] = {}
    resolved_path = run_directory / "resolved_config.yaml"
    if resolved_path.is_file():
        try:
            resolved = _load_yaml(resolved_path)
        except (OSError, ValueError, yaml.YAMLError):
            resolved = {}
        topology = resolved.get("topology") or {}
        sampling = resolved.get("sampling") or {}
        resources = resolved.get("resources") or {}
        context.update(
            {
                "topology_kind": topology.get("kind"),
                "authoring_config": topology.get("config"),
                "timesteps": sampling.get("timesteps"),
                "requested_designs": sampling.get("designs"),
                "seed": sampling.get("seed"),
                "profile": resources.get("profile_name"),
            }
        )

    compiled_path = run_directory / "input" / "rfd3_input.json"
    if compiled_path.is_file():
        try:
            payload = _load_json(compiled_path)
            examples = [value for value in payload.values() if isinstance(value, dict)]
            example = examples[0] if examples else {}
        except (OSError, ValueError, json.JSONDecodeError):
            examples = []
            example = {}
        if isinstance(example, dict):
            context["compiled_example_count"] = len(examples)
            source = example.get("input")
            if source is not None:
                source_path = Path(str(source)).expanduser()
                if not source_path.is_absolute():
                    source_path = (compiled_path.parent / source_path).resolve()
                # This is the materialized structure consumed by RFD3, not
                # necessarily the structure supplied by the user.  Keep the
                # distinction explicit so resolver runs never obscure where
                # their biological seed came from.
                context["compiled_input"] = str(source_path)
            symmetry = example.get("symmetry") or {}
            extra = example.get("extra") or {}
            preferences = extra.get("resolved_design_preferences")
            if isinstance(preferences, dict):
                context["resolved_preferences"] = preferences
            assembly_shape = extra.get("assembly_shape")
            if isinstance(assembly_shape, dict):
                context["assembly_shape"] = assembly_shape
            if isinstance(symmetry, dict):
                context["symmetry"] = symmetry.get("id")
            relations = extra.get("assembly_interface_relations") or []
            stages = {
                str(relation.get("satisfaction_stage"))
                for relation in relations
                if isinstance(relation, dict)
            }
            if "output" in stages:
                task = "create_symmetric_interface"
            elif "input" in stages:
                task = "preserve_supplied_geometry"
            else:
                task = "fixed_geometry_scaffolding"
            context.update(
                {
                    "task": task,
                    "symmetry_multiplicity": extra.get("symmetry_multiplicity"),
                    "fixed_component_count": len(
                        extra.get("motif_constraint_orbits") or []
                    ),
                }
            )
            interface_instances: dict[str, int] = {}
            for relation in relations:
                if not isinstance(relation, dict):
                    continue
                interface_id = relation.get("source_interface_id")
                if interface_id is None:
                    continue
                label = str(interface_id)
                interface_instances[label] = interface_instances.get(label, 0) + 1
            if interface_instances:
                context["interface_instances"] = interface_instances

    input_directory = run_directory / "input"
    manifest_paths = [input_directory / "manifest.json"]
    manifest_paths.extend(sorted(input_directory.glob("pose_*/manifest.json")))
    source_inputs_by_path: dict[str, dict[str, Any]] = {}
    for manifest_path in manifest_paths:
        if not manifest_path.is_file():
            continue
        try:
            manifest = _load_json(manifest_path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        for item in manifest.get("inputs") or []:
            if not isinstance(item, dict) or not item.get("path"):
                continue
            source_path = str(item["path"])
            source_inputs_by_path[source_path] = {
                "path": source_path,
                "sha256": item.get("sha256"),
            }
    source_inputs = list(source_inputs_by_path.values())
    if source_inputs:
        context["source_inputs"] = source_inputs
        # Retain the singular field for API consumers when all pose-specific
        # compiler manifests trace back to the same biological source.
        if len(source_inputs) == 1:
            context["structure_input"] = source_inputs[0]["path"]

    specification_path = input_directory / "assembly_specification.yaml"
    if not specification_path.is_file():
        pose_specifications = sorted(
            input_directory.glob("pose_*/assembly_specification.yaml")
        )
        if pose_specifications:
            specification_path = pose_specifications[0]
    if specification_path.is_file():
        try:
            specification = _load_yaml(specification_path)
        except (OSError, ValueError, yaml.YAMLError):
            specification = {}
        assembly = specification.get("assembly") or {}
        fragments = assembly.get("fragments") or {}
        ports = assembly.get("ports") or {}
        interfaces = assembly.get("interfaces") or {}
        interface_selections: dict[str, list[str]] = {}
        for interface_id, interface in interfaces.items():
            if not isinstance(interface, dict):
                continue
            selections: list[str] = []
            for side in ("left_port", "right_port"):
                port = ports.get(interface.get(side)) or {}
                for fragment_id in port.get("fragments") or []:
                    fragment = fragments.get(fragment_id) or {}
                    selection = fragment.get("selection")
                    if selection is not None and str(selection) not in selections:
                        selections.append(str(selection))
            if selections:
                interface_selections[str(interface_id)] = selections
        if interface_selections:
            context["interface_selections"] = interface_selections

    provenance_path = run_directory / "provenance.json"
    if provenance_path.is_file():
        try:
            provenance = _load_json(provenance_path)
        except (OSError, ValueError, json.JSONDecodeError):
            provenance = {}
        public_source = provenance.get("public_user_design_source") or {}
        if isinstance(public_source, dict) and public_source.get("path"):
            context["resolved_design_source"] = public_source["path"]

    return {key: value for key, value in context.items() if value is not None}


def _inference_profiles(
    root: Path | None, worker: dict[str, Any]
) -> list[dict[str, Any]]:
    """Group declared outputs by recorded settings, including incomplete records."""
    if root is None:
        return []
    results = worker.get("result_jsons")
    if not isinstance(results, list) or not results:
        results = [worker["result_json"]] if worker.get("result_json") else []
    fields = (
        "requested_mode",
        "mode",
        "execution_path",
        "trainer_precision",
        "network_precision",
        "geometry_precision",
        "mosaic_denoiser_backend",
        "override_reason",
    )
    counts: Counter[tuple[str | None, ...]] = Counter()
    root = root.resolve()
    for name in results:
        settings: dict[str, Any] = {}
        try:
            if isinstance(name, str) and name.endswith(".json"):
                path = resolve_run_artifact(root, name, worker).resolve()
                if path.is_relative_to(root) and path.is_file():
                    raw = _load_json(path).get("inference_settings")
                    if isinstance(raw, dict):
                        settings = raw
        except (OSError, ValueError, RuntimeError):
            # Missing or unreadable provenance must not change the run verdict.
            pass
        values = tuple(
            str(value)
            if type(value) in (str, int) and str(value).isprintable()
            else None
            for value in (settings.get(key) for key in fields)
        )
        counts[values] += 1
    return [
        {
            **{
                key: value
                for key, value in zip(fields, values)
                if value is not None
                or key
                not in {
                    "network_precision",
                    "geometry_precision",
                    "mosaic_denoiser_backend",
                }
            },
            "count": count,
        }
        for values, count in counts.most_common()
    ]


def _profile_text(profile: dict[str, Any]) -> str:
    reason = profile.get("override_reason")
    return (
        f"{profile['count']} output(s)  "
        f"requested={profile.get('requested_mode') or 'unknown'} "
        f"mode={profile.get('mode') or 'unknown'} "
        f"path={profile.get('execution_path') or 'unknown'} "
        f"precision={profile.get('trainer_precision') or 'unknown'}"
        + (
            f" network={profile['network_precision']}"
            f" geometry={profile.get('geometry_precision') or 'unknown'}"
            f" denoiser={profile.get('mosaic_denoiser_backend') or 'unknown'}"
            if profile.get("network_precision")
            else ""
        )
        + (f"  override={reason}" if reason else "")
    )


def collect_run_status(
    reference: RunReference,
    *,
    include_scheduler: bool = True,
) -> dict[str, Any]:
    """Aggregate scheduler, worker, audit and artifact state fail-closed."""

    run_directory = reference.run_directory
    worker: dict[str, Any] = {}
    if run_directory is not None:
        summary_path = run_directory / "experiment_summary.json"
        if summary_path.is_file():
            worker = _load_json(summary_path)
    scheduler = query_scheduler(reference.job_id) if include_scheduler else None
    audits = (
        [_audit_record(path) for path in _audit_paths(run_directory, worker)]
        if run_directory is not None
        else []
    )
    state = _logical_state(worker, scheduler)
    declared_reports = list(worker.get("reports") or [])
    passed: bool | None
    if state in {"queued", "running", "submitted", "unknown"}:
        passed = None
    elif state == "completed":
        passed = bool(declared_reports) and all(audit["passed"] for audit in audits)
    else:
        passed = False

    structures: list[str] = []
    logs: list[str] = []
    if run_directory is not None and run_directory.is_dir():
        structures = [
            str(path.resolve())
            for pattern in ("*.cif", "*.cif.gz", "*.pdb", "*.pdb.gz")
            for path in sorted(run_directory.glob(pattern))
        ]
        logs = [
            str(path.resolve())
            for pattern in (
                "slurm-*.out",
                "slurm-*.err",
                "run-*.out",
                "run-*.err",
            )
            for path in sorted(run_directory.glob(pattern))
        ]
    execution_completed = state == "completed"
    generated = bool(
        structures and (execution_completed or worker.get("produced_designs", 0) > 0)
    )
    contract_flagged_count = worker.get("contract_flagged_designs")
    contract_states = [
        record.get("contract_status")
        for record in worker.get("design_results", [])
        if isinstance(record, dict)
    ]
    legacy_screening_off = (worker.get("screening") or {}).get(
        "mode"
    ) == "off" and not any(state is not None for state in contract_states)
    if not execution_completed or legacy_screening_off:
        contract_status = "not_evaluated"
    elif contract_states and any(state is not None for state in contract_states):
        contract_status = (
            "flagged"
            if "flagged" in contract_states
            else "met"
            if all(state == "met" for state in contract_states)
            else "not_evaluated"
        )
    elif worker.get("contract_not_evaluated_designs", 0):
        contract_status = "not_evaluated"
    elif isinstance(contract_flagged_count, int):
        contract_status = "flagged" if contract_flagged_count > 0 else "met"
    elif generated and passed is not None:
        contract_status = "met" if passed else "flagged_or_advisory"
    else:
        contract_status = "not_evaluated"
    evidence_complete = bool(declared_reports) and all(
        not audit.get("error") for audit in audits
    )
    current_counts = {
        key: worker.get(key)
        for key in (
            "contract_met_designs",
            "contract_flagged_designs",
            "recommended_designs",
            "review_designs",
        )
    }
    if not evidence_complete:
        contract_status = "not_evaluated"
        current_counts = dict.fromkeys(current_counts)
    elif any(value is not None for value in contract_states):
        # Current reports, not cached worker counters, determine the current
        # verdict. Keep the untouched worker payload as historical evidence.
        try:
            screening = worker.get("screening") or {}
            current = build_advisory_screening(
                [
                    resolve_run_artifact(run_directory, str(path), worker)
                    for path in declared_reports
                ],
                mode=screening.get("mode", "advisory"),
                protocol=screening.get("protocol", "auto"),
            )
            contract_status = current["contract_status"]
            records = worker.get("design_results") or []
            if records and all(
                isinstance(record, dict) and record.get("reports") for record in records
            ):
                decisions = [
                    build_advisory_screening(
                        [
                            resolve_run_artifact(run_directory, str(path), worker)
                            for path in record["reports"]
                        ],
                        mode=screening.get("mode", "advisory"),
                        protocol=screening.get("protocol", "auto"),
                    )
                    for record in records
                ]
                current_counts = {
                    "contract_met_designs": sum(
                        item["contract_status"] == "met" for item in decisions
                    ),
                    "contract_flagged_designs": sum(
                        item["contract_status"] == "flagged" for item in decisions
                    ),
                    "recommended_designs": sum(
                        item["recommendation"] == "recommended_for_next_stage"
                        for item in decisions
                    ),
                    "review_designs": sum(
                        item["recommendation"] != "recommended_for_next_stage"
                        for item in decisions
                    ),
                }
            else:
                current_counts = dict.fromkeys(current_counts)
        except (OSError, TypeError, ValueError):
            evidence_complete = False
            contract_status = "not_evaluated"
            current_counts = dict.fromkeys(current_counts)
    if not execution_completed:
        contract_status = "not_evaluated"
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "job_id": reference.job_id,
        "state": state,
        "execution_completed": execution_completed,
        "generated": generated,
        "contract_status": contract_status,
        "current_evidence": {"complete": evidence_complete, **current_counts},
        "result_semantics": "generation_contracts_advice_v1",
        # Compatibility aggregate: all legacy top-level audits passed.  New
        # callers should use execution_completed/generated/contract_status.
        "passed": passed,
        "experiment": worker.get("experiment") or (scheduler or {}).get("job_name"),
        "run_directory": str(run_directory) if run_directory else None,
        "submission_directory": (
            str(reference.submission_directory)
            if reference.submission_directory
            else None
        ),
        "scheduler": scheduler,
        "inference_profiles": _inference_profiles(run_directory, worker),
        "design": _run_design_context(run_directory),
        "worker": worker or None,
        "audits": audits,
        "artifacts": {
            "structures": structures,
            "logs": logs,
            "structure_archive": (worker.get("structure_archive") if worker else None),
            "plain_cif_directory": (
                worker.get("plain_cif_directory") if worker else None
            ),
            "plain_cif_manifest": (
                worker.get("plain_cif_manifest") if worker else None
            ),
            "mobility_trajectory": (
                worker.get("mobility_trajectory") if worker else None
            ),
        },
    }


def format_status_text(status: dict[str, Any]) -> str:
    """Render a concise terminal view from the canonical status payload."""

    worker = status.get("worker") or {}
    produced = worker.get("produced_designs")
    contract_met = worker.get("contract_met_designs")
    contract_flagged = worker.get("contract_flagged_designs")
    recommended = worker.get("recommended_designs")
    review = worker.get("review_designs")
    if contract_met is None:
        contract_met = worker.get("accepted_designs")
    if contract_flagged is None:
        contract_flagged = worker.get("rejected_designs")
    current = status.get("current_evidence")
    if current is not None and (
        not current["complete"]
        or any(
            record.get("contract_status") is not None
            for record in worker.get("design_results", [])
            if isinstance(record, dict)
        )
    ):
        contract_met = current["contract_met_designs"]
        contract_flagged = current["contract_flagged_designs"]
        recommended = current["recommended_designs"]
        review = current["review_designs"]
    verdict = (
        "PASSED"
        if status["passed"] is True
        else "FAILED"
        if status["passed"] is False
        else "PENDING"
    )
    structures = status.get("artifacts", {}).get("structures") or []
    generated = (
        status.get("generated", False)
        or status["state"] == "completed"
        and ((isinstance(produced, int) and produced > 0) or bool(structures))
    )
    result = verdict
    if generated:
        # Generation and user preference are deliberately separate.  Audit
        # counts remain visible below, but Mosaic does not turn a completed
        # raw structure into an overall aesthetic/scientific verdict.
        result = "GENERATED" if status["state"] == "completed" else "PARTIAL OUTPUT"
    lines = [
        "RFD3-Mosaic run status",
        f"job:        {status['job_id'] or 'unknown'}",
        f"experiment: {status['experiment'] or 'unknown'}",
        f"state:      {status['state']}",
        f"result:     {result}",
        f"contracts:  {status.get('contract_status', 'not_evaluated')}",
        f"run:        {status['run_directory'] or 'not created yet'}",
    ]
    if generated and status["state"] == "completed":
        lines.append("execution:   COMPLETED (raw coordinate output produced)")
    for profile in status.get("inference_profiles", []):
        lines.append(f"inference:  {_profile_text(profile)}")
    scheduler = status.get("scheduler") or {}
    if scheduler:
        lines.append(
            "scheduler:  "
            f"{scheduler.get('state', 'unknown')} "
            f"exit={scheduler.get('exit_code') or '-'} "
            f"elapsed={scheduler.get('elapsed') or '-'} "
            f"node={scheduler.get('node_list') or '-'}"
        )
    if isinstance(produced, int):
        lines.append(
            "designs:    "
            f"generated={produced} contract_met={contract_met} "
            f"contract_flagged={contract_flagged}"
        )
        if recommended is not None:
            lines.append(
                "screening:  advisory only; "
                f"recommended={recommended} review={review}; "
                "all generated outputs retained"
            )
    design = status.get("design") or {}
    if design:
        lines.extend(
            [
                f"task:       {design.get('task', 'unknown')}",
                f"input:      {design.get('structure_input', 'unknown')}",
                "symmetry:   "
                f"{design.get('symmetry', 'unknown')} "
                f"x{design.get('symmetry_multiplicity', 'unknown')}",
                "components: "
                f"{design.get('fixed_component_count', 'unknown')} fixed; "
                f"t={design.get('timesteps', 'unknown')} "
                f"seed={design.get('seed', 'unknown')} "
                f"designs={design.get('requested_designs', 1)}",
            ]
        )
        compiled_input = design.get("compiled_input")
        if compiled_input and compiled_input != design.get("structure_input"):
            lines.append(
                "RFD3 input:  "
                f"{compiled_input} "
                "(compiled pre-diffusion structure; not a generated design)"
            )
        preferences = design.get("resolved_preferences") or {}
        if preferences:
            lines.append(
                "preferences: "
                f"packing={preferences.get('packing', 'unknown')} "
                f"area={preferences.get('interface_area', 'unknown')} "
                f"cavity={preferences.get('cavity', 'unknown')} "
                f"diversity={preferences.get('diversity', 'unknown')} "
                f"motion={preferences.get('component_motion', 'unknown')}"
            )
        assembly_shape = design.get("assembly_shape") or {}
        if assembly_shape:
            requested = []
            for label, key in (
                ("outer", "diameter_angstrom"),
                ("cavity", "cavity_diameter_angstrom"),
            ):
                bounds = assembly_shape.get(key)
                if isinstance(bounds, dict):
                    requested.append(
                        f"{label}={bounds.get('minimum')}..{bounds.get('maximum')} A"
                    )
            if requested:
                lines.append("shape:       " + ", ".join(requested))
        source_inputs = design.get("source_inputs") or []
        if len(source_inputs) > 1:
            for index, item in enumerate(source_inputs, start=1):
                lines.append(f"source {index}:   {item.get('path', 'unknown')}")
        interface_instances = design.get("interface_instances") or {}
        if interface_instances:
            rendered = ", ".join(
                f"{interface_id} x{count}"
                for interface_id, count in sorted(interface_instances.items())
            )
            lines.append(f"interfaces: {rendered}")
        for interface_id, selections in sorted(
            (design.get("interface_selections") or {}).items()
        ):
            lines.append(
                f"  - {interface_id}: {' + '.join(str(x) for x in selections)}"
            )
    lines.append("audits:")
    if not status["audits"]:
        lines.append("  - none available")
    for audit in status["audits"]:
        label = "MET" if audit["passed"] else "FLAG"
        lines.append(f"  - {label:<4} {audit['name']}")
        if audit["name"] == "graph_interface_guidance_audit.json":
            metrics = (audit.get("summary") or {}).get("final_packing_metrics") or {}
            if metrics:
                lines.append(
                    "         packing "
                    f"energy={metrics.get('energy', 'NA')} "
                    f"orientation={metrics.get('orientation', 'NA')} "
                    f"shape={metrics.get('shape', 'NA')} "
                    f"min_edge={metrics.get('minimum_edge_distance', 'NA')}"
                )
        if audit["name"] == "scaffold_core_guidance_audit.json":
            summary = audit.get("summary") or {}
            metrics = summary.get("final_metrics") or {}
            if metrics:
                lines.append(
                    "         monomer core "
                    f"normalized_rg={metrics.get('mean_normalized_rg', 'NA')} "
                    "tertiary_support="
                    f"{metrics.get('mean_tertiary_support_fraction', 'NA')} "
                    "long_range_deficit="
                    f"{metrics.get('long_range_contacts', 'NA')} "
                    "declared_target_met="
                    f"{summary.get('declared_quality_targets_satisfied', summary.get('scientific_quality_satisfied', 'NA'))}"
                )
                if summary.get(
                    "declared_quality_targets_satisfied",
                    summary.get("scientific_quality_satisfied"),
                ) is False and not summary.get("quality_required", False):
                    lines.append(
                        "         advisory: internal monomer-core controller "
                        "references were not reached; they are not a "
                        "published backbone-designability verdict"
                    )
        if audit["name"] == "component_mobility_audit.json":
            summary = audit.get("summary") or {}
            components = summary.get("components") or []
            if components:
                maximum_translation_fraction = max(
                    float(item.get("translation_fraction_of_bound", 0.0))
                    for item in components
                )
                maximum_rotation_fraction = max(
                    float(item.get("rotation_fraction_of_bound", 0.0))
                    for item in components
                )
                lines.append(
                    "         mobility "
                    f"applied={summary.get('applied_proposal_count', 'NA')} "
                    f"moved={summary.get('nonzero_motion_observed', 'NA')} "
                    f"translation_bound_used={maximum_translation_fraction} "
                    f"rotation_bound_used={maximum_rotation_fraction}"
                )
        if audit["name"] == "assembly_interface_relation_audit.json":
            metrics = audit.get("summary") or {}
            if metrics.get("output_packing_edge_count", 0):
                lines.append(
                    "         output packing "
                    f"residue_pairs="
                    f"{metrics.get('minimum_reciprocal_contact_residue_pairs', 'NA')} "
                    f"density="
                    f"{metrics.get('minimum_reciprocal_contact_density', 'NA')} "
                    f"depth_sd="
                    f"{metrics.get('maximum_contact_depth_standard_deviation', 'NA')} "
                    f"void_proxy="
                    f"{metrics.get('maximum_local_contact_void_fraction_proxy', 'NA')}"
                )
        if audit["name"] == "scaffold_validity_audit.json":
            shape_contract = audit.get("assembly_shape_contract") or {}
            if shape_contract.get("declared"):
                for check in shape_contract.get("checks") or []:
                    lines.append(
                        "         shape "
                        f"{check.get('field')}="
                        f"{check.get('observed', 'NA')} A "
                        f"requested={check.get('requested_minimum')}.."
                        f"{check.get('requested_maximum')} A"
                    )
    lines.append(
        "raw outputs: "
        f"{len(structures)} "
        "(one per produced design; check-flagged outputs remain available)"
    )
    for path in structures:
        lines.append(f"  - {path}")
    plain_cif_directory = (status.get("artifacts") or {}).get("plain_cif_directory")
    if plain_cif_directory:
        lines.append(f"plain CIF directory: {plain_cif_directory}")
    structure_archive = (status.get("artifacts") or {}).get("structure_archive")
    if isinstance(structure_archive, dict) and structure_archive.get("archive"):
        lines.append(
            "CIF archive: "
            f"{structure_archive['archive']} "
            f"({structure_archive.get('member_count', 0)} plain CIF files)"
        )
    if worker.get("error"):
        lines.append(
            f"failure:     {worker.get('error_type', 'Error')}: {worker['error']}"
        )
    return "\n".join(lines)


def render_html_report(
    status: dict[str, Any],
    *,
    report_directory: Path | None = None,
) -> str:
    """Create a dependency-free report that can be copied with the run."""

    worker = status.get("worker") or {}
    produced = worker.get("produced_designs")
    contract_met = worker.get("contract_met_designs")
    if contract_met is None:
        contract_met = worker.get("accepted_designs")
    recommended = worker.get("recommended_designs")
    current = status.get("current_evidence")
    if current is not None and (
        not current["complete"]
        or any(
            record.get("contract_status") is not None
            for record in worker.get("design_results", [])
            if isinstance(record, dict)
        )
    ):
        contract_met = current["contract_met_designs"]
        recommended = current["recommended_designs"]
    verdict = (
        "passed"
        if status["passed"] is True
        else "failed"
        if status["passed"] is False
        else "pending"
    )
    structures = status.get("artifacts", {}).get("structures") or []
    generated = (
        status.get("generated", False)
        or status["state"] == "completed"
        and ((isinstance(produced, int) and produced > 0) or bool(structures))
    )
    verdict_label = verdict.upper()
    if generated:
        verdict = "pending"
        verdict_label = (
            "GENERATED" if status["state"] == "completed" else "PARTIAL OUTPUT"
        )
    audit_rows = []
    for audit in status["audits"]:
        summary = audit.get("summary")
        summary_text = (
            json.dumps(summary, sort_keys=True, indent=2) if summary is not None else ""
        )
        audit_rows.append(
            "<tr>"
            f"<td>{escape(audit['name'])}</td>"
            f"<td><span class='badge {'pass' if audit['passed'] else 'fail'}'>"
            f"{'MET' if audit['passed'] else 'FLAG'}</span></td>"
            f"<td><details><summary>metrics</summary><pre>"
            f"{escape(summary_text)}</pre></details></td>"
            "</tr>"
        )
    structure_items = (
        "".join(f"<li><code>{escape(path)}</code></li>" for path in structures)
        or "<li>None available</li>"
    )
    scheduler = status.get("scheduler") or {}
    decision_items = []
    for record in worker.get("design_results", []):
        if (
            not isinstance(record, dict)
            or not record.get("decision_explanation")
            or not status.get("run_directory")
        ):
            continue
        decision_path = (
            resolve_run_artifact(
                Path(status["run_directory"]),
                str(record["decision_explanation"]),
                worker,
            )
            .with_suffix(".md")
            .resolve()
        )
        decision_href = quote(
            os.path.relpath(
                decision_path,
                report_directory or Path(status["run_directory"]),
            )
        )
        decision_items.append(
            f'<li><a href="{escape(decision_href, quote=True)}">'
            f"{escape(record['design_id'])}</a> — "
            f"<code>{escape(str(decision_path))}</code></li>"
        )
    design = status.get("design") or {}
    design_text = (
        json.dumps(design, sort_keys=True, indent=2)
        if design
        else "No frozen design provenance was available."
    )
    profiles = "".join(
        f"<li><code>{escape(_profile_text(profile))}</code></li>"
        for profile in status.get("inference_profiles", [])
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RFD3-Mosaic report — {escape(str(status["job_id"] or "run"))}</title>
<style>
:root{{--bg:#0b1020;--card:#151d31;--text:#e8edf7;--muted:#9ba8bd;
--accent:#7dd3fc;--pass:#34d399;--fail:#fb7185;--pending:#fbbf24}}
*{{box-sizing:border-box}} body{{margin:0;background:linear-gradient(135deg,#080c18,#111a2e);
color:var(--text);font:15px/1.55 system-ui,sans-serif}} main{{max-width:1100px;margin:auto;padding:36px}}
h1{{font-size:34px;margin:0 0 6px}} h2{{margin-top:30px}} .muted{{color:var(--muted)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:24px 0}}
.card{{background:var(--card);border:1px solid #283653;border-radius:14px;padding:18px;box-shadow:0 12px 35px #0005}}
.label{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.1em}}
.value{{font-size:20px;font-weight:650;margin-top:5px;overflow-wrap:anywhere}}
.badge{{display:inline-block;padding:3px 9px;border-radius:999px;font-weight:700;color:#08111c}}
.pass{{background:var(--pass)}} .fail{{background:var(--fail)}} .pending{{background:var(--pending)}}
table{{width:100%;border-collapse:collapse;background:var(--card);border-radius:14px;overflow:hidden}}
th,td{{padding:13px;text-align:left;border-bottom:1px solid #283653;vertical-align:top}}
th{{color:var(--muted)}} code,pre{{font-family:ui-monospace,monospace;overflow-wrap:anywhere}}
pre{{white-space:pre-wrap;max-width:700px}} a{{color:var(--accent)}}
</style></head><body><main>
<div class="muted">RFD3-MOSAIC / RUN REPORT</div>
<h1>{escape(str(status["experiment"] or "Unnamed experiment"))}</h1>
<div><span class="badge {verdict}">{verdict_label}</span></div>
<section class="grid">
<div class="card"><div class="label">Job ID</div><div class="value">{escape(str(status["job_id"] or "unknown"))}</div></div>
<div class="card"><div class="label">Execution</div><div class="value">{escape(status["state"].upper())}</div></div>
<div class="card"><div class="label">Scheduler</div><div class="value">{escape(str(scheduler.get("state") or "unavailable"))}</div></div>
<div class="card"><div class="label">Runtime</div><div class="value">{escape(str(scheduler.get("elapsed") or "unknown"))}</div></div>
<div class="card"><div class="label">Geometry contracts met</div><div class="value">{escape(str(contract_met if isinstance(produced, int) else "unknown"))}/{escape(str(produced if isinstance(produced, int) else "unknown"))}</div></div>
<div class="card"><div class="label">Advisory recommendations</div><div class="value">{escape(str(recommended if recommended is not None else "unknown"))}</div></div>
</section>
<h2>Measured contracts and advisory checks</h2>
<table><thead><tr><th>Report</th><th>Status</th><th>Summary</th></tr></thead>
<tbody>{"".join(audit_rows) or '<tr><td colspan="3">No audits available.</td></tr>'}</tbody></table>
<h2>Decision rules and parameter evidence</h2>
<p class="muted">Per-design explanations include actual configurations, contract flags,
advisory reasons and references to proposal acceptance/rejection traces.
Controller proxy thresholds are engineering settings, not universal designability criteria.</p>
<ul>{"".join(decision_items) or "<li>No per-design decision explanation recorded.</li>"}</ul>
<h2>Design provenance</h2>
<div class="card"><pre>{escape(design_text)}</pre></div>
<h2>Raw generated outputs</h2>
<p class="muted">One file per produced design. Configured checks and advisory
screens are reported separately and do not erase generated artifacts.</p>
<ul>{structure_items}</ul>
<h2>Execution details</h2>
<ul>{profiles or "<li>No inference settings recorded.</li>"}</ul>
<div class="card"><div class="label">Run directory</div><code>{escape(str(status["run_directory"] or "not created"))}</code>
<div class="label" style="margin-top:14px">Failure</div><div>{escape(str(worker.get("error") or "none"))}</div></div>
<p class="muted">Generated {escape(status["generated_at"])}; schema {status["schema_version"]}.</p>
</main></body></html>"""


def write_report(
    status: dict[str, Any],
    output: str | Path | None = None,
) -> Path:
    """Write the canonical status JSON and a human-facing HTML report."""

    if output is None:
        run_directory = status.get("run_directory")
        if run_directory is None:
            raise ValueError(
                "A pending submission without a run directory requires --output"
            )
        output_path = Path(run_directory) / "mosaic_report.html"
    else:
        output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_html_report(status, report_directory=output_path.parent),
        encoding="utf-8",
    )
    output_path.with_suffix(".txt").write_text(
        format_status_text(status) + "\n",
        encoding="utf-8",
    )
    json_path = output_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(status, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output_path
