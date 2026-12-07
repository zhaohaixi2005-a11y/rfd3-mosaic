"""Dispatch every frozen pose task through the normal CLI, with a resume ledger.

Submission acceptance and local execution completion are not scientific success.
An interrupted/ambiguous submission is never retried automatically.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rfd3_mosaic.experiment import (
    _load_yaml,
    _optional_sha256,
    _repository_root,
    _resolve_path,
    _resolve_profile_path,
)
from rfd3_mosaic.provenance.software import file_identity
from rfd3_mosaic.run_layout import utc_run_day
from rfd3_mosaic.sampling_plan import compile_sampling_plan, pose_plan_is_stochastic
from rfd3_mosaic.schema import load_user_design


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _execution_identity(task: Path, *, profile, run_root, checkpoints: dict) -> dict:
    """Use normal profile/path resolution and runtime file identities.

    Checkpoint digests are reused only within this call's batch while device,
    inode, size, mtime and ctime are unchanged. Every resume starts a fresh cache.
    """
    design = load_user_design(task)
    output_root = run_root.expanduser().resolve() if run_root else design.output.root
    # Match the normal public CLI's request-directory depth and relative-profile
    # fallback. Actual dispatch receives the resulting canonical profile path.
    request_directory = (
        output_root / utc_run_day() / "_requests" / design.name / "_identity_probe"
    )
    path = _resolve_profile_path(
        profile or design.resources.profile,
        experiment_directory=request_directory,
        repository_root=_repository_root(),
    )
    source = file_identity(path, role="execution profile")
    config = _load_yaml(path)
    executor = str(config.get("executor", "slurm"))
    if executor not in {"slurm", "local"}:
        raise ValueError("profile.executor must be slurm or local")
    checkpoint = _resolve_path(
        config.get("checkpoint"), base=path.parent, label="profile.checkpoint"
    )
    before = checkpoint.stat()
    stamp = (
        str(checkpoint),
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    if stamp not in checkpoints:
        checkpoints[stamp] = file_identity(checkpoint, role="RFD3 checkpoint")
    after = checkpoint.stat()
    if stamp != (
        str(checkpoint),
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise RuntimeError("Checkpoint changed while binding batch execution identity")
    model = checkpoints[stamp]
    declared = _optional_sha256(
        config.get("checkpoint_sha256"), "profile.checkpoint_sha256"
    )
    if declared is not None and declared != model["sha256"]:
        raise ValueError(
            "Execution profile checkpoint_sha256 does not match checkpoint"
        )
    if file_identity(path, role="execution profile") != source:
        raise RuntimeError("Profile changed while binding batch execution identity")
    return {
        "profile_source": source["path"],
        "profile_sha256": source["sha256"],
        "executor": executor,
        "checkpoint": model["path"],
        "checkpoint_sha256": model["sha256"],
    }


def _rendered_execution_identity(output: Path) -> dict:
    payload = _load_yaml(output / "resolved_config.yaml")
    resources, provenance = payload["resources"], payload["provenance"]
    return {
        "profile_source": provenance["profile_source"],
        "profile_sha256": provenance["profile_sha256"],
        "executor": resources["executor"],
        "checkpoint": resources["checkpoint"],
        "checkpoint_sha256": resources["checkpoint_sha256"],
    }


def _validated_tasks(manifest_path: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads(manifest_path.read_text())
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Pose manifest has no selected tasks")
    if manifest.get("selected_tasks") != len(tasks):
        raise ValueError("Pose manifest selected task count disagrees with tasks")
    frozen_input = Path(manifest["frozen_input"]).resolve()
    if _sha256(frozen_input) != manifest["input_sha256"]:
        raise ValueError("Frozen pose input hash changed")
    verified, paths, campaigns = [], set(), set()
    for index, task in enumerate(tasks):
        path = Path(task["task"]).resolve()
        if path in paths or _sha256(path) != task["task_sha256"]:
            raise ValueError(f"Duplicate task or changed task hash: {path}")
        paths.add(path)
        design = load_user_design(path)
        if design.input.resolve() != frozen_input:
            raise ValueError(f"Task no longer uses the frozen input: {path}")
        if pose_plan_is_stochastic(compile_sampling_plan(design)):
            raise ValueError(f"Task pose is not frozen: {path}")
        if design.sampling.designs != task["designs"]:
            raise ValueError(f"Task trajectory budget disagrees with manifest: {path}")
        if design.output is None:
            raise ValueError(f"Frozen task needs output identity: {path}")
        if task.get("task_id", design.name) != design.name:
            raise ValueError("Manifest task_id disagrees with public task name")
        campaign = (str(design.output.root), design.output.campaign)
        if campaign in campaigns:
            raise ValueError("Pose tasks must have distinct output campaigns")
        campaigns.add(campaign)
        if (
            task.get("diffusion_seed_start", design.sampling.seed)
            != design.sampling.seed
        ):
            raise ValueError(f"Task diffusion RNG disagrees with manifest: {path}")
        verified.append(
            {
                "task_id": design.name,
                "task": str(path),
                "task_sha256": task["task_sha256"],
                "pose_identity_sha256": task.get("pose_identity_sha256"),
                "designs": design.sampling.designs,
                "diffusion_seed_start": design.sampling.seed,
                "diffusion_seed_end": design.sampling.seed
                + design.sampling.designs
                - 1,
                "state": "pending",
                "attempts": [],
            }
        )
    budget = sum(task["designs"] for task in verified)
    if manifest.get("planned_trajectories", budget) != budget:
        raise ValueError("Pose manifest total trajectory budget disagrees with tasks")
    return manifest, verified


def run_pose_tasks(
    manifest_path: Path,
    *,
    ledger_path: Path | None = None,
    profile: str | None = None,
    run_root: Path | None = None,
    dry_run: bool = False,
    resume: bool = False,
    retry_failed: bool = False,
    defer_runtime_preflight: bool = False,
    dispatch: Callable[[Path, Path, Callable], dict] | None = None,
) -> dict[str, Any]:
    """Validate the entire batch, then dispatch all tasks and persist outcomes.

    Injected dispatch is a CPU-test seam, never evidence of GPU execution.
    Resume skips accepted submissions/completed local runs. Only failures before
    submission started may be retried with retry_failed. Unknown outcomes need
    external receipt/scheduler reconciliation and remain visible as uncertain.
    """
    manifest_path = manifest_path.expanduser().resolve()
    manifest, tasks = _validated_tasks(manifest_path)
    ledger_path = (
        (
            ledger_path
            or manifest_path.parent
            / ("pose_batch_render.json" if dry_run else "pose_batch_dispatch.json")
        )
        .expanduser()
        .resolve()
    )
    protected = {
        manifest_path,
        Path(manifest["frozen_input"]).resolve(),
        *(Path(row["task"]) for row in tasks),
    }
    if manifest.get("source"):
        protected.add(Path(manifest["source"]).resolve())
    if ledger_path in protected:
        raise ValueError(
            "Dispatch ledger must not overwrite a manifest, task or source input"
        )
    if retry_failed and not resume:
        raise ValueError("retry_failed requires resume")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    request = {
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "profile": profile,
        "run_root": str(run_root.expanduser().resolve()) if run_root else None,
        "dry_run": dry_run,
        "defer_runtime_preflight": defer_runtime_preflight,
        "execution_kind": "cpu_stub_no_gpu" if dispatch is not None else "normal_cli",
    }
    checkpoints = {}
    request["execution_identities"] = {
        row["task"]: _execution_identity(
            Path(row["task"]),
            profile=profile,
            run_root=run_root,
            checkpoints=checkpoints,
        )
        for row in tasks
    }

    def require_identity(row):
        expected = request["execution_identities"][row["task"]]
        observed = _execution_identity(
            Path(row["task"]),
            profile=profile,
            run_root=run_root,
            checkpoints=checkpoints,
        )
        if observed != expected:
            raise ValueError(
                "Effective profile/executor/checkpoint identity changed before dispatch"
            )
        return expected

    if dispatch is None:

        def dispatch(task, output, observer):
            from rfd3_mosaic.cli import main

            arguments = ["run", str(task), "--output-dir", str(output)]
            arguments += [
                "--profile",
                request["execution_identities"][str(task)]["profile_source"],
            ]
            if run_root is not None:
                arguments += ["--run-root", str(run_root)]
            if dry_run:
                arguments.append("--dry-run")
            if defer_runtime_preflight:
                arguments.append("--defer-runtime-preflight")
            return main(arguments, submission_observer=observer)

    with ledger_path.with_suffix(ledger_path.suffix + ".lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This pose batch is already being dispatched") from error
        if ledger_path.exists():
            if not resume:
                raise FileExistsError(
                    f"Use --resume for existing ledger: {ledger_path}"
                )
            ledger = json.loads(ledger_path.read_text())
            if ledger["request"] != request:
                raise ValueError(
                    "Resume request changed manifest, effective profile/executor/checkpoint identity, output root or execution mode"
                )
            expected = [
                (row["task"], row["task_sha256"], row["designs"]) for row in tasks
            ]
            observed = [
                (row["task"], row["task_sha256"], row["designs"])
                for row in ledger["tasks"]
            ]
            if expected != observed:
                raise ValueError("Resume ledger task identities or budgets disagree")
        else:
            ledger = {"schema_version": 1, "request": request, "tasks": tasks}

        def save():
            ledger["updated_utc"] = datetime.now(timezone.utc).isoformat()
            ledger["planned_trajectories"] = sum(
                row["designs"] for row in ledger["tasks"]
            )
            ledger["states"] = dict(Counter(row["state"] for row in ledger["tasks"]))
            ledger["trajectory_budgets_by_state"] = {
                state: sum(
                    row["designs"] for row in ledger["tasks"] if row["state"] == state
                )
                for state in ledger["states"]
            }
            _atomic_json(ledger_path, ledger)

        save()
        for row in ledger["tasks"]:
            if row["state"] == "dispatching":
                row["state"] = "uncertain"
                row["error"] = (
                    "Previous dispatch interrupted; reconcile receipt before retrying"
                )
                save()
            if row["state"] != "pending" and not (
                retry_failed and row["state"] == "failed"
            ):
                continue
            require_identity(row)
            attempt = {
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "submission_started": False,
            }
            row["attempts"].append(attempt)
            output = (
                ledger_path.parent
                / ("renders" if dry_run else "submissions")
                / row["task_id"]
                / f"attempt-{len(row['attempts']):03d}"
            )
            row["state"] = "dispatching"
            row.pop("error", None)
            save()

            def observer(event, attempt=attempt, row=row, output=output):
                if event["phase"] == "submission_started":
                    try:
                        expected = require_identity(row)
                        if (
                            request["execution_kind"] == "normal_cli"
                            and _rendered_execution_identity(output) != expected
                        ):
                            raise ValueError(
                                "Rendered execution identity differs from frozen batch identity"
                            )
                    except (OSError, RuntimeError, ValueError) as error:
                        # The normal CLI may translate this exception to
                        # SystemExit(2); retain the identity reason in the ledger.
                        row["execution_identity_error"] = str(error)
                        raise
                    attempt["submission_started"] = True
                    save()
                elif event["phase"] == "accepted":
                    receipt = event["receipt"]
                    row["receipt"] = receipt
                    row["state"] = (
                        "local_execution_completed"
                        if receipt["executor"] == "local"
                        else "submitted"
                    )
                    save()

            try:
                if (
                    _sha256(Path(row["task"])) != row["task_sha256"]
                    or _sha256(Path(manifest["frozen_input"]))
                    != manifest["input_sha256"]
                ):
                    raise ValueError("Frozen task or input changed before dispatch")
                receipt = dispatch(Path(row["task"]), output, observer)
                if not isinstance(receipt, dict):
                    raise TypeError("Normal task dispatch did not return a receipt")
                if dry_run and receipt.get("state") == "rendered":
                    if request[
                        "execution_kind"
                    ] == "normal_cli" and _rendered_execution_identity(
                        output
                    ) != require_identity(row):
                        raise ValueError(
                            "Rendered execution identity differs from frozen batch identity"
                        )
                    row["state"] = "rendered"
                elif row["state"] == "dispatching":
                    if "job_id" not in receipt or "executor" not in receipt:
                        raise RuntimeError(
                            "Dispatch receipt lacks job/backend identity"
                        )
                    row["state"] = (
                        "local_execution_completed"
                        if receipt["executor"] == "local"
                        else "submitted"
                    )
                row["receipt"] = receipt
                attempt["outcome"] = row["state"]
            except (Exception, SystemExit) as error:  # noqa: BLE001 - record every task failure for resume
                if row["state"] in {"submitted", "local_execution_completed"}:
                    row["post_acceptance_error"] = f"{type(error).__name__}: {error}"
                else:
                    row["state"] = (
                        "uncertain" if attempt["submission_started"] else "failed"
                    )
                    row["error"] = f"{type(error).__name__}: {error}"
                attempt["outcome"] = row["state"]
            save()
        ledger["ledger_path"] = str(ledger_path)
        save()
        return ledger
