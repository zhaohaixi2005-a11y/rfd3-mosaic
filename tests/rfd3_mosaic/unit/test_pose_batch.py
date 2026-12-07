import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml
from test_pose_coverage import fixture

from rfd3_mosaic.cli import _parser, main
from rfd3_mosaic.execution import SubmissionResult
from rfd3_mosaic.pose_batch import _execution_identity, run_pose_tasks
from rfd3_mosaic.pose_tasks import prepare_pose_tasks


class PoseBatchTests(unittest.TestCase):
    def prepare(self, root, count=3):
        config = fixture(root)
        checkpoint = root / "cpu-checkpoint"
        checkpoint.write_bytes(b"CPU test checkpoint, never loaded")
        profile = root / "cpu-profile.yaml"
        profile.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "name": "cpu-test",
                    "executor": "slurm",
                    "slurm": {
                        "partition": "stub",
                        "gres": "gpu:1",
                        "cpus": 1,
                        "memory": "1G",
                        "walltime": "00:01:00",
                    },
                    "setup_commands": [],
                    "checkpoint": str(checkpoint),
                    "foundry_checkpoint_dirs": str(root),
                }
            )
        )
        data = yaml.safe_load(config.read_text())
        data["resources"] = {"profile": str(profile)}
        config.write_text(yaml.safe_dump(data))
        report = prepare_pose_tasks(
            config,
            root / "tasks",
            n_pose_candidates=6,
            n_selected_poses=count,
            designs_per_pose=2,
        )
        self.assertEqual(report["selected_tasks"], count)
        return root / "tasks" / "pose_tasks.json"

    def test_all_tasks_dispatch_and_pre_submission_failure_is_resumable(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self.prepare(root)
            called = []

            def stub(task, output, observer):
                called.append(str(task))
                if len(called) == 2:
                    raise ValueError("CPU stub preflight failure")
                observer({"phase": "submission_started"})
                receipt = {
                    "executor": "slurm",
                    "job_id": f"stub-{len(called)}",
                    "validation": "CPU_stub_no_GPU",
                }
                observer({"phase": "accepted", "receipt": receipt})
                return receipt

            first = run_pose_tasks(manifest, dispatch=stub)
            self.assertEqual(len(called), 3)
            self.assertEqual(first["states"], {"submitted": 2, "failed": 1})
            self.assertEqual(first["planned_trajectories"], 6)
            self.assertEqual(
                first["trajectory_budgets_by_state"], {"submitted": 4, "failed": 2}
            )
            self.assertEqual(first["request"]["execution_kind"], "cpu_stub_no_gpu")
            resumed = run_pose_tasks(
                manifest, dispatch=stub, resume=True, retry_failed=True
            )
            self.assertEqual(len(called), 4)
            self.assertEqual(called[3], called[1])
            self.assertEqual(resumed["states"], {"submitted": 3})
            self.assertEqual([len(t["attempts"]) for t in resumed["tasks"]], [1, 2, 1])
            run_pose_tasks(manifest, dispatch=stub, resume=True)
            self.assertEqual(len(called), 4)

    def test_uncertain_submission_is_visible_and_never_blindly_retried(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self.prepare(root)
            called = []

            def stub(task, output, observer):
                called.append(str(task))
                observer({"phase": "submission_started"})
                raise RuntimeError("CPU stub lost submission response")

            first = run_pose_tasks(manifest, dispatch=stub)
            self.assertEqual(first["states"], {"uncertain": 3})
            run_pose_tasks(manifest, dispatch=stub, resume=True, retry_failed=True)
            self.assertEqual(len(called), 3)

    def test_accepted_receipt_survives_later_failure_without_duplicate(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self.prepare(root)

            def stub(task, output, observer):
                observer({"phase": "submission_started"})
                observer(
                    {
                        "phase": "accepted",
                        "receipt": {"executor": "slurm", "job_id": "CPU-stub"},
                    }
                )
                raise OSError("CPU stub receipt-mirror failure")

            report = run_pose_tasks(manifest, dispatch=stub)
            self.assertEqual(report["states"], {"submitted": 3})
            self.assertTrue(
                all("post_acceptance_error" in task for task in report["tasks"])
            )

    def test_complete_batch_hash_validation_precedes_any_dispatch(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self.prepare(root)
            tasks = json.loads(manifest.read_text())["tasks"]
            Path(tasks[-1]["task"]).write_text(
                Path(tasks[-1]["task"]).read_text() + "# edited\n"
            )
            calls = []
            with self.assertRaisesRegex(ValueError, "changed task hash"):
                run_pose_tasks(manifest, dispatch=lambda *args: calls.append(args))
            self.assertEqual(calls, [])
            self.assertFalse((manifest.parent / "pose_batch_dispatch.json").exists())

    def test_dry_run_ledger_is_separate_and_resume_option_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self.prepare(root)
            report = run_pose_tasks(
                manifest,
                dry_run=True,
                dispatch=lambda *args: {
                    "state": "rendered",
                    "validation": "CPU_stub_no_GPU",
                },
            )
            self.assertEqual(report["states"], {"rendered": 3})
            self.assertTrue((manifest.parent / "pose_batch_render.json").exists())
            self.assertFalse((manifest.parent / "pose_batch_dispatch.json").exists())
            with self.assertRaisesRegex(ValueError, "Resume request changed"):
                run_pose_tasks(
                    manifest,
                    ledger_path=Path(report["ledger_path"]),
                    dry_run=False,
                    resume=True,
                    dispatch=lambda *args: {},
                )

    def test_default_dispatch_reuses_normal_cli_for_every_task_and_records_receipts(
        self,
    ):
        # Real public CLI/normal run boundary with preflight, rendering and
        # executor STUBBED. No inference, scheduler, network or GPU call.
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self.prepare(root)
            rendered = []

            def resolve(config, **kwargs):
                return SimpleNamespace(
                    name=Path(config).stem,
                    run_root=root / "run",
                    payload={
                        "resources": {"executor": "slurm"},
                        "output": {
                            "root": str(root / "run"),
                            "campaign": Path(config).stem,
                        },
                    },
                )

            def render(experiment, *, output_directory=None):
                output_directory.mkdir(parents=True, exist_ok=False)
                script = output_directory / "run.sbatch"
                script.write_text("# CPU stub, do not execute\n")
                task = json.loads(manifest.read_text())["tasks"][len(rendered)]["task"]
                identity = _execution_identity(
                    Path(task), profile=None, run_root=None, checkpoints={}
                )
                (output_directory / "resolved_config.yaml").write_text(
                    yaml.safe_dump(
                        {
                            "resources": {
                                k: identity[k]
                                for k in ("executor", "checkpoint", "checkpoint_sha256")
                            },
                            "provenance": {
                                k: identity[k]
                                for k in ("profile_source", "profile_sha256")
                            },
                        }
                    )
                )
                rendered.append(script)
                return script

            executor = SimpleNamespace(
                submit=lambda script: SubmissionResult(
                    "slurm", str(len(rendered)), "CPU stub"
                )
            )
            with (
                patch(
                    "rfd3_mosaic.cli._write_public_experiment",
                    side_effect=lambda design, config, **kw: config,
                ),
                patch("rfd3_mosaic.cli.resolve_experiment", side_effect=resolve),
                patch("rfd3_mosaic.cli.render_submission", side_effect=render),
                patch("rfd3_mosaic.cli.executor_for_id", return_value=executor),
                patch("rfd3_mosaic.cli.record_submission", return_value=None),
            ):
                report = run_pose_tasks(manifest)
            self.assertEqual(len(rendered), 3)
            self.assertEqual(report["states"], {"submitted": 3})
            self.assertEqual(
                [task["receipt"]["job_id"] for task in report["tasks"]], ["1", "2", "3"]
            )
            self.assertTrue(
                all((script.parent / "submission.json").exists() for script in rendered)
            )

    def test_interrupted_dispatch_becomes_uncertain_and_pending_tasks_resume(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self.prepare(root)
            calls = []

            def stub(task, output, observer):
                calls.append(str(task))
                if len(calls) == 1:
                    observer({"phase": "submission_started"})
                    raise KeyboardInterrupt()
                return {"executor": "slurm", "job_id": "CPU-stub"}

            with self.assertRaises(KeyboardInterrupt):
                run_pose_tasks(manifest, dispatch=stub)
            result = run_pose_tasks(manifest, dispatch=stub, resume=True)
            self.assertEqual(result["states"], {"uncertain": 1, "submitted": 2})
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(set(calls)), 3)

    def test_ledger_cannot_overwrite_frozen_source_structure(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self.prepare(root)
            frozen_input = Path(json.loads(manifest.read_text())["frozen_input"])
            before = frozen_input.read_bytes()
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                run_pose_tasks(
                    manifest, ledger_path=frozen_input, dispatch=lambda *args: {}
                )
            self.assertEqual(before, frozen_input.read_bytes())

    def test_resume_binds_effective_profile_backend_and_checkpoint(self):
        for mode, override in [
            ("backend", True),
            ("checkpoint_path", True),
            ("checkpoint_bytes", False),
            ("backend", False),
        ]:
            with (
                self.subTest(mode=mode, override=override),
                tempfile.TemporaryDirectory() as raw,
            ):
                root = Path(raw)
                manifest = self.prepare(root, count=2)
                profile = root / "cpu-profile.yaml"
                checkpoint = root / "cpu-checkpoint"
                observed = []

                class ExecutorStub:
                    def __init__(self, backend):
                        self.backend = backend

                    def submit(self, script, observed=observed):
                        payload = yaml.safe_load(
                            (script.parent / "resolved_config.yaml").read_text()
                        )
                        observed.append(
                            (self.backend, payload["resources"]["checkpoint_sha256"])
                        )
                        return SubmissionResult(
                            self.backend,
                            f"CPU-stub-{len(observed)}",
                            "CPU stub; no execution",
                        )

                argv = ["run-poses", str(manifest), "--defer-runtime-preflight"]
                if override:
                    argv += ["--profile", str(profile)]
                with (
                    patch("rfd3_mosaic.cli.executor_for_id", side_effect=ExecutorStub),
                    patch(
                        "rfd3_mosaic.cli.record_submission",
                        side_effect=KeyboardInterrupt,
                    ),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    main(argv)
                ledger = manifest.parent / "pose_batch_dispatch.json"
                before = ledger.read_bytes()
                first = json.loads(before)
                self.assertEqual(
                    [t["state"] for t in first["tasks"]], ["submitted", "pending"]
                )
                identities = first["request"]["execution_identities"]
                self.assertTrue(
                    all(
                        i["profile_source"] == str(profile.resolve())
                        for i in identities.values()
                    )
                )
                self.assertTrue(
                    all(len(i["checkpoint_sha256"]) == 64 for i in identities.values())
                )
                if mode == "checkpoint_bytes":
                    stamp = checkpoint.stat()
                    checkpoint.write_bytes(b"X" + checkpoint.read_bytes()[1:])
                    os.utime(checkpoint, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                else:
                    data = yaml.safe_load(profile.read_text())
                    if mode == "backend":
                        data["executor"] = "local"
                        data.pop("slurm")
                    else:
                        other = root / "checkpoint-b"
                        other.write_bytes(b"Different CPU checkpoint")
                        data["checkpoint"] = str(other)
                    profile.write_text(yaml.safe_dump(data))
                with (
                    patch("rfd3_mosaic.cli.executor_for_id", side_effect=ExecutorStub),
                    patch("rfd3_mosaic.cli.record_submission", return_value=None),
                ):
                    for flags in [["--resume"], ["--resume", "--retry-failed"]]:
                        with self.assertRaisesRegex(
                            SystemExit, "effective profile/executor/checkpoint"
                        ):
                            main(argv + flags)
                self.assertEqual(len(observed), 1)
                self.assertEqual(ledger.read_bytes(), before)

    def test_unchanged_identity_resumes_only_pending_normal_cli_task(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self.prepare(root, count=2)
            submits = []

            class ExecutorStub:
                def __init__(self, backend):
                    self.backend = backend

                def submit(self, script):
                    submits.append(script)
                    return SubmissionResult(
                        self.backend, f"CPU-stub-{len(submits)}", "CPU stub"
                    )

            argv = ["run-poses", str(manifest), "--defer-runtime-preflight"]
            with (
                patch("rfd3_mosaic.cli.executor_for_id", side_effect=ExecutorStub),
                patch(
                    "rfd3_mosaic.cli.record_submission", side_effect=KeyboardInterrupt
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                main(argv)
            with (
                patch("rfd3_mosaic.cli.executor_for_id", side_effect=ExecutorStub),
                patch("rfd3_mosaic.cli.record_submission", return_value=None),
            ):
                result = main(argv + ["--resume"])
                main(argv + ["--resume", "--retry-failed"])
            self.assertEqual(result["states"], {"submitted": 2})
            self.assertEqual(len(submits), 2)
            self.assertEqual([len(t["attempts"]) for t in result["tasks"]], [1, 1])

    def test_changed_identity_during_batch_stops_before_pending_dispatch(self):
        for mode in ["profile", "checkpoint_same_mtime"]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                manifest = self.prepare(root, count=2)
                calls = []

                def stub(task, output, observer, calls=calls, mode=mode, root=root):
                    calls.append(task)
                    observer({"phase": "submission_started"})
                    receipt = {"executor": "slurm", "job_id": "CPU-stub"}
                    observer({"phase": "accepted", "receipt": receipt})
                    if mode == "profile":
                        p = root / "cpu-profile.yaml"
                        p.write_text(p.read_text() + "# changed during batch\n")
                    else:
                        p = root / "cpu-checkpoint"
                        stamp = p.stat()
                        p.write_bytes(b"X" + p.read_bytes()[1:])
                        os.utime(p, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                    return receipt

                with self.assertRaisesRegex(
                    ValueError, "identity changed before dispatch"
                ):
                    run_pose_tasks(manifest, dispatch=stub)
                ledger = json.loads(
                    (manifest.parent / "pose_batch_dispatch.json").read_text()
                )
                self.assertEqual(len(calls), 1)
                self.assertEqual(
                    [t["state"] for t in ledger["tasks"]], ["submitted", "pending"]
                )

    def test_rendered_config_identity_is_checked_before_executor_submit(self):
        # ABA case: current profile matches again, but the rendered snapshot
        # contains a different executor/profile identity. No wrong job is sent.
        from rfd3_mosaic import cli

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = self.prepare(root, count=2)
            original_resolve = cli.resolve_experiment
            original_render = cli.render_submission
            profile = root / "cpu-profile.yaml"
            original_profile = profile.read_bytes()
            calls, resolutions = [], []

            def resolve(config, **kwargs):
                if not resolutions:
                    data = yaml.safe_load(profile.read_text())
                    data["executor"] = "local"
                    data.pop("slurm")
                    profile.write_text(yaml.safe_dump(data))
                resolutions.append(config)
                return original_resolve(config, **kwargs)

            def render(experiment, **kwargs):
                script = original_render(experiment, **kwargs)
                profile.write_bytes(original_profile)
                return script

            class ExecutorStub:
                def __init__(self, backend):
                    self.backend = backend

                def submit(self, script):
                    calls.append(self.backend)
                    return SubmissionResult(self.backend, "CPU-stub", "CPU stub")

            with (
                patch("rfd3_mosaic.cli.resolve_experiment", side_effect=resolve),
                patch("rfd3_mosaic.cli.render_submission", side_effect=render),
                patch("rfd3_mosaic.cli.executor_for_id", side_effect=ExecutorStub),
                patch("rfd3_mosaic.cli.record_submission", return_value=None),
                self.assertRaises(SystemExit),
            ):
                main(["run-poses", str(manifest), "--defer-runtime-preflight"])
            ledger = json.loads(
                (manifest.parent / "pose_batch_dispatch.json").read_text()
            )
            self.assertEqual(
                [t["state"] for t in ledger["tasks"]], ["failed", "submitted"]
            )
            self.assertIn(
                "Rendered execution identity",
                ledger["tasks"][0]["execution_identity_error"],
            )
            self.assertFalse(ledger["tasks"][0]["attempts"][0]["submission_started"])
            self.assertEqual(calls, ["slurm"])

    def test_cli_aliases_and_canonical_budgets(self):
        parser = _parser()
        args = parser.parse_args(
            [
                "prepare-poses",
                "seed.yaml",
                "--output-dir",
                "tasks",
                "--count",
                "3",
                "--candidates",
                "8",
            ]
        )
        self.assertEqual((args.n_selected_poses, args.n_pose_candidates), (3, 8))
        self.assertEqual(args.selection, "coverage")
        self.assertEqual(args.sampling_strategy, "latin_hypercube")
        batch = parser.parse_args(["run-poses", "tasks/pose_tasks.json", "--dry-run"])
        self.assertTrue(batch.dry_run)


if __name__ == "__main__":
    unittest.main()
