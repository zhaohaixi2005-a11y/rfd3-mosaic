from __future__ import annotations

import runpy
import subprocess
import unittest
from pathlib import Path

import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
SCRIPT_ROOT = REPOSITORY / "scripts" / "rfd3_mosaic"
SCRIPT_ARCHIVE = SCRIPT_ROOT / "archive" / "legacy_direct"
EXPERIMENT_ROOT = REPOSITORY / "experiments"


class RepositoryLayoutTestCase(unittest.TestCase):
    def test_public_examples_have_local_inputs_and_outputs(self) -> None:
        examples = REPOSITORY / "examples" / "rfd3_mosaic"
        index = (examples / "README.md").read_text(encoding="utf-8")
        for path in sorted(examples.glob("*.yaml")):
            with self.subTest(example=path.name):
                self.assertIn(f"({path.name})", index)
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("/path/to/", text)
                data = yaml.safe_load(text)
                self.assertEqual(data["resources"]["profile"], "local")
                self.assertEqual(data["output"]["root"], "./runs")
                structure = (path.parent / data["input"]).resolve()
                self.assertTrue(structure.is_relative_to(examples))
                self.assertTrue(structure.is_file(), structure)

    def test_active_scripts_do_not_bypass_the_public_worker(self) -> None:
        forbidden = (
            "python -m rfd3.run_inference",
            "python -m rfd3_mosaic.rfd3_adapter",
        )
        offenders: list[str] = []
        for path in SCRIPT_ROOT.iterdir():
            if not path.is_file() or path.suffix not in {".py", ".sh", ".sbatch"}:
                continue
            text = path.read_text(encoding="utf-8")
            if any(marker in text for marker in forbidden):
                offenders.append(path.name)
        self.assertEqual(offenders, [])

    def test_historical_direct_scripts_are_physically_isolated(self) -> None:
        archive_prefix = SCRIPT_ARCHIVE.relative_to(REPOSITORY).as_posix()
        tracked = subprocess.run(
            ["git", "ls-files", "--", archive_prefix],
            cwd=REPOSITORY,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        ).stdout.splitlines()
        self.assertEqual(tracked, [])

        # A clean checkout omits the local archive. Check its contents only
        # when a developer has retained the historical scripts.
        if not SCRIPT_ARCHIVE.exists():
            return

        direct = []
        for path in SCRIPT_ARCHIVE.iterdir():
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            if (
                "python -m rfd3.run_inference" in text
                or "python -m rfd3_mosaic.rfd3_adapter" in text
            ):
                direct.append(path.name)
        self.assertGreater(len(direct), 0)

    def test_release_gates_reference_only_active_experiments(self) -> None:
        namespace = runpy.run_path(str(SCRIPT_ROOT / "submit_gpu_release_gates.py"))
        gates = namespace["GATES"]
        self.assertGreater(len(gates), 0)
        for gate_name, gate in gates.items():
            with self.subTest(gate=gate_name):
                design = REPOSITORY / str(gate["design"])
                self.assertTrue(design.is_file(), design)
                self.assertNotIn("archive", design.parts)

    def test_remaining_closure_gates_record_acceptance_contracts(self) -> None:
        namespace = runpy.run_path(str(SCRIPT_ROOT / "submit_gpu_release_gates.py"))
        gates = namespace["GATES"]
        closure = {
            name: gate for name, gate in gates.items() if gate["tier"] == "closure"
        }
        self.assertEqual(
            set(closure),
            {
                "cross-chain-topology",
                "c4-c2-quotient",
                "t-dynamic",
                "o-dynamic",
                "i-continuity",
            },
        )
        for gate_name, gate in closure.items():
            with self.subTest(gate=gate_name):
                self.assertTrue(gate.get("acceptance"))

    def test_archived_experiments_are_separate_and_resolve_inputs(self) -> None:
        archive = EXPERIMENT_ROOT / "archive"
        for group in ("diagnostics", "superseded"):
            designs = list((archive / group).glob("*.yaml"))
            self.assertTrue(designs, group)
            for path in designs:
                with self.subTest(design=path.name):
                    self.assertFalse((EXPERIMENT_ROOT / path.name).exists())
                    data = yaml.safe_load(path.read_text(encoding="utf-8"))
                    source = (path.parent / data["input"]).resolve()
                    self.assertTrue(source.is_file(), source)
                    self.assertTrue(source.is_relative_to(REPOSITORY / "examples"))


if __name__ == "__main__":
    unittest.main()
