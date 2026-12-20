"""LHD101 C3 initializer integration tests (no model weights or GPU)."""

import contextlib
import io
import json
import random
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rfd3_mosaic.cli import main
from rfd3_mosaic.hoyeung_initialization import (
    draw_geometry,
    prepare_hoyeung_poses,
    read_lhd101,
)
from rfd3_mosaic.schema import load_user_design

EXAMPLE = (
    Path(__file__).resolve().parents[3]
    / "examples/rfd3_mosaic/simple_interface_seed.yaml"
)
SEED = EXAMPLE.parent / "lhd101_c3/inputs/7mwr_interface.pdb"


class HoYeungInitializationTest(unittest.TestCase):
    def test_exact_draw_contract(self):
        atoms = read_lhd101(SEED)
        zero = draw_geometry(atoms, random.Random(0), 70, 100)
        eight = draw_geometry(atoms, random.Random(8), 70, 100)
        self.assertEqual(
            (
                zero["rotation_deg"],
                zero["x_translation_angstrom"],
                zero["B_to_A_orbit_offset"],
                zero["linker_length"],
            ),
            ([17, 35, -160], 24, 1, 100),
        )
        self.assertEqual(
            (eight["B_to_A_orbit_offset"], eight["linker_length"]), (-1, 76)
        )
        self.assertEqual(zero["coordinates"].shape, (3, 496, 3))
        self.assertTrue(np.isfinite(zero["coordinates"]).all())

    def test_entry_point_makes_one_fresh_trial_without_shortlist(self):
        with tempfile.TemporaryDirectory() as d:
            result = Path(d) / "poses"
            main(
                [
                    "prepare-poses",
                    str(EXAMPLE),
                    "--output-dir",
                    str(result),
                    "--count",
                    "10",
                ]
            )
            report = json.loads((result / "pose_tasks.json").read_text())
            self.assertEqual(len(report["attempts"]), 10)
            self.assertEqual(
                len({row["coordinates_sha256"] for row in report["attempts"]}), 10
            )
            for row in report["attempts"]:
                design = load_user_design(Path(row["task"]))
                self.assertEqual(design.sampling.designs, 1)
                self.assertEqual(
                    design.generation[0].orbit_offset, row["B_to_A_orbit_offset"]
                )
                self.assertEqual(
                    design.generation[0].length.minimum, row["linker_length"]
                )
                self.assertEqual(
                    design.generation[0].length.maximum, row["linker_length"]
                )

    def test_failed_draw_stays_in_ledger_without_replacement(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch(
                "rfd3_mosaic.hoyeung_initialization.draw_geometry",
                side_effect=ValueError("test"),
            ) as draw,
        ):
            report = prepare_hoyeung_poses(EXAMPLE, Path(d) / "out", count=4, seed=3)
            self.assertEqual(draw.call_count, 4)
            self.assertEqual([a["pose_seed"] for a in report["attempts"]], [3, 4, 5, 6])
            self.assertTrue(all(a["status"] == "failed" for a in report["attempts"]))

    def test_batch_commands_are_compact_and_shell_quoted(self):
        with tempfile.TemporaryDirectory() as d:
            for flags, expected in (([], 1), (["--list-commands"], 3)):
                output = Path(d) / f"pose batch {expected}"
                with contextlib.redirect_stdout(io.StringIO()) as capture:
                    main(
                        [
                            "prepare-poses",
                            str(EXAMPLE),
                            "--output-dir",
                            str(output),
                            "--count",
                            "3",
                            *flags,
                        ]
                    )
                report = json.loads((output / "pose_tasks.json").read_text())
                self.assertEqual(len(report["attempts"]), 3)
                commands = [
                    shlex.split(line)
                    for line in capture.getvalue().splitlines()
                    if line.startswith("rfd3-mosaic run ")
                ]
                self.assertEqual(
                    commands,
                    [
                        ["rfd3-mosaic", "run", r["task"]]
                        for r in report["attempts"][:expected]
                    ],
                )

    def test_default_prepares_one_thousand_unranked_draws(self):
        with (
            tempfile.TemporaryDirectory() as d,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            output = Path(d) / "poses"
            main(["prepare-poses", str(EXAMPLE), "--output-dir", str(output)])
            report = json.loads((output / "pose_tasks.json").read_text())
            self.assertEqual(report["requested_count"], 1000)
            self.assertEqual(len(report["attempts"]), 1000)
            self.assertEqual(
                [r["pose_seed"] for r in report["attempts"]], list(range(1000))
            )
            self.assertTrue(all(r["status"] == "staged" for r in report["attempts"]))
            self.assertEqual(len(list(output.glob("trial-*/mosaic.yaml"))), 1000)
            for row in (report["attempts"][0], report["attempts"][-1]):
                self.assertEqual(
                    load_user_design(Path(row["task"])).sampling.designs, 1
                )

    def test_geometry_method_retains_explicit_route_and_thousand_budget(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch(
                "rfd3_mosaic.pose_tasks.prepare_pose_tasks",
                return_value={"selected_tasks": 0, "requested_tasks": 4, "tasks": []},
            ) as prepare,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main(
                [
                    "prepare-poses",
                    str(EXAMPLE),
                    "--method",
                    "geometry",
                    "--output-dir",
                    d,
                ]
            )
            self.assertEqual(prepare.call_args.kwargs["candidates"], 1000)
            self.assertEqual(prepare.call_args.kwargs["count"], 4)

    def test_hoyeung_rejects_shortlist_options(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(SystemExit, "require --method geometry"):
                main(
                    [
                        "prepare-poses",
                        str(EXAMPLE),
                        "--output-dir",
                        d,
                        "--candidates",
                        "32",
                    ]
                )

    def test_frozen_pose_compilation_preserves_author_coordinates(self):
        from rfd3_mosaic.pose_tasks import _compile_pose

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            report = prepare_hoyeung_poses(EXAMPLE, root / "poses", count=2, seed=7)
            for i, row in enumerate(report["attempts"]):
                design = load_user_design(Path(row["task"]))
                _, _, _, actual = _compile_pose(design, root / f"compiled-{i}")
                expected = np.load(
                    Path(row["task"]).parent / "expected_pre_model_seed.npy"
                ).reshape(-1, 3)
                self.assertEqual(actual.shape, expected.shape)
                # Compiler may reorder atoms/copies; compare both complete point sets.
                for source, target in ((actual, expected), (expected, actual)):
                    for start in range(0, len(source), 128):
                        distances = np.linalg.norm(
                            source[start : start + 128, None] - target[None], axis=-1
                        )
                        self.assertLess(distances.min(axis=1).max(), 2e-3)

    def test_modified_input_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "seed.pdb"
            path.write_bytes(SEED.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                read_lhd101(path)


if __name__ == "__main__":
    unittest.main()
