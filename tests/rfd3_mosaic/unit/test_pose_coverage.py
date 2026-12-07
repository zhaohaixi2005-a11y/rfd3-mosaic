import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from rfd3_mosaic.pose_optimizer import _fixed_xyz_rotation
from rfd3_mosaic.pose_tasks import (
    _compile_pose,
    _select_candidates,
    exact_pose_identity,
    pose_distance_spectrum,
    prepare_pose_tasks,
)
from rfd3_mosaic.sampling_plan import compile_sampling_plan, design_sampling_assignments
from rfd3_mosaic.schema import load_user_design


def fixture(root: Path, *, designs=2, ligand=False):
    # Synthetic coordinate fixture, not evidence of a designable protein.
    lines = []
    atoms = [
        ("N", 0, 0, 0),
        ("CA", 1.4, 0, 0),
        ("C", 2.4, 1, 0),
        ("O", 2.4, 2.2, 0),
        ("CB", 1.4, -1.4, 0),
    ]
    serial = 0
    for residue in (1, 2):
        for atom, x, y, z in atoms:
            serial += 1
            lines.append(
                f"ATOM  {serial:5d} {atom:>4s} ALA A{residue:4d}    {x + (residue - 1) * 3.8:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {atom[0]:>2s}\n"
            )
    if ligand:
        lines.append(
            "HETATM   11   CU  CU L   1       2.000   0.000   3.000  1.00 20.00          CU\n"
        )
    pdb = root / "seed.pdb"
    pdb.write_text("".join(lines) + "END\n")
    constraints = [{"kind": "fixed_xyz", "selector": "A1-2", "coupling_group": "seed"}]
    if ligand:
        constraints.append(
            {"kind": "fixed_xyz", "selector": "L1", "coupling_group": "seed"}
        )
    config = root / "design.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "name": "coverage-fixture",
                "input": str(pdb),
                "symmetry": "C3",
                "task": "preserve_supplied_geometry",
                "fixed_arrangement": "locked",
                "generation": [
                    {
                        "kind": "terminal",
                        "anchor": "A1-2",
                        "terminus": "c",
                        "length": 20,
                    }
                ],
                "constraints": constraints,
                "sampling": {
                    "seed": 42,
                    "designs": designs,
                    "initial_pose": {
                        "radius": {"minimum": 15, "maximum": 30},
                        "orientation": {"method": "uniform_so3"},
                        "seed": 0,
                    },
                },
                "output": {"root": str(root / "runs"), "campaign": "coverage"},
            }
        )
    )
    return config


class PoseCoverageTests(unittest.TestCase):
    def test_historical_compile_pose_still_returns_four_values(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            design = load_user_design(fixture(root))
            legacy = _compile_pose(design, root / "legacy")
            expanded = _compile_pose(design, root / "identity", include_identity=True)
            self.assertEqual(len(legacy), 4)
            self.assertEqual(len(expanded), 5)
            np.testing.assert_array_equal(legacy[3], expanded[3])

    def test_lhs_and_selection_replay_deterministically_with_disjoint_noise(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            config = fixture(root, ligand=True)
            a = prepare_pose_tasks(
                config,
                root / "a",
                n_pose_candidates=16,
                n_selected_poses=6,
                designs_per_pose=3,
                seed=71,
            )
            b = prepare_pose_tasks(
                config,
                root / "b",
                n_pose_candidates=16,
                n_selected_poses=6,
                designs_per_pose=3,
                seed=71,
            )
            self.assertEqual(a["selected_tasks"], 6)
            self.assertEqual(a["planned_trajectories"], 18)
            self.assertEqual(
                [x["candidate_seed"] for x in a["tasks"]],
                [x["candidate_seed"] for x in b["tasks"]],
            )
            self.assertEqual(
                [x["pose_identity_sha256"] for x in a["tasks"]],
                [x["pose_identity_sha256"] for x in b["tasks"]],
            )
            units = [
                next(iter(x["sample_overrides"].values()))["radius_unit"]
                for x in a["candidates"]
            ]
            self.assertEqual(sorted(int(u * 16) for u in units), list(range(16)))
            rngs = []
            for index, row in enumerate(a["tasks"]):
                design = load_user_design(row["task"])
                assignments = design_sampling_assignments(compile_sampling_plan(design))
                self.assertEqual({x.pose_index for x in assignments}, {0})
                rngs.extend(x.diffusion_seed for x in assignments)
                compiled = _compile_pose(
                    design, root / f"replay-{index}", include_identity=True
                )
                repeated = _compile_pose(
                    design, root / f"repeat-{index}", include_identity=True
                )
                np.testing.assert_array_equal(compiled[3], repeated[3])
                self.assertEqual(
                    exact_pose_identity(compiled[3], compiled[4]),
                    row["pose_identity_sha256"],
                )
                source = np.asarray(
                    [
                        [0, 0, 0],
                        [1.4, 0, 0],
                        [2.4, 1, 0],
                        [2.4, 2.2, 0],
                        [1.4, -1.4, 0],
                        [3.8, 0, 0],
                        [5.2, 0, 0],
                        [6.2, 1, 0],
                        [6.2, 2.2, 0],
                        [5.2, -1.4, 0],
                        [2, 0, 3],
                    ]
                )
                mappings = compiled[4]["atom_mappings"]
                # All backbone, CB and CU atoms must survive in every copy;
                # all pair distances in each joint-rigid seed are preserved.
                self.assertEqual(len(mappings), 33)
                self.assertEqual(
                    sum(m["source"]["atom_name"] == "CB" for m in mappings), 6
                )
                self.assertEqual(
                    sum(m["source"]["atom_name"] == "CU" for m in mappings), 3
                )
                for copy_index in range(3):
                    xyz = compiled[3][
                        [
                            i
                            for i, m in enumerate(mappings)
                            if m["instance"]["copy_index"] == copy_index
                        ]
                    ]
                    np.testing.assert_allclose(
                        np.linalg.norm(xyz[:, None] - xyz, axis=-1),
                        np.linalg.norm(source[:, None] - source, axis=-1),
                        atol=2e-3,
                    )  # Existing CIF writer rounds coordinates to 0.001 A.
            self.assertEqual(rngs, list(range(42, 60)))
            # Shared RNG ranges are an explicit pairing option.
            paired = prepare_pose_tasks(
                config,
                root / "paired",
                n_pose_candidates=4,
                n_selected_poses=2,
                designs_per_pose=3,
                diffusion_seed_mode="paired",
            )
            self.assertEqual(
                [x["diffusion_seed_start"] for x in paired["tasks"]], [42, 42]
            )

    def test_equal_spectrum_different_coordinates_or_topology_are_retained(self):
        xyz = np.array([[0.0, 1, 0], [1, 2, 0], [9, 0, 1], [10, 3, 2]])
        other = xyz @ _fixed_xyz_rotation((31, 17, 9)).T
        groups = ["a", "a", "b", "b"]
        np.testing.assert_allclose(
            pose_distance_spectrum(xyz, groups), pose_distance_spectrum(other, groups)
        )
        identity = {"atoms": ["N", "CA", "CB", "CU"], "link": "plus1"}
        keys = [
            exact_pose_identity(xyz, identity),
            exact_pose_identity(other, identity),
            exact_pose_identity(xyz, {**identity, "link": "minus1"}),
        ]
        self.assertEqual(len(set(keys)), 3)
        sample = {
            "g": {
                "sampled_radius": 20.0,
                "sampled_axial_offset": 0.0,
                "rotation_matrix": np.eye(3).tolist(),
            }
        }
        rows = [
            (
                (1000 - i,),
                i,
                None,
                None,
                {
                    "pose_identity_sha256": key,
                    "initialization_samples": copy.deepcopy(sample),
                    "accepted": False,
                },
            )
            for i, key in enumerate(keys)
        ]
        duplicate = (
            (-1000,),
            3,
            None,
            None,
            {
                "pose_identity_sha256": keys[0],
                "initialization_samples": copy.deepcopy(sample),
                "accepted": False,
            },
        )
        selected = _select_candidates(
            rows + [duplicate],
            count=3,
            seed=2,
            selection="coverage",
            ranges={"g": (10, 0)},
            minimum_separation=1,
        )
        self.assertEqual({row[1] for row in selected}, {0, 1, 2})
        self.assertEqual(duplicate[4]["reason"], "exact_duplicate_pose")

    def test_coverage_does_not_use_quality_pool_or_quality_tie_break(self):
        def rows(scores):
            return [
                (
                    (score,),
                    i,
                    None,
                    None,
                    {
                        "pose_identity_sha256": str(i),
                        "accepted": False,
                        "initialization_samples": {
                            "g": {
                                "sampled_radius": float(i),
                                "sampled_axial_offset": 0.0,
                                "rotation_matrix": np.eye(3).tolist(),
                            }
                        },
                    },
                )
                for i, score in enumerate(scores)
            ]

        opts = {
            "count": 3,
            "seed": 4,
            "selection": "coverage",
            "ranges": {"g": (9, 0)},
            "minimum_separation": 1,
        }
        a = _select_candidates(rows(range(10)), **opts)
        b = _select_candidates(rows(reversed(range(10))), **opts)
        self.assertEqual([row[1] for row in a], [row[1] for row in b])
        self.assertTrue(any(row[1] >= 5 for row in a))

    def test_missing_radius_and_invalid_budgets_fail_without_output(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            config = fixture(root)
            data = yaml.safe_load(config.read_text())
            data["sampling"].pop("initial_pose")
            config.write_text(yaml.safe_dump(data))
            with self.assertRaisesRegex(ValueError, "does not guess a radius"):
                prepare_pose_tasks(config, root / "tasks")
            self.assertFalse((root / "tasks").exists())
            with self.assertRaisesRegex(ValueError, "once"):
                prepare_pose_tasks(config, root / "tasks", count=4, n_selected_poses=4)

    def test_necessary_hard_clashes_are_not_relaxed_to_fill_budget(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            config = fixture(root)
            data = yaml.safe_load(config.read_text())
            data["sampling"]["initial_pose"]["radius"] = {"minimum": 0, "maximum": 0}
            config.write_text(yaml.safe_dump(data))
            result = prepare_pose_tasks(
                config, root / "tasks", n_pose_candidates=4, n_selected_poses=4
            )
            self.assertEqual(result["selected_tasks"], 0)
            self.assertEqual(result["planned_trajectories"], 0)
            self.assertTrue(
                all(
                    row["reason"] == "hard_geometry_failure"
                    for row in result["candidates"]
                )
            )

    def test_lhs_nearest_adjacent_is_bound_to_realized_orientation(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            config = fixture(root)
            data = yaml.safe_load(config.read_text())
            pdb = root / "seed.pdb"
            lines = pdb.read_text().splitlines()
            partner = [
                line[:21] + "B" + line[22:] for line in lines if line.startswith("ATOM")
            ]
            pdb.write_text("\n".join(lines[:-1] + partner + ["END"]) + "\n")
            data["constraints"].append(
                {"kind": "fixed_xyz", "selector": "B1-2", "coupling_group": "seed"}
            )
            data["generation"] = [
                {
                    "kind": "between",
                    "from_selector": "B1-2",
                    "to_selector": "A1-2",
                    "orbit_offset": "nearest_adjacent",
                    "length": 30,
                }
            ]
            config.write_text(yaml.safe_dump(data))
            result = prepare_pose_tasks(
                config, root / "tasks", n_pose_candidates=16, n_selected_poses=4
            )
            self.assertEqual(result["selected_tasks"], 4)
            self.assertFalse(
                any(
                    "Frozen pose" in row.get("reason", "")
                    for row in result["candidates"]
                )
            )


if __name__ == "__main__":
    unittest.main()
