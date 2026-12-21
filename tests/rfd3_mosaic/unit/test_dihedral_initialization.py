"""Dn geometry, explicit scope, compiled routing and legacy draw regression."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from rfd3_mosaic.cli import _write_public_experiment, main
from rfd3_mosaic.experiment import build_execution_plan, resolve_experiment
from rfd3_mosaic.experiment_worker import _sampler_dispatch_overrides
from rfd3_mosaic.geometry.symmetry_registry import build_dihedral_registry
from rfd3_mosaic.hoyeung_initialization import (
    draw_dihedral_geometry,
    draw_geometry,
    prepare_dihedral_poses,
    prepare_hoyeung_poses,
    read_lhd101,
)
from rfd3_mosaic.pose_tasks import _compile_pose
from rfd3_mosaic.schema import load_user_design

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples/rfd3_mosaic/experimental_dihedral_seed.yaml"
SEED = ROOT / "examples/rfd3_mosaic/lhd101_c3/inputs/7mwr_interface.pdb"


class DihedralInitializationTest(unittest.TestCase):
    def test_exact_group_action_preserves_whole_interface(self):
        atoms = read_lhd101(SEED)
        for n in (2, 3, 4):
            for seed in (0, 8):
                with self.subTest(n=n, seed=seed):
                    draw = draw_dihedral_geometry(
                        atoms, random.Random(seed), 70, 100, order=n
                    )
                    xyz = draw["coordinates"]
                    self.assertEqual(xyz.shape, (2 * n, 496, 3))
                    registry = build_dihedral_registry(
                        n, secondary_axis=(1.0, 0.0, 0.0)
                    )
                    reference = np.linalg.norm(
                        atoms[1][:, None] - atoms[1][None], axis=-1
                    )
                    for i, name in enumerate(registry.transform_ids):
                        matrix = registry.transforms[name]
                        self.assertAlmostEqual(np.linalg.det(matrix[:3, :3]), 1.0)
                        np.testing.assert_allclose(
                            xyz[i], xyz[0] @ matrix[:3, :3].T, atol=1e-10
                        )
                        distances = np.linalg.norm(
                            xyz[i, :, None] - xyz[i, None], axis=-1
                        )
                        np.testing.assert_allclose(distances, reference, atol=2e-5)
                    self.assertEqual(
                        draw["seed_contact_components"],
                        [list(range(n)), list(range(n, 2 * n))],
                    )

    def test_cyclic_prefix_matches_original_draw(self):
        atoms = read_lhd101(SEED)
        for n in (3, 4, 6):
            for seed in (0, 8, 723):
                a = draw_geometry(atoms, random.Random(seed), 70, 100, order=n)
                b = draw_dihedral_geometry(atoms, random.Random(seed), 70, 100, order=n)
                for key in (
                    "rotation_deg",
                    "x_translation_angstrom",
                    "orbit_offset",
                    "linker_length",
                    "initial_pose",
                ):
                    self.assertEqual(a[key], b[key])
                np.testing.assert_allclose(
                    a["coordinates"], b["coordinates"][:n], atol=1e-5
                )

    def test_preparation_and_compiler_agree_for_d2_d3(self):
        for n in (2, 3):
            with self.subTest(n=n), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                data = yaml.safe_load(EXAMPLE.read_text())
                data.update(input=str(SEED), symmetry=f"D{n}")
                config = root / "input.yaml"
                config.write_text(yaml.safe_dump(data))
                result = prepare_dihedral_poses(
                    config, root / "poses", count=2, seed=8, axial_offset=25.0
                )
                self.assertEqual(len(result["attempts"]), 2)
                self.assertTrue(result["drag_enabled"])
                self.assertEqual(result["seed_contact_component_count"], 2)
                for row in result["attempts"]:
                    self.assertEqual(row["status"], "staged")
                    task = Path(row["task"])
                    design = load_user_design(task)
                    manifest, _, _, compiled_xyz = _compile_pose(
                        design, task.parent / "check"
                    )
                    links = manifest["scaffold_links"]
                    self.assertEqual(len(links), 2 * n)
                    self.assertTrue(
                        all(
                            x["copy_index"] // n == x["target_copy_index"] // n
                            for x in links
                        )
                    )
                    # Compiler groups follow the exact registry; compare by
                    # source atom identity, not by chain/file ordering.
                    mapping = json.loads(
                        (task.parent / "check/compiled/mapping.json").read_text()
                    )
                    expected = np.load(task.parent / "expected_pre_model_seed.npy")
                    keys, _ = read_lhd101(SEED)
                    lookup = {key: i for i, key in enumerate(keys)}
                    for record in mapping["atom_mappings"]:
                        source = record["source"]
                        key = (
                            source["chain_id"],
                            source["residue_number"],
                            source["atom_name"],
                        )
                        actual = compiled_xyz[record["compiled"]["atom_index"]]
                        reference = expected[
                            record["instance"]["copy_index"], lookup[key]
                        ]
                        np.testing.assert_allclose(
                            actual, reference, atol=0.001, rtol=0
                        )
                with self.assertRaises(FileExistsError):
                    prepare_dihedral_poses(
                        config, root / "poses", count=2, seed=8, axial_offset=25.0
                    )
                with self.assertRaises(ValueError):
                    prepare_hoyeung_poses(
                        config, root / "wrong-method", count=1, seed=0
                    )

    def test_random_pose_drag_default_and_opt_out(self):
        for group in ("C3", "C4", "D2", "D3"):
            dn = group.startswith("D")
            for flag, low_memory in ((None, False), (False, False), (None, True)):
                with (
                    self.subTest(group=group, drag=flag, low_memory=low_memory),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    root = Path(temp)
                    example = (
                        EXAMPLE if dn else EXAMPLE.with_name("hoyeung_contig_cn.yaml")
                    )
                    data = yaml.safe_load(example.read_text())
                    data.update(input=str(SEED), symmetry=group)
                    data["sampling"]["low_memory_mode"] = low_memory
                    data["sampling"].pop("timesteps", None)
                    if flag is not None:
                        data["sampling"]["timesteps"] = 75
                    if flag is not None:
                        data["sampling"]["enable_rigid_drag"] = flag
                    data["output"]["root"] = str(root / "runs")
                    config = root / "template.yaml"
                    config.write_text(yaml.safe_dump(data))
                    self.assertFalse(
                        load_user_design(config).sampling.enable_rigid_drag
                    )
                    prepare = prepare_dihedral_poses if dn else prepare_hoyeung_poses
                    plan = prepare(
                        config,
                        root / "poses",
                        count=1,
                        seed=8,
                        **({"axial_offset": 25.0} if dn else {}),
                    )
                    expected = flag is not False and not low_memory
                    self.assertEqual(plan["drag_enabled"], expected)
                    path = Path(plan["attempts"][0]["task"])
                    task = load_user_design(path)
                    self.assertEqual(task.sampling.enable_rigid_drag, expected)
                    self.assertNotIn("enable_hoyeung_rigid_drag", path.read_text())
                    self.assertIn("enable_rigid_drag", path.read_text())
                    request = _write_public_experiment(
                        task, path, defer_runtime_preflight=True
                    )
                    experiment = resolve_experiment(request)
                    options = _sampler_dispatch_overrides(
                        experiment.payload["sampling"], {}
                    )
                    self.assertEqual(
                        options["num_timesteps"], 50 if flag is None else 75
                    )
                    self.assertEqual(
                        options.get("enable_hoyeung_rigid_drag", False), expected
                    )

    def test_legacy_drag_yaml_is_read_but_only_new_key_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "template.yaml"
            data = yaml.safe_load(EXAMPLE.read_text())
            data.update(input=str(SEED))
            data["sampling"]["enable_hoyeung_rigid_drag"] = False
            config.write_text(yaml.safe_dump(data))
            plan = prepare_dihedral_poses(
                config, root / "poses", count=1, seed=8, axial_offset=25.0
            )
            self.assertFalse(plan["drag_enabled"])
            task = yaml.safe_load(Path(plan["attempts"][0]["task"]).read_text())
            self.assertFalse(task["sampling"]["enable_rigid_drag"])
            self.assertNotIn("enable_hoyeung_rigid_drag", task["sampling"])
            data["sampling"]["enable_rigid_drag"] = True
            config.write_text(yaml.safe_dump(data))
            with self.assertRaises(ValueError):
                load_user_design(config)

    def test_drag_and_decoder_options_survive_pose_preparation(self):
        for n in (2, 3):
            for decoder, drag in ((True, False), (False, True), (True, True)):
                with (
                    self.subTest(n=n, decoder=decoder, drag=drag),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    root = Path(temp)
                    data = yaml.safe_load(EXAMPLE.read_text())
                    data.update(input=str(SEED), symmetry=f"D{n}")
                    data["output"]["root"] = str(root / "runs")
                    backend = (
                        "representative_monomer" if decoder else "explicit_all_copy"
                    )
                    policy = "decoder_dependencies" if decoder else "independent"
                    data["sampling"].update(
                        execution_backend=backend,
                        representative_hidden_policy=policy,
                        enable_rigid_drag=drag,
                    )
                    path = root / "input.yaml"
                    path.write_text(yaml.safe_dump(data))
                    result = prepare_dihedral_poses(
                        path, root / "poses", count=1, seed=8, axial_offset=25.0
                    )
                    self.assertEqual(result["drag_enabled"], drag)
                    task = load_user_design(Path(result["attempts"][0]["task"]))
                    self.assertEqual(task.sampling.execution_backend, backend)
                    self.assertEqual(task.sampling.representative_hidden_policy, policy)
                    self.assertEqual(task.sampling.enable_rigid_drag, drag)
                    request = _write_public_experiment(
                        task,
                        Path(result["attempts"][0]["task"]),
                        defer_runtime_preflight=True,
                    )
                    experiment = resolve_experiment(request)
                    plan = build_execution_plan(experiment)
                    self.assertEqual(plan["sampling"]["enable_rigid_drag"], drag)
                    options = _sampler_dispatch_overrides(
                        experiment.payload["sampling"], {}
                    )
                    self.assertEqual(options["symmetry_execution_backend"], backend)
                    self.assertEqual(options["representative_hidden_policy"], policy)
                    self.assertEqual(
                        options.get("enable_hoyeung_rigid_drag", False), drag
                    )
                    if drag:
                        with self.assertRaisesRegex(
                            ValueError, "standard memory|standard-memory"
                        ):
                            resolve_experiment(request, low_memory_override=True)
                        with self.assertRaisesRegex(ValueError, "legacy mobility"):
                            _sampler_dispatch_overrides(
                                experiment.payload["sampling"],
                                {
                                    "extra": {
                                        "motif_constraint_orbits": [
                                            {
                                                "mobility_mode": "orbit_rigid",
                                                "mobility_proposal": "denoiser_fit",
                                            }
                                        ]
                                    }
                                },
                            )

    def test_representative_without_decoder_policy_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = yaml.safe_load(EXAMPLE.read_text())
            data["input"] = str(SEED)
            data["sampling"]["execution_backend"] = "representative_monomer"
            path = root / "input.yaml"
            path.write_text(yaml.safe_dump(data))
            with self.assertRaisesRegex(ValueError, "explicit_all_copy"):
                prepare_dihedral_poses(
                    path, root / "out", count=1, seed=0, axial_offset=25.0
                )
            self.assertFalse((root / "out").exists())

    def test_invalid_height_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "out"
            for height in (-1, float("nan"), float("inf")):
                with self.subTest(height=height), self.assertRaises(ValueError):
                    prepare_dihedral_poses(
                        EXAMPLE, output, count=1, seed=0, axial_offset=height
                    )
                self.assertFalse(output.exists())

    def test_cli_requires_explicit_height_and_does_not_apply_it_to_cn(self):
        with tempfile.TemporaryDirectory() as temp:
            common = [
                "prepare-poses",
                str(EXAMPLE),
                "--output-dir",
                str(Path(temp) / "out"),
            ]
            with self.assertRaisesRegex(SystemExit, "requires --dihedral-height"):
                main(common + ["--method", "experimental-dihedral"])
            with self.assertRaisesRegex(SystemExit, "requires --method"):
                main(common + ["--dihedral-height", "25"])
            with patch(
                "rfd3_mosaic.hoyeung_initialization.prepare_dihedral_poses",
                return_value={"attempts": [], "requested_count": 0},
            ) as prepare:
                args = common + [
                    "--method",
                    "experimental-dihedral",
                    "--dihedral-height",
                    "25",
                ]
                main(args)
                self.assertEqual(
                    prepare.call_args.kwargs,
                    {"count": 1000, "seed": 0, "axial_offset": 25.0},
                )
                main(args + ["--count", "7"])
                self.assertEqual(
                    prepare.call_args.kwargs,
                    {"count": 7, "seed": 0, "axial_offset": 25.0},
                )


if __name__ == "__main__":
    unittest.main()
