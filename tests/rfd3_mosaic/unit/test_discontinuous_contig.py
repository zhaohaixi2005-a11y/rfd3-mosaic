"""Cross-copy path and replay regressions for a split Cn interface."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from rfd3_mosaic.assembly_compiler import compile_experiment_assembly
from rfd3_mosaic.experiment_worker import _sampler_dispatch_overrides
from rfd3_mosaic.hoyeung_initialization import (
    prepare_dihedral_poses,
    prepare_hoyeung_poses,
)
from rfd3_mosaic.rfd3_prevalidate import (
    default_preflight_sampler,
    prevalidate_rfd3_input,
)
from rfd3_mosaic.schema import load_user_design

EXAMPLE = (
    Path(__file__).resolve().parents[3]
    / "examples/rfd3_mosaic/discontinuous_contig_cn.yaml"
)


class DiscontinuousContigTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "input.yaml"
        self.template = yaml.safe_load(EXAMPLE.read_text())
        self.template["input"] = str(EXAMPLE.parent / self.template["input"])

    def _prepare(self, payload, name="poses", count=1):
        self.config.write_text(yaml.safe_dump(payload))
        return prepare_hoyeung_poses(self.config, self.root / name, count=count, seed=8)

    def test_paths_follow_the_target_copy_after_the_bridge(self):
        a, b = "X165-174/5/X180-194", "Y211-220/5/Y226-241"
        for i, (left, right, offset) in enumerate(
            [(b, a, -1), (a, b, 1), ("Y211-241", a, -1), (b, "X165-194", -1)]
        ):
            with self.subTest(left=left, right=right):
                payload = dict(self.template, contig=f"{left}/70-100/{right}")
                if i == 1:
                    payload["sampling"] = {
                        "execution_backend": "representative_monomer",
                        "representative_hidden_policy": "decoder_dependencies",
                    }
                if i >= 2:
                    payload["sampling"] = {"enable_rigid_drag": False}
                manifest = self._prepare(payload, f"poses{i}")
                row = manifest["attempts"][0]
                self.assertEqual(row["status"], "staged", row)
                self.assertEqual(row["orbit_offset"], offset)
                self.assertEqual(row["linker_length"], 76)
                bridge = int("/" in left)
                self.assertEqual(manifest["bridge_index"], bridge)
                lengths = [5] * bridge + [76] + [5] * int("/" in right)
                self.assertEqual(row["linker_lengths"], lengths)
                task = Path(row["task"])
                design = load_user_design(task)
                self.assertEqual(
                    [link.orbit_offset for link in design.generation],
                    [offset if j == bridge else 0 for j in range(len(lengths))],
                )
                assembly = compile_experiment_assembly(
                    {
                        "kind": "user_design",
                        "config": str(task),
                        "example_id": design.name,
                    },
                    task.parent / "compiled",
                    project_directory=task.parent,
                    experiment_name=design.name,
                )
                raw = json.loads(assembly.input_path.read_text())[assembly.example_id]
                extra = raw["extra"]
                # Each source range must occur once, even after a change of copy.
                (path,) = extra["asu_scaffold_segments"]
                self.assertNotIn("/0", raw["contig"])
                self.assertEqual(len(path["path_selectors"]), len(lengths) + 1)
                self.assertEqual(path["target_copy_index"], offset % 3)
                self.assertEqual(
                    [
                        extra["materialized_linker_lengths"][key]
                        for key in path["link_instance_ids"]
                    ],
                    lengths,
                )
                for group in extra["motif_constraint_groups"]:
                    self.assertEqual(group["geometry_lock"], "joint_rigid")
                    self.assertEqual(len(group["members"]), len(lengths) + 1)
                    self.assertEqual(
                        len({m["sym_transform_id"] for m in group["members"]}), 2
                    )

                sampling = design.sampling.model_dump(mode="json")
                sampling["sampler"] = default_preflight_sampler(raw)
                report = prevalidate_rfd3_input(
                    assembly.input_path,
                    inference_sampler=_sampler_dispatch_overrides(sampling, raw),
                )
                self.assertEqual(report["status"], "passed")
                self.assertTrue(report["runtime_features_validated"])
                self.assertTrue(report["sampler_compatibility_validated"])
                self.assertEqual(list(report["residues_per_chain"].values()), [137] * 3)
                self.assertEqual(report["resolved_motif_constraint_group_count"], 3)
                self.assertEqual(
                    report["fixed_coordinate_atom_count"],
                    3 * len(manifest["atom_order"]),
                )

    def test_missing_gap_atoms_do_not_change_the_draw(self):
        original = self._prepare(self.template)
        source = Path(self.template["input"])
        trimmed = self.root / "split.pdb"
        skipped = {"A": range(175, 180), "B": range(221, 226)}
        trimmed.write_text(
            "".join(
                line
                for line in source.read_text().splitlines(keepends=True)
                if not (
                    line.startswith("ATOM  ") and int(line[22:26]) in skipped[line[21]]
                )
            )
        )
        self.assertLess(trimmed.stat().st_size, source.stat().st_size)
        actual = self._prepare(dict(self.template, input=str(trimmed)), "trimmed")
        self.assertEqual(actual["atom_order"], original["atom_order"])
        self.assertEqual(
            actual["fragment_selectors"],
            ["B211-220", "B226-241", "A165-174", "A180-194"],
        )
        self.assertEqual(
            (actual["from_selector"], actual["to_selector"]), ("B226-241", "A165-174")
        )
        self.assertEqual(sum(k[2] == "CA" for k in actual["atom_order"]), 51)
        np.testing.assert_array_equal(
            np.load(self.root / "poses/trial-0000/expected_pre_model_seed.npy"),
            np.load(self.root / "trimmed/trial-0000/expected_pre_model_seed.npy"),
        )

    def test_explicit_link_order_and_shared_length_survive_replay(self):
        data = load_user_design(EXAMPLE).model_dump(mode="json", exclude_none=True)
        first, bridge, last = data["generation"]
        first.update(length={"minimum": 4, "maximum": 8}, tie_group="shared")
        last.update(length={"minimum": 6, "maximum": 9}, tie_group="shared")
        data["generation"] = [last, first, bridge]
        manifest = self._prepare(data, count=8)
        for row in manifest["attempts"]:
            left, middle, right = row["linker_lengths"]
            self.assertEqual(left, right)
            self.assertTrue(6 <= left <= 8)
            self.assertEqual(middle, row["linker_length"])
            links = load_user_design(row["task"]).generation
            self.assertEqual(
                [link.length.minimum for link in links], row["linker_lengths"]
            )
            self.assertTrue(
                all(link.length.minimum == link.length.maximum for link in links)
            )

    def test_rejects_bad_expanded_paths_before_writing(self):
        for case in (
            "branch",
            "offset",
            "group",
            "overlap",
            "ties",
            "zero",
            "dihedral",
        ):
            with self.subTest(case=case):
                data = load_user_design(EXAMPLE).model_dump(
                    mode="json", exclude_none=True
                )
                first, bridge, last = data["generation"]
                if case == "branch":
                    last["from_selector"] = bridge["from_selector"]
                elif case == "offset":
                    last["orbit_offset"] = 1
                elif case == "group":
                    data["constraints"][-1]["coupling_group"] = "other"
                elif case == "overlap":
                    last["to_selector"] = data["constraints"][1]["selector"] = (
                        "A174-194"
                    )
                elif case == "ties":
                    first["tie_group"] = bridge["tie_group"] = "shared"
                elif case == "zero":
                    last["length"] = {"minimum": 0, "maximum": 5}
                else:
                    data["symmetry"] = "D3"
                with self.assertRaises(ValueError):
                    if case == "dihedral":
                        self.config.write_text(yaml.safe_dump(data))
                        prepare_dihedral_poses(
                            self.config,
                            self.root / "poses",
                            count=1,
                            seed=8,
                            axial_offset=25,
                        )
                    else:
                        self._prepare(data)
                self.assertFalse((self.root / "poses").exists())
