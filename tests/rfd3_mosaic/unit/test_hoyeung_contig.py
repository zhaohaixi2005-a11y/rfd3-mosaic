"""Public input and geometry regression checks, without model weights."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from rfd3_mosaic.hoyeung_initialization import (
    draw_geometry,
    prepare_hoyeung_poses,
    read_interface_seed,
    read_lhd101,
)
from rfd3_mosaic.pose_tasks import _compile_pose
from rfd3_mosaic.schema import UserDesignSpec, load_user_design
from rfd3_mosaic.structure.pdb import read_structure_atoms

ROOT = Path(__file__).resolve().parents[3]
SEED = ROOT / "examples/rfd3_mosaic/lhd101_c3/inputs/7mwr_interface.pdb"
OLD = ROOT / "examples/rfd3_mosaic/simple_interface_seed.yaml"


def declaration(**changes):
    return {
        "name": "contig-test",
        "input": str(SEED),
        "symmetry": "C3",
        "contig": "Y211-241/70-100/X165-194",
        **changes,
    }


class HoYeungContigTest(unittest.TestCase):
    def test_shorthand_matches_explicit_original(self):
        actual = UserDesignSpec.model_validate(declaration())
        old = load_user_design(OLD)
        self.assertEqual(actual.generation, old.generation)
        self.assertEqual(actual.constraints, old.constraints)
        self.assertEqual(actual.task, old.task)
        # Resolved task files contain only one authoritative representation.
        payload = actual.model_dump(mode="json", exclude_none=True)
        self.assertNotIn("contig", payload)
        self.assertEqual(UserDesignSpec.model_validate(payload), actual)

    def test_reverse_order_and_fixed_length(self):
        design = UserDesignSpec.model_validate(
            declaration(contig="[X165-194/80/Y211-241]")
        )
        link = design.generation[0]
        self.assertEqual(
            (link.from_selector, link.to_selector), ("A165-194", "B211-241")
        )
        self.assertEqual((link.length.minimum, link.length.maximum), (80, 80))

    def test_invalid_or_conflicting_inputs_fail(self):
        for change in (
            {"contig": "X1-2/5/X3-4"},
            {"contig": "X2-1/5/Y1-2"},
            {"contig": "X1-2/9-5/Y1-2"},
            {"contig": "X1-2/0/Y1-2"},
            {"contig": "X1-2/5/Y1-2/0 Z1-2"},
            {"contig": ["X1-2/5/Y1-2"]},
            {"symmetry": "D3"},
            {"symmetry": "T"},
            {"symmetry": "C2"},
            {"generation": [{"kind": "between"}]},
            {"constraints": [{"kind": "fixed_xyz", "selector": "A165-194"}]},
            {"task": "create_symmetric_interface"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                UserDesignSpec.model_validate(declaration(**change))

    def test_generic_reader_keeps_legacy_coordinates_exact(self):
        original = read_lhd101(SEED)
        generic = read_interface_seed(SEED, ("B211-241", "A165-194"))
        self.assertEqual(generic[0], original[0])
        np.testing.assert_array_equal(generic[1], original[1])
        # Unpinned file bytes are now accepted, without changing the atom content.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "custom.pdb"
            path.write_bytes(SEED.read_bytes() + b"\nREMARK custom input\n")
            np.testing.assert_array_equal(
                read_interface_seed(path, ("A165-194", "B211-241"))[1], original[1]
            )

    def test_cyclic_geometry_and_pairing_in_both_sequence_directions(self):
        atoms = read_interface_seed(SEED, ("A165-194", "B211-241"))
        for order in (3, 4, 5, 6):
            for source, target in (("B", "A"), ("A", "B")):
                for seed in (0, 8):
                    with self.subTest(order=order, source=source, seed=seed):
                        draw = draw_geometry(
                            atoms,
                            random.Random(seed),
                            70,
                            100,
                            order=order,
                            from_chain=source,
                            to_chain=target,
                        )
                        xyz = draw["coordinates"]
                        self.assertEqual(xyz.shape, (order, 496, 3))
                        a = [
                            i
                            for i, k in enumerate(atoms[0])
                            if k[0] == source and k[2] == "N"
                        ]
                        b = [
                            i
                            for i, k in enumerate(atoms[0])
                            if k[0] == target and k[2] == "N"
                        ]
                        distances = {
                            offset: np.linalg.norm(
                                xyz[0, a].mean(axis=0) - xyz[offset, b].mean(axis=0)
                            )
                            for offset in (1, -1)
                        }
                        self.assertLessEqual(
                            distances[draw["orbit_offset"]],
                            min(distances.values()) + 1e-5,
                        )
                        # Each complete interface copy remains rigid.
                        expected = np.linalg.norm(atoms[1][0] - atoms[1][-1])
                        np.testing.assert_allclose(
                            np.linalg.norm(xyz[:, 0] - xyz[:, -1], axis=1),
                            expected,
                            atol=1e-5,
                        )

    def test_cn_contigs_compile_to_the_expected_seed_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for order in (3, 4, 5, 6):
                for reverse in (False, True):
                    with self.subTest(order=order, reverse=reverse):
                        stem = f"c{order}-{reverse}"
                        config = root / f"{stem}.yaml"
                        contig = (
                            "X165-194/70-100/Y211-241"
                            if reverse
                            else "Y211-241/70-100/X165-194"
                        )
                        config.write_text(
                            yaml.safe_dump(
                                declaration(symmetry=f"C{order}", contig=contig)
                            )
                        )
                        report = prepare_hoyeung_poses(
                            config, root / stem, count=1, seed=8
                        )
                        row = report["attempts"][0]
                        self.assertEqual(row["status"], "staged")
                        task = Path(row["task"])
                        _, _, _, actual = _compile_pose(
                            load_user_design(task), root / f"compiled-{stem}"
                        )
                        expected = np.load(
                            task.parent / "expected_pre_model_seed.npy"
                        ).reshape(-1, 3)
                        self.assertEqual(actual.shape, expected.shape)
                        for source, target in ((actual, expected), (expected, actual)):
                            for start in range(0, len(source), 128):
                                distances = np.linalg.norm(
                                    source[start : start + 128, None] - target[None],
                                    axis=-1,
                                )
                                self.assertLess(distances.min(axis=1).max(), 2e-3)

    def test_other_chain_names_and_selected_ranges(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "renamed.pdb"
            lines = []
            for line in SEED.read_text().splitlines():
                if line.startswith("ATOM  "):
                    line = line[:21] + {"A": "C", "B": "D"}[line[21]] + line[22:]
                lines.append(line)
            path.write_text("\n".join(lines) + "\n")
            config = root / "custom.yaml"
            config.write_text(
                yaml.safe_dump(
                    declaration(
                        input=str(path), symmetry="C4", contig="D215-230/70/C170-190"
                    )
                )
            )
            report = prepare_hoyeung_poses(config, root / "out", count=1, seed=0)
            row = report["attempts"][0]
            self.assertEqual(row["status"], "staged")
            self.assertEqual(report["pairing_convention"], "D(k) to C(k+offset)")
            atoms = read_interface_seed(path, ("D215-230", "C170-190"))
            self.assertEqual(
                {(c, r) for c, r, _ in atoms[0]},
                {
                    (c, r)
                    for c, lo, hi in (("C", 170, 190), ("D", 215, 230))
                    for r in range(lo, hi + 1)
                },
            )
            task = Path(row["task"])
            _, _, _, actual = _compile_pose(load_user_design(task), root / "compiled")
            self.assertEqual(actual.shape[0], 4 * len(atoms[0]))
            expected = np.load(task.parent / "expected_pre_model_seed.npy").reshape(
                -1, 3
            )
            distances = np.linalg.norm(actual[:, None] - expected[None], axis=-1)
            self.assertLess(distances.min(axis=0).max(), 2e-3)
            self.assertLess(distances.min(axis=1).max(), 2e-3)

    def test_missing_backbone_or_residue_fails_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for remove_all in (True, False):
                path = root / f"bad-{remove_all}.pdb"
                path.write_text(
                    "\n".join(
                        line
                        for line in SEED.read_text().splitlines()
                        if not (
                            line.startswith("ATOM  ")
                            and line[21] == "A"
                            and int(line[22:26]) == 170
                            and (remove_all or line[12:16].strip() == "N")
                        )
                    )
                    + "\n"
                )
                config = root / "bad.yaml"
                config.write_text(yaml.safe_dump(declaration(input=str(path))))
                output = root / f"out-{remove_all}"
                with self.assertRaisesRegex(
                    ValueError, "missing residues|Incomplete backbone"
                ):
                    prepare_hoyeung_poses(config, output, count=1, seed=0)
                self.assertFalse(output.exists())

    def test_mmcif_label_ids_are_used(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            atoms = read_structure_atoms(SEED)
            path = root / "seed.cif"
            columns = "group_PDB id label_atom_id label_alt_id label_comp_id label_asym_id label_seq_id auth_asym_id auth_seq_id Cartn_x Cartn_y Cartn_z type_symbol"
            text = (
                "data_seed\nloop_\n"
                + "\n".join("_atom_site." + c for c in columns.split())
                + "\n"
            )
            for a in atoms:
                x, y, z = a.coordinate
                text += f"ATOM {a.serial} {a.atom_name} . {a.residue_name} {a.chain_id} {a.residue_number} Z {a.residue_number + 1000} {x} {y} {z} {a.element}\n"
            path.write_text(text + "#\n")
            expected = read_lhd101(SEED)
            actual = read_interface_seed(path, ("A165-194", "B211-241"))
            self.assertEqual(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
            config = root / "cif.yaml"
            config.write_text(yaml.safe_dump(declaration(input=str(path))))
            report = prepare_hoyeung_poses(config, root / "out", count=1, seed=0)
            self.assertEqual(report["attempts"][0]["status"], "staged")
            copied = load_user_design(Path(report["attempts"][0]["task"])).input
            self.assertEqual(copied.suffix, ".cif")
            self.assertEqual(copied.read_bytes(), path.read_bytes())
            _, _, _, compiled = _compile_pose(
                load_user_design(Path(report["attempts"][0]["task"])), root / "compiled"
            )
            self.assertEqual(compiled.shape, (3 * len(atoms), 3))


if __name__ == "__main__":
    unittest.main()
