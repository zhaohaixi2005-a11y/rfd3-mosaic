"""Reject a different proper symmetry group before overwriting source copies."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from rfd3.inference.input_parsing import DesignInputSpecification, ensure_input_is_abspath
from rfd3_mosaic.output.rfd3_adapter import compile_rfd3_input


class FixedInputPreflightTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        source = self.root / "seed.pdb"
        atoms = [("ATOM", "N", "ALA", "A", "N", (30.123, 1.456, 7.789)),
                 ("ATOM", "CA", "ALA", "A", "C", (31.456, 1.956, 7.589)),
                 ("ATOM", "C", "ALA", "A", "C", (32.234, .845, 8.299)),
                 ("ATOM", "O", "ALA", "A", "O", (32.902, .988, 9.320)),
                 ("ATOM", "CB", "ALA", "A", "C", (31.920, 3.334, 8.090)),
                 ("HETATM", "CU", "CU", "B", "CU", (31.222, -1.111, 6.555))]
        source.write_text("".join(
            f"{record:6s}{i:5d} {name:>4s} {res:>3s} {chain}{1:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2s}\n"
            for i, (record, name, res, chain, element, (x, y, z)) in enumerate(atoms, 1)
        ) + "END\n")
        spec = {"schema_version": 2, "fragments": {
            "protein": {"source": str(source), "selection": "A/1-1/*", "entity_type": "protein", "role": "functional_motif", "fixed_atoms": "all"},
            "copper": {"source": str(source), "selection": "B/1-1/*", "entity_type": "ligand", "role": "functional_component", "fixed_atoms": "all"}},
            "motion_groups": {"seed": {"members": ["protein", "copper"], "mode": "fixed"}},
            "symmetry": {"transform_sets": {"group": {"type": "cyclic", "order": 3}},
                         "orbits": {"orbit": {"transform_set": "group", "master_groups": ["seed"]}}},
            "generated_segments": {"extension": {"anchor": {"fragment": "protein", "terminus": "C"},
                                                 "length": {"minimum": 5, "maximum": 5}}}}
        config = self.root / "assembly.yaml"
        config.write_text(yaml.safe_dump(spec))
        self.outputs = compile_rfd3_input(config, self.root / "compiled", example_id="case")
        self.raw = ensure_input_is_abspath(json.loads(self.outputs.input_path.read_text())["case"], self.outputs.input_path)

    def tearDown(self):
        self.tmp.cleanup()

    def tilted(self, both=False):
        raw = copy.deepcopy(self.raw)
        q = np.eye(4)
        q[:3, :3] = Rotation.from_euler("x", .2).as_matrix()
        for name, m in list(raw["symmetry"]["declared_transform_matrices"].items()):
            raw["symmetry"]["declared_transform_matrices"][name] = (q @ np.array(m) @ np.linalg.inv(q)).tolist()
        if both:
            raw["extra"]["registry_transform_matrices"] = copy.deepcopy(raw["symmetry"]["declared_transform_matrices"])
        return raw

    def test_declared_tilt_rejected_before_any_copy(self):
        design = DesignInputSpecification.safe_init(**self.tilted())
        original = design.atom_array_input.coord.copy()
        with patch("rfd3.inference.symmetry.symmetry_utils.get_symmetry_unit") as copy_unit:
            with self.assertRaisesRegex(ValueError, "conflicts with compiler registry"):
                design.build()
            copy_unit.assert_not_called()
        np.testing.assert_array_equal(design.atom_array_input.coord, original)

    def test_both_registries_tilted_still_check_actual_coordinates(self):
        design = DesignInputSpecification.safe_init(**self.tilted(both=True))
        with patch("rfd3.inference.symmetry.symmetry_utils.get_symmetry_unit") as copy_unit:
            with self.assertRaisesRegex(ValueError, "coordinates conflict.*before ASU reconstruction"):
                design.build()
            copy_unit.assert_not_called()

    def test_degenerate_points_do_not_authorize_a_different_registry(self):
        design = DesignInputSpecification.safe_init(**self.tilted())
        design.atom_array_input.coord[:] = 0.0
        with self.assertRaisesRegex(ValueError, "conflicts with compiler registry"):
            design.build()

    def test_physical_copy_coordinate_conflict_is_not_rebuilt(self):
        design = DesignInputSpecification.safe_init(**copy.deepcopy(self.raw))
        design.atom_array_input.coord[design.atom_array_input.chain_id == "E", 0] += .002
        with self.assertRaisesRegex(ValueError, "coordinates conflict.*before ASU reconstruction"):
            design.build()

    def test_mapping_integrity_is_required(self):
        design = DesignInputSpecification.safe_init(**copy.deepcopy(self.raw))
        path = self.outputs.mapping_path
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "mapping hash mismatch"):
            design.build()

    def test_mapping_path_is_bound_to_input_JSON_directory(self):
        self.assertEqual(Path(self.raw["extra"]["fixed_input_mapping"]["file"]), self.outputs.mapping_path)

    def test_normal_and_v1_sidecar_fallback_keep_source(self):
        for fallback in (False, True):
            raw = copy.deepcopy(self.raw)
            if fallback:
                del raw["extra"]["fixed_input_mapping"]
            design = DesignInputSpecification.safe_init(**raw)
            original = design.atom_array_input.coord.copy()
            design.build()
            np.testing.assert_array_equal(design.atom_array_input.coord, original)

    def test_legal_common_centering_conjugates_both_registries(self):
        raw = copy.deepcopy(self.raw)
        design = DesignInputSpecification.safe_init(**raw)
        shift = np.array([7.125, -3.25, 5.5])
        h = np.eye(4)
        h[:3, 3] = -shift
        design.atom_array_input.coord -= shift
        for d in (design.symmetry.declared_transform_matrices,
                  design.extra["registry_transform_matrices"]):
            for name, m in list(d.items()):
                d[name] = (h @ np.array(m) @ np.linalg.inv(h)).tolist()
        original = design.atom_array_input.coord.copy()
        design.build()
        np.testing.assert_array_equal(design.atom_array_input.coord, original)

    def rewrite_mapping(self, raw, mutate):
        path = self.outputs.mapping_path
        mapping = json.loads(path.read_text())
        mutate(mapping)
        path.write_text(json.dumps(mapping, indent=2) + "\n")
        raw["extra"]["fixed_input_mapping"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    def assert_identity_rejected_without_copy(self, raw, message):
        design = DesignInputSpecification.safe_init(**raw)
        original = design.atom_array_input.coord.copy()
        with patch("rfd3.inference.symmetry.symmetry_utils.get_symmetry_unit") as copy_unit:
            with self.assertRaisesRegex(ValueError, message):
                design.build()
            copy_unit.assert_not_called()
        np.testing.assert_array_equal(design.atom_array_input.coord, original)

    def test_unknown_source_fragment_with_updated_hash_is_rejected(self):
        raw = copy.deepcopy(self.raw)
        def mutate(mapping):
            row = next(r for r in mapping["atom_mappings"] if r["compiled"]["chain_id"] == "E" and r["source"]["atom_name"] == "N")
            row["source"]["fragment_id"] = "protein_unmatched_copy"
        self.rewrite_mapping(raw, mutate)
        self.assert_identity_rejected_without_copy(raw, "source conflicts with object registry")

    def test_tilt_with_sources_split_per_copy_is_rejected(self):
        raw = self.tilted(both=True)
        def mutate(mapping):
            for row in mapping["atom_mappings"]:
                row["source"]["fragment_id"] += f"_copy_{row['instance']['copy_index']}"
        self.rewrite_mapping(raw, mutate)
        self.assert_identity_rejected_without_copy(raw, "source conflicts with object registry")

    def test_valid_other_instance_cannot_claim_compiled_atom(self):
        raw = copy.deepcopy(self.raw)
        def mutate(mapping):
            row = next(r for r in mapping["atom_mappings"] if r["compiled"]["chain_id"] == "E" and r["source"]["atom_name"] == "N")
            obj = mapping["object_registry"]["records"]["protein@orbit[0]"]
            row["instance"]["fragment_instance_id"] = obj["instance_id"]
            for field in ("motion_group_instance_id", "copy_index", "orbit_id", "transform_id"):
                row["instance"][field] = obj[field]
        self.rewrite_mapping(raw, mutate)
        self.assert_identity_rejected_without_copy(raw, "compiled ownership conflicts")

    def test_copy_relation_must_match_registry(self):
        raw = copy.deepcopy(self.raw)
        self.rewrite_mapping(raw, lambda m: m["atom_mappings"][0]["instance"].update(copy_index=99))
        self.assert_identity_rejected_without_copy(raw, "copy_index conflicts with object registry")

    def test_relabelled_registry_source_must_match_instance_name(self):
        raw = copy.deepcopy(self.raw)
        def mutate(mapping):
            fid = "protein@orbit[2]"
            mapping["object_registry"]["records"][fid]["source_id"] = "protein_unmatched_copy"
            for row in mapping["atom_mappings"]:
                if row["instance"]["fragment_instance_id"] == fid:
                    row["source"]["fragment_id"] = "protein_unmatched_copy"
        self.rewrite_mapping(raw, mutate)
        self.assert_identity_rejected_without_copy(raw, "source/instance identity conflicts")

    def test_source_chain_must_match_registry_selection(self):
        raw = copy.deepcopy(self.raw)
        self.rewrite_mapping(raw, lambda m: m["atom_mappings"][0]["source"].update(chain_id="Z"))
        self.assert_identity_rejected_without_copy(raw, "conflicts with registry selection")

    def test_partial_source_identity_relabel_cannot_create_singleton(self):
        raw = copy.deepcopy(self.raw)
        def mutate(mapping):
            row = next(r for r in mapping["atom_mappings"] if r["compiled"]["chain_id"] == "E" and r["source"]["atom_name"] == "N")
            row["source"]["residue_number"] = 2
            mapping["object_registry"]["records"][row["instance"]["fragment_instance_id"]]["source_selection"] = "A/1-2/*"
        self.rewrite_mapping(raw, mutate)
        self.assert_identity_rejected_without_copy(raw, "atom correspondence differs across copies")
