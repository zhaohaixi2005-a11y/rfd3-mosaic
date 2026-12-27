"""Verify Cα displacement, interface rigidity and target updates."""

import math
import random
import unittest

import torch
from rfd3.inference.symmetry.constraint_runtime import MosaicConstraintRuntime
from rfd3.inference.symmetry.hoyeung_drag import HoyeungRigidDrag
from rfd3.inference.symmetry.joint_projector import UnifiedJointProjector


def fixture(symmetry="C3"):
    n = int(symmetry[1:])
    # Each chain contains two interface fragments and two generated residues.
    # The fixture retains only the Cα and backbone nitrogen atoms.
    rotations = []
    for j in range(n):
        a = 2 * math.pi * j / n
        rotations.append(
            torch.tensor(
                [
                    [math.cos(a), -math.sin(a), 0],
                    [math.sin(a), math.cos(a), 0],
                    [0, 0, 1.0],
                ]
            )
        )
    monomer = torch.tensor(
        [
            [9.0, 1, 0],
            [9.0, 1, 1],
            [7.0, -2, 0],
            [7.0, -2, 1],
            [5.0, 0, 0],
            [5.0, 0, 1],
            [5.0, 2, 0],
            [5.0, 2, 1],
        ]
    )
    if symmetry.startswith("D"):
        flip = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
        rotations += [flip @ r for r in rotations]
        monomer[:, 2] += 9.0
        monomer[4:, 2] += 2.0
    count = len(rotations)
    xyz = torch.cat([monomer @ r.T for r in rotations])[None]
    groups = torch.tensor(
        [
            [
                j * 8,
                j * 8 + 1,
                (j // n * n + (j + 1) % n) * 8 + 2,
                (j // n * n + (j + 1) % n) * 8 + 3,
            ]
            for j in range(count)
        ]
    )
    fixed = torch.tensor([True] * 4 + [False] * 4).repeat(count)
    features = {
        "is_motif_atom_with_fixed_coord": fixed,
        "is_ca": torch.tensor([True, False] * (4 * count)),
        "atom_to_token_map": torch.arange(4 * count).repeat_interleave(2),
        "asym_id": torch.arange(count).repeat_interleave(4),
        "is_protein": torch.ones(4 * count, dtype=torch.bool),
        "symmetry_id": symmetry,
        "motif_constraint_group_atom_indices": groups,
        "motif_constraint_group_atom_mask": torch.ones_like(groups, dtype=torch.bool),
        "motif_constraint_group_orbit_index": torch.zeros(count, dtype=torch.long),
        "motif_constraint_group_orbit_transform_id": torch.arange(count),
        "motif_constraint_orbit_master_group_index": torch.tensor([0]),
        "motif_constraint_orbit_mobility_mode": torch.tensor([0]),
        "motif_constraint_orbit_bounds": torch.zeros(1, 2),
    }
    transforms = {i: (r, torch.zeros(3)) for i, r in enumerate(rotations)}
    features["sym_transform"] = transforms
    return features, xyz, transforms


class HoyeungDragTests(unittest.TestCase):
    def test_schedule_scale_preserves_uniform_rigid_motion(self):
        for symmetry in ("C3", "D2", "D3"):
            f, xyz, transforms = fixture(symmetry)
            outputs = []
            for scale in (1.0, 0.25):
                drag = HoyeungRigidDrag(f, xyz, transforms, seed=123)
                drag.initialize(xyz)
                candidate, target = drag.step(
                    xyz, step_num=1, timesteps=50, motion_scale=scale
                )
                self.assertLess(
                    drag.diagnostics(candidate)["interface_internal_distance_error_A"],
                    1e-5,
                )
                outputs.append(target)
            torch.testing.assert_close(
                outputs[1] - xyz, (outputs[0] - xyz) * 0.25, rtol=0, atol=1e-6
            )

    def test_literal_ca_formula_and_rigid_all_atom_motion(self):
        f, xyz, transforms = fixture()
        drag = HoyeungRigidDrag(f, xyz, transforms, seed=123, random_drag=False)
        drag.initialize(xyz)
        ca = xyz[0, :8:2]
        expected_contacts = (
            ((ca[:, None] - ca[None]).square().sum(-1).sqrt() <= 8).sum(0)[:2].sum()
        )
        self.assertEqual(drag.initial_contacts, expected_contacts)
        candidate, target = drag.step(xyz, step_num=1, timesteps=50)
        # Ho-Yeung source: adjacent generated monomer mean minus interface CA mean,
        # multiplied by initial/current contacts, 1/T and generated fraction.
        center0 = xyz[0, [4, 6]].mean(0)
        center1 = xyz[0, [12, 14]].mean(0)
        interface = xyz[0, [0, 10]].mean(0)
        expected_delta = ((center0 + center1) / 2 - interface) / 50 * 0.5
        torch.testing.assert_close(
            target[0, [0, 1, 10, 11]] - xyz[0, [0, 1, 10, 11]],
            expected_delta.expand(4, 3),
        )
        torch.testing.assert_close(
            candidate[:, ~drag.fixed], xyz[:, ~drag.fixed], rtol=0, atol=0
        )
        self.assertLess(
            drag.diagnostics(candidate)["interface_internal_distance_error_A"], 1e-5
        )

    def test_reproducible_independent_rng_and_48_updates(self):
        f, xyz, transforms = fixture()
        random.seed(12)
        state = random.getstate()
        outputs = []
        for _ in range(2):
            drag = HoyeungRigidDrag(f, xyz, transforms, seed=55)
            drag.initialize(xyz)
            current, _ = drag.step(xyz, step_num=0, timesteps=50)
            self.assertIs(current, xyz)
            for i in range(1, 49):
                current, _ = drag.step(current, step_num=i, timesteps=50)
            outputs.append(current)
            self.assertEqual(drag.diagnostics(current)["updates"], 48)
        self.assertEqual(state, random.getstate())
        torch.testing.assert_close(*outputs, rtol=0, atol=0)
        self.assertFalse(torch.equal(xyz, outputs[0]))

    def test_rejects_asymmetric_state_and_incompatible_symmetry(self):
        f, xyz, transforms = fixture()
        drag = HoyeungRigidDrag(f, xyz, transforms, seed=1)
        drag.initialize(xyz)
        bad = xyz.clone()
        bad[0, 4] += 10
        with self.assertRaisesRegex(ValueError, "symmetry-consistent"):
            drag.step(bad, step_num=1, timesteps=50)
        f["symmetry_id"] = "T"
        with self.assertRaisesRegex(ValueError, "Cn"):
            HoyeungRigidDrag(f, xyz, transforms, seed=1)

    def test_new_target_survives_prediction_update_and_finalization(self):
        f, xyz, transforms = fixture()
        fixed = f["is_motif_atom_with_fixed_coord"]

        def restore(x, target, mask):
            result = x.clone()
            result[:, mask] = target[:, mask]
            return result

        projector = UnifiedJointProjector(
            project_symmetry=lambda x: x,
            restore_constraints=restore,
            validate_closure=lambda x, label: None,
        )
        runtime = MosaicConstraintRuntime(
            projector=projector, fixed_target=xyz, fixed_mask=fixed
        )
        runtime.initialize_state(xyz)
        drag = HoyeungRigidDrag(f, xyz, transforms, seed=2)
        drag.initialize(xyz)
        moved, target = drag.step(xyz, step_num=1, timesteps=50)
        runtime.publish_pre_model_target(moved, target, projector)
        predicted = runtime.process_model_prediction(xyz, step_num=1, total_steps=49)
        result = runtime.finalize(runtime.project_state_update(predicted, step_num=1))
        torch.testing.assert_close(result[:, fixed], target[:, fixed], rtol=0, atol=0)
        self.assertFalse(torch.equal(result[:, fixed], xyz[:, fixed]))
        self.assertEqual(runtime.diagnostics()["phase_counts"]["pre_model_drag"], 1)

    def test_dynamic_conditioning_and_cache_lifecycle(self):
        for symmetry in ("C3", "D2", "D3"):
            for backend in ("explicit_all_copy", "representative_monomer"):
                with self.subTest(symmetry=symmetry, backend=backend):
                    self.check_sampler(symmetry, backend)

    def check_sampler(self, symmetry, backend):
        from rfd3.model.inference_sampler import SampleDiffusionWithSymmetry

        f, xyz, transforms = fixture(symmetry)
        count = len(transforms)
        f.update(
            atom_to_token_map=torch.arange((8 * count)),
            asym_id=torch.arange(count).repeat_interleave(8),
            is_protein=torch.ones((8 * count), dtype=torch.bool),
            sym_entity_id=torch.zeros((8 * count), dtype=torch.long),
            sym_transform_id=torch.arange(count).repeat_interleave(8),
            is_sym_asu=torch.arange((8 * count)) < 8,
            sym_orbit_slot=torch.arange(8).repeat(count),
            sym_orbit_slot_verified=torch.tensor(True),
            ref_element=torch.zeros((8 * count), dtype=torch.long),
            motif_pos=xyz[0].clone(),
            is_motif_atom_with_fixed_seq=f["is_motif_atom_with_fixed_coord"].clone(),
            is_motif_token_with_fully_fixed_coord=f[
                "is_motif_atom_with_fixed_coord"
            ].clone(),
            unindexing_pair_mask=torch.zeros(
                (8 * count), (8 * count), dtype=torch.bool
            ),
        )
        membership = torch.zeros(count, (8 * count), dtype=torch.bool)
        membership.scatter_(1, f["motif_constraint_group_atom_indices"], True)
        f["motif_constraint_group_membership"] = membership
        initial = f["motif_pos"].clone()
        refreshed = []
        seen = []

        def initializer(runtime_f):
            refreshed.append(runtime_f["motif_pos"].clone())
            return {"conditioning_snapshot": runtime_f["motif_pos"].clone()}

        class Diffusion(torch.nn.Module):
            def forward(
                self,
                X_noisy_L,
                f,
                conditioning_snapshot,
                atom_pair_bias_cache,
                **kwargs,
            ):
                torch.testing.assert_close(
                    f["motif_pos"], conditioning_snapshot, rtol=0, atol=0
                )
                assert atom_pair_bias_cache.entries == {}
                atom_pair_bias_cache.entries["test"] = (
                    "must be cleared before next call"
                )
                seen.append(f["motif_pos"].clone())
                # Remove test sentinel before diagnostic calculation on final call.
                if len(seen) == 3:
                    atom_pair_bias_cache.entries.clear()
                return {"X_L": X_noisy_L * 0.5}

        sampler = SampleDiffusionWithSymmetry(
            num_timesteps=4,
            gamma_0=0.6,
            allow_realignment=False,
            symmetry_execution_backend=backend,
            representative_hidden_policy="decoder_dependencies"
            if backend == "representative_monomer"
            else "independent",
            symmetry_state_mode="orbit_average",
            symmetry_noise_mode="coupled",
            preserve_fixed_motif_during_symmetry=True,
            require_motif_constraint_groups=True,
            cache_static_atom_pair_bias=True,
            enable_hoyeung_rigid_drag=True,
        )
        with torch.no_grad():
            result = sampler.sample_diffusion_like_af3(
                f=f,
                diffusion_module=Diffusion(),
                diffusion_batch_size=1,
                coord_atom_lvl_to_be_noised=xyz,
                initializer_outputs=initializer(f),
                feature_initializer=initializer,
                ref_initializer_outputs=None,
                f_ref=None,
            )
        assert len(refreshed) == len(seen) == 3
        assert result["hoyeung_drag_diagnostics"]["updates"] == 2
        torch.testing.assert_close(f["motif_pos"], initial, rtol=0, atol=0)
        assert not torch.equal(seen[-1], initial)
        fixed = f["is_motif_atom_with_fixed_coord"]
        torch.testing.assert_close(
            result["X_L"][0, fixed], seen[-1][fixed], atol=1e-4, rtol=0
        )

        diag = result["hoyeung_drag_diagnostics"]
        self.assertEqual(diag["conditioning_refreshes"], 2)
        self.assertEqual(diag["static_pair_cache_invalidations"], 2)
        self.assertEqual(
            diag["seed_component_sizes"],
            [int(symmetry[1:])] * (2 if symmetry.startswith("D") else 1),
        )
        self.assertEqual(
            "representative_monomer_diagnostics" in result,
            backend == "representative_monomer",
        )

    def test_invalid_dihedral_incidence(self):
        f, xyz, transforms = fixture("D3")
        groups = f["motif_constraint_group_atom_indices"]
        groups[[0, 3], 2:] = groups[[3, 0], 2:]
        with self.assertRaisesRegex(ValueError, "rings"):
            HoyeungRigidDrag(f, xyz, transforms, seed=1)


if __name__ == "__main__":
    unittest.main()
