"""Transport preserves boundary vectors, rigid motifs and exact symmetry."""

import copy
import math

import pytest
import torch
from pydantic import ValidationError
from rfd3.inference.symmetry.drag_transport import SequenceDragTransport
from rfd3.inference.symmetry.hoyeung_drag import HoyeungRigidDrag
from rfd3.model.inference_sampler import ConditionalDiffusionSampler
from rfd3.model.mosaic_acceleration import MosaicDenoiser
from rfd3_batch_fixtures import tiny_model
from test_mosaic_acceleration import c3_example

from rfd3_mosaic.experiment import SAMPLER_PRESETS
from rfd3_mosaic.experiment_worker import _sampler_dispatch_overrides
from rfd3_mosaic.sampling_plan import compile_sampling_plan
from rfd3_mosaic.schema import UserDesignSpec


def bounded_features(symmetry):
    n = int(symmetry[1:])
    rotations = [
        torch.tensor(
            [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]
        )
        for a in [2 * math.pi * j / n for j in range(n)]
    ]
    if symmetry.startswith("D"):
        flip = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
        rotations += [flip @ r for r in rotations]
    count = len(rotations)
    monomer = torch.tensor(
        [
            [9.0, 1, 9],
            [9.0, 1, 10],
            [5.0, 0, 11],
            [5.0, 0, 12],
            [5.0, 2, 11],
            [5.0, 2, 12],
            [7.0, -2, 9],
            [7.0, -2, 10],
        ]
    )
    xyz = torch.cat([monomer @ r.T for r in rotations])[None]
    groups = torch.tensor(
        [
            [
                j * 8,
                j * 8 + 1,
                (j // n * n + (j + 1) % n) * 8 + 6,
                (j // n * n + (j + 1) % n) * 8 + 7,
            ]
            for j in range(count)
        ]
    )
    fixed = torch.tensor([True, True, False, False, False, False, True, True]).repeat(
        count
    )
    transforms = {i: (r, torch.zeros(3)) for i, r in enumerate(rotations)}
    features = dict(
        symmetry_id=symmetry,
        sym_transform=transforms,
        is_motif_atom_with_fixed_coord=fixed,
        is_ca=torch.tensor([True, False] * 4 * count),
        atom_to_token_map=torch.arange(4 * count).repeat_interleave(2),
        asym_id=torch.arange(count).repeat_interleave(4),
        is_protein=torch.ones(4 * count, dtype=torch.bool),
        motif_constraint_group_atom_indices=groups,
        motif_constraint_group_atom_mask=torch.ones_like(groups, dtype=torch.bool),
        motif_constraint_group_orbit_index=torch.zeros(count, dtype=torch.long),
        motif_constraint_group_orbit_transform_id=torch.arange(count),
        motif_constraint_orbit_master_group_index=torch.tensor([0]),
        motif_constraint_orbit_mobility_mode=torch.tensor([0]),
        motif_constraint_orbit_bounds=torch.zeros(1, 2),
    )
    return features, xyz, transforms


@pytest.mark.parametrize("symmetry", ["C3", "D2", "D3"])
def test_boundary_vectors_and_rigid_residues_follow_the_same_interface_motion(symmetry):
    f, xyz, transforms = bounded_features(symmetry)
    outputs = {}
    for mode in ("none", "sequence_linear"):
        drag = HoyeungRigidDrag(f, xyz, transforms, seed=13, transport=mode)
        drag.initialize(xyz)
        outputs[mode] = drag.step(xyz, step_num=1, timesteps=50)
    transported, target = outputs["sequence_linear"]
    torch.testing.assert_close(target, outputs["none"][1], rtol=0, atol=0)
    assert not torch.equal(transported, outputs["none"][0])
    for chain in range(len(transforms)):
        start = chain * 8
        for a, b in [(1, 2), (5, 6), (2, 3), (4, 5)]:
            torch.testing.assert_close(
                transported[:, start + b] - transported[:, start + a],
                xyz[:, start + b] - xyz[:, start + a],
                rtol=0,
                atol=3e-6,
            )
        rotation, _ = transforms[chain]
        torch.testing.assert_close(
            transported[:, start : start + 8],
            transported[:, :8] @ rotation.T,
            rtol=0,
            atol=3e-6,
        )
    for group in f["motif_constraint_group_atom_indices"]:
        torch.testing.assert_close(
            torch.cdist(transported[:, group], transported[:, group]),
            torch.cdist(xyz[:, group], xyz[:, group]),
            rtol=0,
            atol=5e-6,
        )


def test_single_residue_between_different_anchors_is_rejected():
    f = dict(
        atom_to_token_map=torch.arange(3), asym_id=torch.zeros(3, dtype=torch.long)
    )
    with pytest.raises(ValueError, match="One generated residue"):
        SequenceDragTransport(
            f, [torch.tensor([0]), torch.tensor([2])], torch.tensor([True, False, True])
        )


def test_partial_tokens_keep_their_interface_owner():
    f = dict(
        atom_to_token_map=torch.tensor([0, 0, 1, 1]),
        asym_id=torch.zeros(2, dtype=torch.long),
    )
    transport = SequenceDragTransport(
        f,
        [torch.tensor([0]), torch.tensor([3])],
        torch.tensor([True, False, False, True]),
    )
    torch.testing.assert_close(transport.weights, torch.eye(2), rtol=0, atol=0)


def test_public_transport_setting_is_validated_and_dispatched():
    payload = dict(
        name="transport-test",
        input="motif.pdb",
        symmetry="C3",
        sampling=dict(enable_rigid_drag=True, drag_transport="sequence_linear"),
    )
    design = UserDesignSpec.model_validate(payload)
    settings = compile_sampling_plan(design).diffusion.model_dump()
    settings["sampler"] = dict(SAMPLER_PRESETS["exact_mosaic"])
    overrides = _sampler_dispatch_overrides(settings, {})
    assert overrides["drag_transport"] == "sequence_linear"
    assert (
        ConditionalDiffusionSampler(
            gamma_0=0.6, use_classifier_free_guidance=False, **overrides
        ).sampler.drag_transport
        == "sequence_linear"
    )
    payload["sampling"]["enable_rigid_drag"] = False
    with pytest.raises(ValidationError, match="requires enable_rigid_drag"):
        UserDesignSpec.model_validate(payload)


def test_real_padded_bf16_keeps_noise_and_rigid_constraints_with_transport(monkeypatch):
    ex = c3_example()
    f, xyz, _ = bounded_features("C3")
    features = ex["feats"]
    features.update(f)
    features["motif_pos"] = xyz[0].clone()
    features["is_motif_atom_with_fixed_seq"] = f[
        "is_motif_atom_with_fixed_coord"
    ].clone()
    features["is_motif_token_with_fully_fixed_coord"] = f[
        "is_motif_atom_with_fixed_coord"
    ][::2].clone()
    membership = torch.zeros(3, 24, dtype=torch.bool)
    membership.scatter_(1, f["motif_constraint_group_atom_indices"], True)
    features["motif_constraint_group_membership"] = membership
    model = tiny_model(bf16=True)
    model.mosaic_denoiser_backend = "padded"
    model.mosaic_network_precision = "bf16-mixed"
    original = MosaicDenoiser.__call__
    seen = []

    def observe(self, **kwargs):
        seen.append((kwargs["X_noisy_L"].clone(), kwargs["f"]["motif_pos"].clone()))
        return original(self, **kwargs)

    monkeypatch.setattr(MosaicDenoiser, "__call__", observe)
    initial, rng = [], []
    for mode in ("none", "sequence_linear"):
        model.inference_sampler = ConditionalDiffusionSampler(
            kind="symmetry",
            num_timesteps=4,
            gamma_0=0.6,
            allow_realignment=False,
            use_classifier_free_guidance=False,
            symmetry_state_mode="orbit_average",
            symmetry_noise_mode="coupled",
            preserve_fixed_motif_during_symmetry=True,
            require_motif_constraint_groups=True,
            enable_hoyeung_rigid_drag=True,
            cache_static_atom_pair_bias=False,
            drag_transport=mode,
        )
        seen.clear()
        torch.manual_seed(51)
        with torch.no_grad():
            result = model(
                {"f": copy.deepcopy(features), "capture_trajectories": False},
                coord_atom_lvl_to_be_noised=xyz.clone(),
            )
        initial.append(seen[0][0])
        rng.append(torch.random.get_rng_state())
        out = result["X_L"]
        fixed = f["is_motif_atom_with_fixed_coord"]
        assert out.dtype == torch.float32
        torch.testing.assert_close(out[0, fixed], seen[-1][1][fixed], rtol=0, atol=1e-4)
        assert result["hoyeung_drag_diagnostics"]["transport"] == mode
        for j, (rotation, translation) in f["sym_transform"].items():
            torch.testing.assert_close(
                out[:, j * 8 : (j + 1) * 8],
                out[:, :8] @ rotation.T + translation,
                rtol=0,
                atol=1e-4,
            )
    torch.testing.assert_close(*initial, rtol=0, atol=0)
    assert torch.equal(*rng)
