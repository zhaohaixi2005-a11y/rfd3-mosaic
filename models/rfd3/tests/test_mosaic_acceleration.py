"""Real-network checks for optional acceleration of the Mosaic sampler."""

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray
from rfd3.engine import RFD3InferenceConfig, RFD3InferenceEngine
from rfd3.model.inference_sampler import ConditionalDiffusionSampler
from rfd3.model.mosaic_acceleration import MosaicDenoiser, network_autocast
from rfd3_batch_fixtures import example, tiny_model


@pytest.mark.parametrize("d", [1, 3])
def test_padded_adapter_matches_real_single_denoiser_and_refreshes(d):
    model = tiny_model()
    ex = example(d=d)
    f, x = ex["feats"], ex["coord_atom_lvl_to_be_noised"]
    f["is_motif_atom_with_fixed_coord"][:3] = True
    adapter = MosaicDenoiser(
        model.diffusion_module, f, x, backend="padded", precision="32-true"
    )
    with torch.no_grad():
        init = model.token_initializer(f)
        for refresh in (False, True):
            if refresh:
                # Drag mutates the pair buffer and replaces the token buffer.
                f["motif_pos"][0] += 4
                changed = model.token_initializer(f)
                init["P_LL"].copy_(changed["P_LL"])
                init["Z_II"] = changed["Z_II"]
            args = dict(X_noisy_L=x, t=torch.ones(d), f=f, n_recycle=2, **init)
            expected = model.diffusion_module(**args)
            actual = adapter(**args)
            for key in ("X_L", "sequence_logits_I"):
                torch.testing.assert_close(
                    actual[key], expected[key], rtol=2e-5, atol=2e-5
                )
            if not refresh:
                before = actual["X_L"].clone()
        assert not torch.equal(before, actual["X_L"])


def c3_example():
    ex = example(counts=(2,) * 12, d=1)
    f = ex["feats"]
    rotations = [
        torch.tensor(
            [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]
        )
        for a in (0, 2 * math.pi / 3, 4 * math.pi / 3)
    ]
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
    xyz = torch.cat([monomer @ r.T for r in rotations])[None]
    fixed = torch.tensor([True] * 4 + [False] * 4).repeat(3)
    groups = torch.tensor(
        [
            [j * 8, j * 8 + 1, ((j + 1) % 3) * 8 + 2, ((j + 1) % 3) * 8 + 3]
            for j in range(3)
        ]
    )
    membership = torch.zeros(3, 24, dtype=torch.bool)
    membership.scatter_(1, groups, True)
    f.update(
        symmetry_id="C3",
        sym_transform={j: (r, torch.zeros(3)) for j, r in enumerate(rotations)},
        sym_entity_id=torch.zeros(24, dtype=torch.long),
        sym_transform_id=torch.arange(3).repeat_interleave(8),
        sym_orbit_slot=torch.arange(8).repeat(3),
        sym_orbit_slot_verified=torch.tensor(True),
        is_sym_asu=torch.arange(24) < 8,
        asym_id=torch.arange(3).repeat_interleave(4),
        is_protein=torch.ones(12, dtype=torch.bool),
        is_motif_atom_with_fixed_coord=fixed,
        is_motif_atom_with_fixed_seq=fixed.clone(),
        is_motif_token_with_fully_fixed_coord=fixed[::2].clone(),
        motif_pos=xyz[0].clone(),
        motif_constraint_group_atom_indices=groups,
        motif_constraint_group_atom_mask=torch.ones_like(groups, dtype=torch.bool),
        motif_constraint_group_membership=membership,
        motif_constraint_group_orbit_index=torch.zeros(3, dtype=torch.long),
        motif_constraint_group_orbit_transform_id=torch.arange(3),
        motif_constraint_orbit_master_group_index=torch.tensor([0]),
        motif_constraint_orbit_mobility_mode=torch.tensor([0]),
        motif_constraint_orbit_bounds=torch.zeros(1, 2),
    )
    f["ref_element"] = f["ref_element"][:8].repeat(3, 1)
    ex["coord_atom_lvl_to_be_noised"] = xyz
    return ex


@pytest.mark.parametrize(
    "backend,precision,pruned",
    [
        ("legacy", "32-true", False),
        ("legacy", "bf16-mixed", False),
        ("legacy", "bf16-mixed", True),
        ("padded", "32-true", False),
        ("padded", "bf16-mixed", False),
        ("padded", "32-true", True),
        ("padded", "bf16-mixed", True),
    ],
)
def test_real_c3_rollout_keeps_drag_and_geometry_in_fp32(backend, precision, pruned):
    model = tiny_model(bf16=precision == "bf16-mixed")
    model.mosaic_denoiser_backend = backend
    model.mosaic_network_precision = precision
    model.inference_sampler = ConditionalDiffusionSampler(
        kind="symmetry",
        num_timesteps=4,
        gamma_0=0.6,
        allow_realignment=False,
        use_classifier_free_guidance=False,
        cfg_scale=1.0,
        symmetry_execution_backend="representative_monomer"
        if pruned
        else "explicit_all_copy",
        representative_hidden_policy="decoder_dependencies"
        if pruned
        else "independent",
        symmetry_state_mode="orbit_average",
        symmetry_noise_mode="coupled",
        preserve_fixed_motif_during_symmetry=True,
        require_motif_constraint_groups=True,
        enable_hoyeung_rigid_drag=True,
        cache_static_atom_pair_bias=backend == "legacy",
    )
    ex = c3_example()
    f, xyz = ex["feats"], ex["coord_atom_lvl_to_be_noised"]
    original = copy.deepcopy(f)
    network_dtypes = []
    model.token_initializer.atom_1d_embedder_1.register_forward_hook(
        lambda m, args, out: network_dtypes.append(out.dtype)
    )
    with torch.no_grad():
        result = model({"f": f}, coord_atom_lvl_to_be_noised=xyz)
    x = result["X_L"]
    assert x.dtype == torch.float32 and torch.isfinite(x).all()
    assert result["sequence_logits_I"].dtype == torch.float32
    assert result["sequence_indices_I"].dtype == torch.int64
    # Exercise the actual structure-export boundary that failed on GPU with
    # BF16 logits under the deliberately FP32 trainer.
    from rfd3.trainer.trainer_utils import _build_atom_array_stack

    atoms = AtomArray(24)
    atoms.chain_id = np.repeat(["A", "B", "C"], 8)
    atoms.res_id = np.tile(np.repeat(np.arange(1, 5), 2), 3)
    atoms.res_name[:] = "ALA"
    atoms.atom_name = np.tile(["CA", "N"], 12)
    atoms.element = np.tile(["C", "N"], 12)
    atoms.set_annotation("b_factor", np.zeros(24, dtype=np.float32))
    atoms.set_annotation("is_protein", np.ones(24, dtype=bool))
    atoms.set_annotation(
        "is_motif_atom_with_fixed_seq", f["is_motif_atom_with_fixed_seq"].numpy()
    )
    atoms.set_annotation("token_id", f["atom_to_token_map"].numpy())
    exported = _build_atom_array_stack(
        x, atoms, result["sequence_indices_I"], result["sequence_logits_I"]
    )
    assert len(exported) == 1
    assert np.isfinite(exported[0].b_factor).all()
    np.testing.assert_allclose(exported[0].coord, x[0].numpy())
    assert network_dtypes and set(network_dtypes) == {
        torch.bfloat16 if precision == "bf16-mixed" else torch.float32
    }
    for j, (rotation, translation) in f["sym_transform"].items():
        torch.testing.assert_close(
            x[:, j * 8 : (j + 1) * 8],
            x[:, :8] @ rotation.T + translation,
            rtol=0,
            atol=1e-4,
        )
    for group in f["motif_constraint_group_atom_indices"]:
        torch.testing.assert_close(
            torch.cdist(x[:, group], x[:, group]),
            torch.cdist(xyz[:, group], xyz[:, group]),
            rtol=0,
            atol=1e-4,
        )
    diag = result["hoyeung_drag_diagnostics"]
    assert diag["updates"] == diag["conditioning_refreshes"] == 2
    assert not torch.equal(
        x[:, f["is_motif_atom_with_fixed_coord"]],
        xyz[:, f["is_motif_atom_with_fixed_coord"]],
    )
    # The sampler's moving conditioning must not leak into the next design.
    torch.testing.assert_close(f["motif_pos"], original["motif_pos"], rtol=0, atol=0)


def test_geometry_autocast_is_disabled_inside_outer_bf16():
    x = torch.randn(4, 3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with network_autocast("32-true", x.device):
            assert (x @ x.T).dtype == torch.float32


@pytest.mark.parametrize("pruned", [False, True])
def test_engine_uses_mosaic_sampler_and_reports_mixed_network_precision(
    tmp_path, monkeypatch, pruned
):
    engine = RFD3InferenceEngine(
        **RFD3InferenceConfig(
            ckpt_path=tmp_path / "test.ckpt",
            mosaic_denoiser_backend="padded",
            mosaic_network_precision="bf16-mixed",
            inference_sampler={
                "kind": "symmetry",
                "symmetry_state_mode": "orbit_average",
                "symmetry_execution_backend": "representative_monomer"
                if pruned
                else "explicit_all_copy",
                "representative_hidden_policy": "decoder_dependencies"
                if pruned
                else "independent",
            },
        )
    )
    assert engine.compile_model and engine.inference_mode == "fast"
    monkeypatch.setattr(
        engine, "_run_multi_batched", lambda _: pytest.fail("Native sampler")
    )
    monkeypatch.setattr(
        "rfd3.engine.assemble_distributed_inference_loader_from_json", lambda **_: []
    )
    engine.pipeline = None
    engine.out_dir = None
    engine.trainer = SimpleNamespace(
        state={"train_cfg": {"trainer": {"precision": "32-true"}}},
        fabric=SimpleNamespace(
            world_size=1, global_rank=0, setup_dataloaders=lambda x, **_: x
        ),
    )
    assert engine._run_multi({}) == {}
    output = dict(predicted_atom_array_stack=[None], prediction_metadata={0: {}})
    settings = engine._format_model_output(
        {"example_id": "test"}, output, execution_path="mosaic_padded"
    )[0].metadata["inference_settings"]
    assert settings["network_precision"] == "bf16-mixed"
    assert settings["trainer_precision"] == settings["geometry_precision"] == "32-true"
    assert settings["random_stream"] == "legacy_global"


@pytest.mark.parametrize(
    "option",
    [
        {"low_memory_mode": True},
        {"inference_batch_size": 2},
        {"inference_mode": "legacy"},
        {"inference_sampler": {"symmetry_execution_backend": "representative_monomer"}},
        {"inference_sampler": {"cache_static_atom_pair_bias": True}},
        {"inference_sampler": {"use_classifier_free_guidance": True}},
        {
            "inference_sampler": {
                "enable_partial_cylindrical_network_conditioning": True
            }
        },
    ],
)
def test_unsupported_padded_options_fail_before_model_load(tmp_path, option):
    option = copy.deepcopy(option)
    sampler = {
        "kind": "symmetry",
        "symmetry_state_mode": "orbit_average",
        **option.pop("inference_sampler", {}),
    }
    with pytest.raises(ValueError):
        RFD3InferenceEngine(
            **RFD3InferenceConfig(
                ckpt_path=tmp_path / "absent.ckpt",
                mosaic_denoiser_backend="padded",
                inference_sampler=sampler,
                **option,
            )
        )
