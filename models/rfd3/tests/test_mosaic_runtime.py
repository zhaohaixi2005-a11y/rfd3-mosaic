"""Runtime optimizations must preserve sampling and its public audit outputs."""

import copy
from types import SimpleNamespace

import pytest
import torch
from rfd3.engine import RFD3InferenceEngine
from rfd3.inference.symmetry.symmetry_utils import build_symmetry_orbit_layout
from rfd3.model.inference_sampler import (
    ConditionalDiffusionSampler,
    SampleDiffusionWithMotif,
    SampleDiffusionWithSymmetry,
)
from rfd3.model.layers.drag_refresh import DnDragRefresh
from rfd3.model.layers.representative_attention import StaticAtomPairBiasCache
from rfd3.model.mosaic_acceleration import network_autocast
from rfd3.trainer.rfd3 import AADesignTrainer
from rfd3_batch_fixtures import example, tiny_model
from test_mosaic_acceleration import c3_example


@pytest.mark.parametrize(
    "kind,backend,precision,pruned,pool_mode",
    [
        ("motif", "legacy", "32-true", False, "full"),
        ("symmetry", "legacy", "32-true", False, "full"),
        ("symmetry", "legacy", "bf16-mixed", False, "full"),
        ("symmetry", "legacy", "bf16-mixed", True, "full"),
        ("symmetry", "padded", "bf16-mixed", False, "full"),
        ("symmetry", "legacy", "32-true", False, "affected_tokens"),
        ("symmetry", "legacy", "bf16-mixed", False, "affected_tokens"),
        ("symmetry", "legacy", "bf16-mixed", True, "affected_tokens"),
        ("symmetry", "padded", "bf16-mixed", False, "affected_tokens"),
    ],
)
def test_trajectory_capture_does_not_change_sampling(
    kind, backend, precision, pruned, pool_mode
):
    model = tiny_model(bf16=precision == "bf16-mixed")
    model.mosaic_denoiser_backend = backend
    model.mosaic_network_precision = precision
    if kind == "symmetry":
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
            drag_pair_pooling=pool_mode,
            cache_static_atom_pair_bias=backend == "legacy",
        )
    ex = c3_example() if kind == "symmetry" else example()
    outputs = []
    for capture in (True, False):
        torch.manual_seed(71)
        with torch.no_grad():
            outputs.append(
                model(
                    {"f": copy.deepcopy(ex["feats"]), "capture_trajectories": capture},
                    coord_atom_lvl_to_be_noised=ex[
                        "coord_atom_lvl_to_be_noised"
                    ].clone(),
                )
            )
    recorded, lean = outputs
    for key in ("X_L", "sequence_logits_I", "sequence_indices_I"):
        torch.testing.assert_close(lean[key], recorded[key], rtol=0, atol=0)
    for key in (
        "X_noisy_L_traj",
        "X_denoised_L_traj",
        "t_hats",
        "sequence_entropy_traj",
    ):
        assert len(recorded[key]) == 3
        assert lean[key] == []
    assert all(x.device.type == "cpu" for x in recorded["sequence_entropy_traj"])
    if kind == "symmetry":
        for out in outputs:
            assert out["hoyeung_drag_diagnostics"]["updates"] == 2
            assert out["hoyeung_drag_diagnostics"]["conditioning_refreshes"] == 2
            assert "constraint_runtime_diagnostics" in out
            assert "final_output_geometry_diagnostics" in out
            assert out["hoyeung_drag_diagnostics"]["pair_pooling"]["mode"] == pool_mode


@pytest.mark.parametrize("capture", [False, True])
def test_engine_passes_capture_through_trainer_without_mutating_input(capture):
    ex = example()
    ex.update(
        noise=torch.zeros_like(ex["coord_atom_lvl_to_be_noised"]), t=torch.ones(1)
    )
    trainer = SimpleNamespace(
        association_scheme="all_atoms",
        allow_sequence_outputs=True,
        read_sequence_from_sequence_head=True,
        fabric=SimpleNamespace(to_device=lambda batch: batch),
    )
    trainer.validation_step = (
        lambda batch, **kwargs: AADesignTrainer._assemble_network_inputs(trainer, batch)
    )
    engine = SimpleNamespace(
        trainer=trainer,
        dump_trajectories=capture,
        _format_model_output=lambda batch, out, **kwargs: out,
    )
    out = RFD3InferenceEngine._model_forward(engine, ex)
    assert out["capture_trajectories"] is capture
    assert "capture_trajectories" not in ex
    assert "capture_trajectories" not in out["f"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cutoff,expected_calls", [(5.0, 3), (2.0, 4)])
def test_legacy_schedule_keeps_strict_thresholds(device, cutoff, expected_calls):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    ex = example(d=1)
    x = ex["coord_atom_lvl_to_be_noised"].to(device)
    f = {key: value.to(device) for key, value in ex["feats"].items()}
    sampler = SampleDiffusionWithMotif(
        num_timesteps=4,
        allow_realignment=False,
        gamma_min=2.0,
        cfg_t_max=cutoff,
        use_classifier_free_guidance=True,
        cfg_scale=2.0,
    )
    sampler._construct_inference_noise_schedule = lambda **kwargs: torch.tensor(
        [10.0, 5.0, 2.0, 0.0], device=device
    )
    times = []

    def denoise(X_noisy_L, t, **kwargs):
        times.append(t.clone())
        return {"X_L": X_noisy_L / 2}

    with torch.no_grad():
        sampler.sample_diffusion_like_af3(
            f=f,
            f_ref=f,
            diffusion_module=denoise,
            diffusion_batch_size=1,
            coord_atom_lvl_to_be_noised=x,
            initializer_outputs={},
            ref_initializer_outputs={},
            capture_trajectories=False,
        )
    expected = [10 * (1 + sampler.gamma_0), 5.0, 2.0]
    if expected_calls == 4:
        expected.insert(1, expected[0])
    assert len(times) == expected_calls
    for actual, value in zip(times, expected):
        torch.testing.assert_close(
            actual, torch.full_like(actual, value), rtol=0, atol=0
        )


@pytest.mark.parametrize("failure", ["nan", "inf", "residual", "limit"])
def test_consolidated_orbit_check_keeps_all_failure_gates(failure, monkeypatch):
    ex = c3_example()
    f, x = ex["feats"], ex["coord_atom_lvl_to_be_noised"]
    sampler = SampleDiffusionWithSymmetry(
        gamma_0=0.6,
        symmetry_state_mode="orbit_average",
        symmetry_noise_mode="coupled",
    )
    sampler._exact_symmetry_orbit_layout = build_symmetry_orbit_layout(f, like=x)
    if failure in ("nan", "inf"):
        x[0, 0, 0] = float(failure)
        message = "contains NaN or Inf"
    elif failure == "residual":
        monkeypatch.setattr(
            "rfd3.model.inference_sampler.symmetry_orbit_residual",
            lambda *args, **kwargs: (torch.tensor([float("nan")]), torch.zeros(1)),
        )
        message = "non-finite symmetry residual"
    else:
        x[0, 0, 0] += 0.1
        message = "left the runtime symmetry orbit"
    with pytest.raises(ValueError, match=message):
        sampler._assert_symmetry_orbit_closed(x, f, label="test state")


@pytest.mark.parametrize("precision", ["32-true", "bf16-mixed"])
@pytest.mark.parametrize("fixed_atoms", [[], [0, 3, 7, 8], list(range(12))])
@pytest.mark.parametrize("cached_bias", [False, True])
def test_compact_pool_matches_fresh_dense_after_repeated_partial_token_moves(
    precision, fixed_atoms, cached_bias
):
    model = tiny_model(bf16=precision == "bf16-mixed")
    f = example(counts=(2, 3, 1, 4, 2), d=1)["feats"]
    fixed = f["is_motif_atom_with_fixed_coord"]
    fixed[:] = False
    fixed[fixed_atoms] = True
    updater = DnDragRefresh(model.token_initializer, pool_mode="affected_tokens")
    bias = torch.nn.Module()
    bias.to_b = torch.nn.Linear(4, 2, bias=False)
    bias.eval()
    with torch.no_grad(), network_autocast(precision, torch.device("cpu")):
        initial = updater(f)
        if cached_bias:
            updater.pair_bias_cache = StaticAtomPairBiasCache()
            updater.pair_bias_cache.project(bias, initial["P_LL"])
        untouched = torch.ones(initial["Z_II"].shape[:2], dtype=torch.bool)
        untouched[updater.tokens[:, None], updater.tokens] = False
        original_z = initial["Z_II"].clone()
        for move in range(4):
            f["motif_pos"][fixed] += torch.randn(len(fixed_atoms), 3)
            actual = updater(f)
            expected = model.token_initializer(f)
            for key in ("P_LL", "Z_II", "C_L", "S_I"):
                tolerance = 2e-2 if precision == "bf16-mixed" else 2e-5
                torch.testing.assert_close(
                    actual[key], expected[key], rtol=tolerance, atol=tolerance
                )
            torch.testing.assert_close(
                actual["Z_II"][untouched], original_z[untouched], rtol=0, atol=0
            )
            if cached_bias:
                torch.testing.assert_close(
                    updater.pair_bias_cache.project(bias, actual["P_LL"]),
                    bias.to_b(expected["P_LL"]),
                    rtol=tolerance,
                    atol=tolerance,
                )
            assert updater.refreshes == move + 1
        if fixed_atoms and len(fixed_atoms) < 12:
            assert len(fixed_atoms) < updater.atoms.numel() < 12
