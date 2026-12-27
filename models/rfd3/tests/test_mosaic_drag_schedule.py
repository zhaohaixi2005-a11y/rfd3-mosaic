"""Schedule ablations keep noise, constraints and conditioning lifecycle intact."""

import copy

import pytest
import torch
from pydantic import ValidationError
from rfd3.inference.symmetry.drag_schedule import rigid_drag_scales
from rfd3.model.inference_sampler import ConditionalDiffusionSampler
from rfd3.model.mosaic_acceleration import MosaicDenoiser
from rfd3_batch_fixtures import tiny_model
from test_mosaic_acceleration import c3_example

from rfd3_mosaic.experiment import SAMPLER_PRESETS
from rfd3_mosaic.experiment_worker import _sampler_dispatch_overrides
from rfd3_mosaic.sampling_plan import compile_sampling_plan
from rfd3_mosaic.schema import UserDesignSpec


def test_fifty_level_schedule_budget_and_cutoffs():
    full = rigid_drag_scales("constant", denoising_steps=49)
    early = rigid_drag_scales("early_stop", denoising_steps=49)
    decay = rigid_drag_scales("linear_decay", denoising_steps=49)
    assert full == [0.0] + [1.0] * 48
    assert early == [0.0] + [1.0] * 24 + [0.0] * 24
    assert decay[0] == decay[-1] == 0 and decay[1] == 1
    assert all(a >= b for a, b in zip(decay[1:], decay[2:]))
    assert sum(early) == pytest.approx(sum(decay)) == 24
    assert sum(full) * 0.5 == 24


@pytest.mark.parametrize("steps", [1, 2, 3, 4, 48, 49])
@pytest.mark.parametrize("schedule", ["constant", "early_stop", "linear_decay"])
def test_schedule_edges_are_finite_and_do_not_move_before_first_prediction(
    steps, schedule
):
    scales = rigid_drag_scales(schedule, denoising_steps=steps)
    assert len(scales) == steps and scales[0] == 0
    assert all(0 <= value <= 1 for value in scales)
    if steps == 2:
        assert scales == [0, 1]


@pytest.mark.parametrize("schedule,steps", [("typo", 49), ("constant", 0)])
def test_bad_schedule_fails(schedule, steps):
    with pytest.raises(ValueError):
        rigid_drag_scales(schedule, denoising_steps=steps)


@pytest.mark.parametrize(
    "backend,precision",
    [("legacy", "32-true"), ("legacy", "bf16-mixed"), ("padded", "bf16-mixed")],
)
def test_real_rollout_matches_initial_noise_and_refreshes_only_active_steps(
    backend, precision, monkeypatch
):
    model = tiny_model(bf16=precision == "bf16-mixed")
    model.mosaic_denoiser_backend = backend
    model.mosaic_network_precision = precision
    ex = c3_example()
    f, reference = ex["feats"], ex["coord_atom_lvl_to_be_noised"]
    original = copy.deepcopy(f)
    observed = []
    denoise = MosaicDenoiser.__call__

    def observe(self, **kwargs):
        observed.append((kwargs["f"]["motif_pos"].clone(), kwargs["X_noisy_L"].clone()))
        return denoise(self, **kwargs)

    monkeypatch.setattr(MosaicDenoiser, "__call__", observe)
    initial_states, rng_states = [], []
    for schedule, enabled in (
        ("constant", True),
        ("early_stop", True),
        ("linear_decay", True),
        ("constant", False),
    ):
        model.inference_sampler = ConditionalDiffusionSampler(
            kind="symmetry",
            num_timesteps=8,
            gamma_0=0.6,
            allow_realignment=False,
            use_classifier_free_guidance=False,
            symmetry_state_mode="orbit_average",
            symmetry_noise_mode="coupled",
            preserve_fixed_motif_during_symmetry=True,
            require_motif_constraint_groups=True,
            enable_hoyeung_rigid_drag=enabled,
            drag_schedule=schedule,
            cache_static_atom_pair_bias=backend == "legacy",
        )
        observed.clear()
        torch.manual_seed(841)
        with torch.no_grad():
            result = model(
                {"f": f, "capture_trajectories": False},
                coord_atom_lvl_to_be_noised=reference.clone(),
            )
        initial_states.append(observed[0][1])
        rng_states.append(torch.random.get_rng_state())
        assert len(observed) == 7
        scales = rigid_drag_scales(schedule, denoising_steps=7)
        expected_updates = sum(value > 0 for value in scales) if enabled else 0
        changes = sum(
            not torch.equal(a[0], b[0]) for a, b in zip(observed, observed[1:])
        )
        assert changes == expected_updates
        if enabled:
            diag = result["hoyeung_drag_diagnostics"]
            assert diag["updates"] == diag["conditioning_refreshes"] == expected_updates
            assert diag["incremental_refreshes"] == expected_updates
            assert diag["schedule"]["scheduled_updates"] == expected_updates
            assert [row["motion_scale"] for row in diag["steps"]] == [
                s for s in scales if s > 0
            ]
        else:
            assert "hoyeung_drag_diagnostics" not in result
        x = result["X_L"]
        fixed = f["is_motif_atom_with_fixed_coord"]
        torch.testing.assert_close(
            x[0, fixed], observed[-1][0][fixed], rtol=0, atol=1e-4
        )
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
                torch.cdist(reference[:, group], reference[:, group]),
                rtol=0,
                atol=1e-4,
            )
        torch.testing.assert_close(
            f["motif_pos"], original["motif_pos"], rtol=0, atol=0
        )
    for first, rng in zip(initial_states[1:], rng_states[1:]):
        torch.testing.assert_close(first, initial_states[0], rtol=0, atol=0)
        assert torch.equal(rng, rng_states[0])


@pytest.mark.parametrize("schedule", ["constant", "early_stop", "linear_decay"])
def test_schedule_survives_public_plan_and_worker_dispatch(schedule):
    payload = {
        "name": "schedule-test",
        "input": "motif.pdb",
        "symmetry": "C3",
        "sampling": {"enable_rigid_drag": True, "drag_schedule": schedule},
    }
    design = UserDesignSpec.model_validate(payload)
    plan = compile_sampling_plan(design)
    settings = plan.diffusion.model_dump()
    settings["sampler"] = dict(SAMPLER_PRESETS["exact_mosaic"])
    overrides = _sampler_dispatch_overrides(settings, {})
    assert overrides["drag_schedule"] == schedule
    assert (
        ConditionalDiffusionSampler(
            gamma_0=0.6, use_classifier_free_guidance=False, **overrides
        ).sampler.drag_schedule
        == schedule
    )
    if schedule != "constant":
        payload["sampling"]["enable_rigid_drag"] = False
        with pytest.raises(ValidationError, match="requires enable_rigid_drag"):
            UserDesignSpec.model_validate(payload)
