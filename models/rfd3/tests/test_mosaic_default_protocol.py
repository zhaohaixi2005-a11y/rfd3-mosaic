"""A resolved default must execute the GPU-tested early-stop configuration."""

import copy

import torch
from rfd3.model.inference_sampler import ConditionalDiffusionSampler
from rfd3_batch_fixtures import tiny_model
from test_mosaic_acceleration import c3_example

from rfd3_mosaic.experiment import SAMPLER_PRESETS
from rfd3_mosaic.experiment_worker import _sampler_dispatch_overrides
from rfd3_mosaic.sampling_defaults import C3_DRAG_DEFAULTS
from rfd3_mosaic.sampling_plan import compile_sampling_plan
from rfd3_mosaic.schema import UserDesignSpec


def test_default_and_explicit_early_stop_have_identical_real_rollouts():
    base = {"name": "default-protocol", "input": "motif.pdb", "symmetry": "C3"}
    model = tiny_model(bf16=True)
    example = c3_example()
    outputs = []
    for options in (
        {"enable_rigid_drag": True},
        {"enable_rigid_drag": True, **C3_DRAG_DEFAULTS},
    ):
        design = UserDesignSpec.model_validate({**base, "sampling": options})
        plan = compile_sampling_plan(design).diffusion.model_dump()
        plan["sampler"] = dict(SAMPLER_PRESETS[plan["preset"]])
        model.mosaic_denoiser_backend = plan["mosaic_denoiser_backend"]
        model.mosaic_network_precision = plan["mosaic_network_precision"]
        model.inference_sampler = ConditionalDiffusionSampler(
            gamma_0=0.6,
            use_classifier_free_guidance=False,
            **_sampler_dispatch_overrides(plan, {}),
        )
        torch.manual_seed(6100724)
        with torch.no_grad():
            result = model(
                {"f": copy.deepcopy(example["feats"]), "capture_trajectories": False},
                coord_atom_lvl_to_be_noised=example[
                    "coord_atom_lvl_to_be_noised"
                ].clone(),
                n_recycle=2,
            )
        assert result["X_L"].dtype == torch.float32
        diag = result["hoyeung_drag_diagnostics"]
        assert diag["updates"] == diag["conditioning_refreshes"] == 24
        assert diag["schedule"]["last_active_step"] == 24
        assert diag["pair_pooling"]["mode"] == "full"
        assert diag["transport"] == "none"
        assert result["X_noisy_L_traj"] == []
        outputs.append(result)
    for key in ("X_L", "sequence_logits_I", "sequence_indices_I"):
        assert torch.equal(outputs[0][key], outputs[1][key])
