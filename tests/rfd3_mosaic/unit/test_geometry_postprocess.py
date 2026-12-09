from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from rfd3.model.inference_sampler import ConditionalDiffusionSampler

from rfd3_mosaic.experiment import SAMPLER_PRESETS
from rfd3_mosaic.experiment_worker import _sampler_dispatch_overrides
from rfd3_mosaic.sampling_plan import compile_sampling_plan
from rfd3_mosaic.schema import UserDesignSpec


def dispatch(mode=None):
    sampling = {
        "sampler": SAMPLER_PRESETS["exact_mosaic"],
        "execution_backend": "representative_monomer",
        "timesteps": 50,
    }
    if mode is not None:
        sampling["geometry_postprocess"] = mode
    return _sampler_dispatch_overrides(
        sampling,
        {"extra": {"generated_polymer_continuity_guidance": {"enabled": True}}},
    )


@pytest.mark.parametrize("backend", ["explicit_all_copy", "representative_monomer"])
def test_check_only_defaults_for_both_backends(backend):
    for mode in (None, "check_only"):
        options = dispatch(mode)
        options["symmetry_execution_backend"] = backend
        if backend == "representative_monomer":
            options["representative_hidden_policy"] = "decoder_dependencies"
        sampler = ConditionalDiffusionSampler(gamma_0=0.6, **options).sampler
        assert not sampler.enable_generated_peptide_geometry_repair
        assert not sampler.enable_generated_covalent_geometry_repair
        assert not sampler.enable_generated_polymer_continuity_guidance
        assert sampler.preserve_fixed_motif_during_symmetry
        assert sampler.symmetry_state_mode == "orbit_average"
    for mode in ("repair", "skip_checks"):
        with pytest.raises(ValueError, match="removed"):
            dispatch(mode)


@pytest.mark.parametrize(
    "flag",
    [
        "enable_generated_polymer_continuity_guidance",
        "enable_generated_peptide_geometry_repair",
        "enable_generated_covalent_geometry_repair",
        "enable_final_covalent_graph_refinement",
    ],
)
def test_archived_solver_flags_are_rejected_at_low_level(flag):
    from rfd3.model.inference_sampler import (
        SampleDiffusionConfig,
        SampleDiffusionWithSymmetry,
    )

    with pytest.raises(ValueError, match="removed"):
        SampleDiffusionConfig(**{flag: True})
    with pytest.raises(ValueError, match="removed"):
        SampleDiffusionWithSymmetry(gamma_0=0.6, **{flag: True})
    options = dispatch()
    options[flag] = True
    with pytest.raises(ValueError, match="removed"):
        ConditionalDiffusionSampler(gamma_0=0.6, **options)
    with pytest.raises(ValueError, match="removed"):
        ConditionalDiffusionSampler(kind="default", **{flag: True})


def test_public_sampling_plan_rejects_archived_repair():
    spec = {"name": "lean", "input": "motif.pdb", "symmetry": "C3"}
    design = UserDesignSpec.model_validate(spec)
    assert compile_sampling_plan(design).diffusion.geometry_postprocess == "check_only"
    with pytest.raises(ValueError):
        UserDesignSpec.model_validate(
            {**spec, "sampling": {"geometry_postprocess": "repair"}}
        )


def test_check_only_never_calls_solvers_but_reports_failed_geometry():
    sampler = ConditionalDiffusionSampler(gamma_0=0.6, **dispatch()).sampler
    x = torch.randn(1, 4, 3)
    runtime = SimpleNamespace(finalize=lambda value: value)
    failure = {
        "identity_bound": True,
        "accepted": False,
        "absolute_backbone_passed": False,
        "absolute_sidechain_geometry_passed": False,
    }
    prefix = "rfd3.inference.symmetry."
    with (
        patch(
            prefix + "predicted_output_binding.bind_predicted_output",
            return_value=(object(), {}),
        ),
        patch(
            prefix + "output_geometry_guard.audit_bound_geometry",
            return_value=failure.copy(),
        ) as audit,
    ):
        result, checks = sampler._finalize_physical_output(
            x,
            {},
            {},
            runtime,
            lambda *a, **k: None,
            48,
            torch.zeros(4, dtype=torch.bool),
            x,
        )
    torch.testing.assert_close(result, x, atol=0, rtol=0)
    assert audit.call_count == 1
    assert checks[0]["absolute_backbone_passed"] is False
