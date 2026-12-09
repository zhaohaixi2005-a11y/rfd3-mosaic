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


def test_default_check_only_and_explicit_repair_reach_sampler():
    for mode, expected in ((None, False), ("check_only", False), ("repair", True)):
        sampler = ConditionalDiffusionSampler(gamma_0=0.6, **dispatch(mode)).sampler
        assert sampler.enable_generated_peptide_geometry_repair is expected
        assert sampler.enable_generated_covalent_geometry_repair is expected
        assert sampler.enable_generated_polymer_continuity_guidance is expected
        assert sampler.preserve_fixed_motif_during_symmetry
        assert sampler.symmetry_state_mode == "orbit_average"
    with pytest.raises(ValueError):
        dispatch("skip_checks")


def test_public_sampling_plan_preserves_repair_choice():
    for mode in ("check_only", "repair"):
        design = UserDesignSpec.model_validate(
            {
                "name": "lean",
                "input": "motif.pdb",
                "symmetry": "C3",
                "sampling": {"geometry_postprocess": mode},
            }
        )
        assert compile_sampling_plan(design).diffusion.geometry_postprocess == mode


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
            prefix + "peptide_geometry_repair.repair_native_generated_peptides",
            side_effect=AssertionError("solver called"),
        ),
        patch(
            prefix + "covalent_geometry_repair.repair_native_covalent_geometry",
            side_effect=AssertionError("solver called"),
        ),
        patch(
            prefix + "predicted_output_binding.bind_predicted_output",
            return_value=(object(), {}),
        ),
        patch(
            prefix + "output_geometry_guard.audit_bound_geometry",
            return_value=failure.copy(),
        ) as audit,
    ):
        result, checks, peptide, covalent = sampler._finalize_physical_output(
            x,
            {},
            {},
            runtime,
            None,
            None,
            None,
            None,
            None,
            lambda *a, **k: None,
            48,
            torch.zeros(4, dtype=torch.bool),
            x,
        )
    torch.testing.assert_close(result, x, atol=0, rtol=0)
    assert audit.call_count == 1
    assert checks[0]["absolute_backbone_passed"] is False
    assert peptide is None and covalent is None
