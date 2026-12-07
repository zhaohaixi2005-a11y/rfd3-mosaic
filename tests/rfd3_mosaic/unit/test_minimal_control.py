import copy
import json
from pathlib import Path

import hydra
import pytest
from omegaconf import OmegaConf
from rfd3.model.inference_sampler import ConditionalDiffusionSampler

from rfd3_mosaic.experiment import SAMPLER_PRESETS
from rfd3_mosaic.experiment_worker import (
    _sampler_dispatch_overrides,
    _sampler_inference_arguments,
)
from rfd3_mosaic.minimal_control import MINIMAL_SAMPLER
from rfd3_mosaic.schema.design import UserSamplingSpec

ROOT = Path(__file__).resolve().parents[3]


def settings():
    return {
        "preset": "exact_minimal",
        "sampler": dict(SAMPLER_PRESETS["exact_minimal"]),
        "execution_backend": "explicit_all_copy",
        "neighbour_radius": 1,
        "timesteps": 50,
    }


def example():
    return {
        "symmetry": {"id": "C3"},
        "extra": {
            "motif_constraint_groups": [{"group_id": "a"}],
            "motif_constraint_orbits": [{"mobility_mode": "fixed"}],
            "generated_polymer_continuity_guidance": {"enabled": True},
            "generated_cross_chain_topology_guidance": {"enabled": True},
            "resolved_design_preferences": {
                "packing": "balanced",
                "cavity": "auto",
                "diversity": "medium",
                "interface_area": "auto",
                "component_motion": "locked",
                "mobility_subspace": "bounded_se3",
                "initial_radius_scale": 1.0,
                "diversity_plan": {"global_pose_samples": 1},
                "sampler_overrides": {
                    "scaffold_core_intra_chain_weight": 1.0,
                    "enable_assembly_robust_capture": True,
                },
            },
        },
    }


def test_final_policy_wins_without_mutating_compiler_or_existing_presets():
    inp = example()
    original = copy.deepcopy(inp)
    result = _sampler_dispatch_overrides(settings(), inp)
    assert all(result[k] == v for k, v in MINIMAL_SAMPLER.items())
    assert inp == original
    old = settings()
    old.update(preset="exact_mosaic", sampler=SAMPLER_PRESETS["exact_mosaic"])
    baseline = _sampler_dispatch_overrides(old, inp)
    assert baseline["scaffold_core_intra_chain_weight"] == 1.0
    assert baseline["enable_generated_polymer_continuity_guidance"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda e: e["symmetry"].update(id="C4"),
        lambda e: e["extra"]["motif_constraint_orbits"][0].update(
            mobility_mode="orbit_rigid", mobility_proposal="denoiser_fit"
        ),
        lambda e: e["extra"].update(cylindrical_constraints=[{}]),
        lambda e: e["extra"].update(mosaic_scaffold_contract={"schema_version": 2}),
        lambda e: e["extra"].update(
            assembly_interface_relations=[
                {"satisfaction_stage": "output", "required": True}
            ]
        ),
    ],
)
def test_unsupported_tasks_fail_before_inference(mutation):
    e = example()
    mutation(e)
    with pytest.raises(ValueError):
        _sampler_dispatch_overrides(settings(), e)


def test_mixed_batch_cannot_hide_unsupported_second_input(tmp_path):
    a = example()
    b = example()
    b["symmetry"]["id"] = "D3"
    path = tmp_path / "batch.json"
    path.write_text(json.dumps({"a": a, "b": b}))
    with pytest.raises(ValueError, match="C3"):
        _sampler_dispatch_overrides(settings(), path)


@pytest.mark.parametrize("repair", [False, True])
def test_preflight_native_command_and_repair_switch_agree(tmp_path, repair):
    sampling = settings()
    sampling.update(final_geometry_repair=repair, control_diagnostics=True)
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"probe": example()}))
    desired = _sampler_dispatch_overrides(sampling, path)
    with hydra.initialize_config_dir(
        config_dir=str(ROOT / "models/rfd3/configs"), version_base="1.3"
    ):
        native = hydra.compose(
            config_name="inference",
            overrides=_sampler_inference_arguments(sampling, path),
        )
    actual = ConditionalDiffusionSampler(
        **OmegaConf.to_container(native.inference_sampler, resolve=True)
    ).sampler
    for key, value in desired.items():
        if key != "kind":
            assert getattr(actual, key) == value
    assert actual.enable_generated_covalent_geometry_repair is repair
    assert actual.save_pre_repair_coordinates is repair


def test_public_schema_and_native_constructor_fail_closed():
    assert UserSamplingSpec(preset="exact_minimal").preset == "exact_minimal"
    with pytest.raises(ValueError):
        UserSamplingSpec(final_geometry_repair=True)
    overrides = {
        **MINIMAL_SAMPLER,
        "enable_graph_interface_guidance": True,
        "gamma_0": 0.6,
    }
    with pytest.raises(ValueError, match="final sampler conflicts"):
        ConditionalDiffusionSampler(**overrides)
