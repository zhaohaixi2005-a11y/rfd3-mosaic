"""Default resolution must preserve explicit protocols and task semantics."""

import copy

import pytest

from rfd3_mosaic.experiment import SAMPLER_PRESETS
from rfd3_mosaic.experiment_worker import (
    _network_inference_arguments,
    _sampler_dispatch_overrides,
)
from rfd3_mosaic.sampling_defaults import (
    C3_DRAG_DEFAULTS,
    apply_c3_drag_defaults,
    interface_seed_symmetry,
)
from rfd3_mosaic.sampling_plan import compile_sampling_plan
from rfd3_mosaic.schema import UserDesignSpec


@pytest.mark.parametrize("value", [True, "true", "True", "on", 1])
@pytest.mark.parametrize("key", ["enable_rigid_drag", "enable_hoyeung_rigid_drag"])
def test_equivalent_public_boolean_values_select_the_same_protocol(key, value):
    raw = {
        "name": "boolean-drag",
        "input": "motif.pdb",
        "symmetry": "C3",
        "sampling": {key: value, "low_memory_mode": "false"},
    }
    before = copy.deepcopy(raw)
    design = UserDesignSpec.model_validate(raw)
    assert design.sampling.enable_rigid_drag
    assert not design.sampling.low_memory_mode
    assert raw == before
    for name, expected in C3_DRAG_DEFAULTS.items():
        assert getattr(design.sampling, name) == expected


@pytest.mark.parametrize("cache", [True, "true", 1])
def test_public_legacy_cache_boolean_preserves_the_network(cache):
    design = UserDesignSpec.model_validate(
        {
            "name": "legacy-cache",
            "input": "motif.pdb",
            "symmetry": "C3",
            "sampling": {
                "enable_rigid_drag": True,
                "cache_static_atom_pair_bias": cache,
            },
        }
    )
    assert design.sampling.cache_static_atom_pair_bias
    assert design.sampling.mosaic_denoiser_backend == "legacy"


@pytest.mark.parametrize("pruned", [False, True])
def test_public_c3_drag_default_reaches_the_worker(pruned):
    raw = {
        "name": "default-drag",
        "input": "motif.pdb",
        "symmetry": "C3",
        "sampling": {
            "enable_rigid_drag": True,
            **(
                {
                    "execution_backend": "representative_monomer",
                    "representative_hidden_policy": "decoder_dependencies",
                }
                if pruned
                else {}
            ),
        },
    }
    before = copy.deepcopy(raw)
    design = UserDesignSpec.model_validate(raw)
    settings = compile_sampling_plan(design).diffusion.model_dump()
    assert raw == before
    assert {key: settings[key] for key in C3_DRAG_DEFAULTS} == C3_DRAG_DEFAULTS
    assert _network_inference_arguments(settings) == [
        "mosaic_denoiser_backend=padded",
        "mosaic_network_precision=bf16-mixed",
    ]
    settings["sampler"] = dict(SAMPLER_PRESETS[settings["preset"]])
    runtime = _sampler_dispatch_overrides(settings, {})
    assert runtime["enable_hoyeung_rigid_drag"]
    assert runtime["drag_schedule"] == "early_stop"
    assert runtime["drag_pair_pooling"] == "full"
    assert runtime["drag_transport"] == "none"
    assert not runtime["cache_static_atom_pair_bias"]
    assert runtime["symmetry_execution_backend"] == (
        "representative_monomer" if pruned else "explicit_all_copy"
    )
    if pruned:
        assert runtime["representative_hidden_policy"] == "decoder_dependencies"
    assert (
        UserDesignSpec.model_validate(design.model_dump()).sampling == design.sampling
    )


@pytest.mark.parametrize("symmetry", ["C3", {"id": "C3"}])
def test_explicit_static_and_native_are_unchanged(symmetry):
    for raw in (
        {},
        {"enable_rigid_drag": False},
        {"preset": "official_rfd3", "enable_rigid_drag": True},
    ):
        assert apply_c3_drag_defaults(raw, symmetry=symmetry) == raw


@pytest.mark.parametrize(
    "override",
    [
        {"low_memory_mode": True},
        {"scaffold_artifact": "scaffold.json"},
        {"execution_backend": "representative_monomer"},
        {"execution_backend": "local_neighbourhood"},
    ],
)
def test_unsupported_workflows_keep_existing_defaults(override):
    raw = {"enable_rigid_drag": True, **override}
    assert apply_c3_drag_defaults(raw, symmetry="C3") == raw


@pytest.mark.parametrize("symmetry", ["C2", "C5", "D2", "D3", "T", None])
def test_unbenchmarked_symmetries_do_not_silently_adopt_c3_protocol(symmetry):
    raw = {"enable_rigid_drag": True}
    assert apply_c3_drag_defaults(raw, symmetry=symmetry) == raw


def test_explicit_historical_protocol_and_alias_survive():
    raw = {
        "enable_hoyeung_rigid_drag": True,
        "mosaic_denoiser_backend": "legacy",
        "mosaic_network_precision": "32-true",
        "drag_schedule": "constant",
        "cache_static_atom_pair_bias": True,
        "drag_pair_pooling": "affected_tokens",
        "drag_transport": "none",
    }
    assert apply_c3_drag_defaults(raw, symmetry="C3") == raw
    updated = apply_c3_drag_defaults({"enable_hoyeung_rigid_drag": True}, symmetry="C3")
    assert updated["mosaic_denoiser_backend"] == "padded"
    assert updated["drag_schedule"] == "early_stop"


def test_legacy_cache_is_not_silently_disabled():
    updated = apply_c3_drag_defaults(
        {"enable_rigid_drag": True, "cache_static_atom_pair_bias": True},
        symmetry="C3",
    )
    assert updated["cache_static_atom_pair_bias"]
    assert "mosaic_denoiser_backend" not in updated


def test_interface_seed_recognition_requires_one_matching_c3_orbit():
    raw = {
        "interface_seed": {
            "symmetry": {
                "transform_sets": {"ring": {"type": "cyclic", "order": 3}},
                "orbits": {
                    "primary": {"transform_set": "ring", "master_groups": ["seed"]}
                },
            }
        }
    }
    assert interface_seed_symmetry(raw) == "C3"
    raw["interface_seed"]["symmetry"]["orbits"]["primary"]["master_groups"].append(
        "extra"
    )
    assert interface_seed_symmetry(raw) is None


def test_random_pose_preparation_writes_the_selected_defaults(tmp_path):
    from pathlib import Path

    import yaml

    from rfd3_mosaic.hoyeung_initialization import prepare_hoyeung_poses
    from rfd3_mosaic.onboarding import copy_example
    from rfd3_mosaic.schema import load_user_design

    source = copy_example("random-cn", tmp_path / "start.yaml", overwrite=False)
    report = prepare_hoyeung_poses(source, tmp_path / "poses", count=1, seed=0)
    task = Path(report["attempts"][0]["task"])
    raw = yaml.safe_load(task.read_text())
    design = load_user_design(task)
    assert design.sampling.enable_rigid_drag
    for name, value in C3_DRAG_DEFAULTS.items():
        assert raw["sampling"][name] == getattr(design.sampling, name) == value


def test_direct_default_example_is_copyable(tmp_path):
    from rfd3_mosaic.onboarding import copy_example
    from rfd3_mosaic.schema import load_user_design

    path = copy_example("default-c3-drag", tmp_path / "design.yaml", overwrite=False)
    design = load_user_design(path)
    assert design.sampling.enable_rigid_drag
    for name, value in C3_DRAG_DEFAULTS.items():
        assert getattr(design.sampling, name) == value


@pytest.mark.parametrize("pruned", [False, True])
@pytest.mark.parametrize("low_memory", [False, True])
def test_saved_drag_task_can_switch_to_documented_static_configuration(
    tmp_path, pruned, low_memory
):
    from rfd3_mosaic.onboarding import copy_example
    from rfd3_mosaic.schema import load_user_design

    path = copy_example("default-c3-drag", tmp_path / "design.yaml", overwrite=False)
    payload = load_user_design(path).model_dump()
    payload["sampling"].update(
        enable_rigid_drag=False,
        drag_schedule="constant",
        drag_pair_pooling="full",
        drag_transport="none",
        low_memory_mode=low_memory,
    )
    if pruned:
        payload["sampling"].update(
            execution_backend="representative_monomer",
            representative_hidden_policy="decoder_dependencies",
        )
    if low_memory:
        payload["sampling"].update(
            mosaic_denoiser_backend="legacy",
            mosaic_network_precision="32-true",
        )

    design = UserDesignSpec.model_validate(payload)
    settings = compile_sampling_plan(design).diffusion.model_dump()
    settings["sampler"] = dict(SAMPLER_PRESETS[settings["preset"]])
    runtime = _sampler_dispatch_overrides(settings, {})

    assert not runtime.get("enable_hoyeung_rigid_drag", False)
    assert runtime["drag_schedule"] == "constant"
    assert _network_inference_arguments(settings) == [
        f"mosaic_denoiser_backend={'legacy' if low_memory else 'padded'}",
        f"mosaic_network_precision={'32-true' if low_memory else 'bf16-mixed'}",
    ]
