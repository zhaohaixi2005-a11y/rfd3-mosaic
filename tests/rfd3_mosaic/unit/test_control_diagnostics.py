import json

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray
from rfd3.inference.symmetry.control_diagnostics import (
    ControlDiagnostics,
    topology_metrics,
)


def features(n):
    return {
        "atom_to_token_map": torch.arange(n),
        "asym_id": torch.zeros(n, dtype=torch.long),
        "residue_index": torch.arange(n),
        "is_protein": torch.ones(n, dtype=torch.bool),
        "is_motif_atom_with_fixed_coord": torch.zeros(n, dtype=torch.bool),
        "ref_atom_name_chars": torch.tensor([[ord(c) - 32 for c in "CA  "]] * n),
    }


def test_known_helix_metrics_and_collision_counts():
    angles = np.linspace(0, 2 * np.pi, 9)
    xyz = np.stack(
        [5 * np.cos(angles), 5 * np.sin(angles), np.linspace(0, 10, 9)], axis=1
    )
    m = topology_metrics(
        xyz,
        chains=np.zeros(9, int),
        positions=np.arange(9),
        ca_mask=np.ones(9, bool),
        generated=np.ones(9, bool),
        axis=np.array([0, 0, 1]),
        center=np.zeros(3),
    )
    assert m["minimum_CA_axis_distance_A"] == pytest.approx(5)
    assert m["angular_winding"][0]["net_turns"] == pytest.approx(1)
    assert m["inter_chain_retained_atom_pairs_lt2A"] == 0
    m = topology_metrics(
        np.array([[2.0, 0, 0], [2.5, 0, 0]]),
        chains=np.array([0, 1]),
        positions=np.zeros(2),
        ca_mask=np.ones(2, bool),
        generated=np.ones(2, bool),
        axis=np.array([0, 0, 1]),
        center=np.zeros(3),
    )
    assert m["inter_chain_retained_atom_pairs_lt2A"] == 1


def test_observation_is_immutable_rng_neutral_and_bounded():
    x = torch.arange(18, dtype=torch.float32).reshape(1, 6, 3)
    before = x.clone()
    rng = torch.random.get_rng_state().clone()
    trace = ControlDiagnostics(features(6), max_frames=2)
    trace.record("raw", x, 0)
    x.add_(1)
    trace.record("projected", x, 0)
    trace.record("skipped", x, 1)
    report = trace.diagnostics()
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.equal(x, before + 1)
    assert report["rows"][1]["displacement_rms_A"] == pytest.approx(np.sqrt(3))
    assert report["skipped_frames"] == 1 and report["calls"]["raw"] == 1
    assert report["rows"][0]["minimum_CA_axis_distance_A"] == pytest.approx(1)


def test_collision_distance_boundary_is_strict():
    metrics = topology_metrics(
        np.array([[2.0, 0, 0], [4.0, 0, 0]]),
        chains=np.array([0, 1]),
        positions=np.zeros(2),
        ca_mask=np.ones(2, bool),
        generated=np.ones(2, bool),
        axis=np.array([0, 0, 1]),
        center=np.zeros(3),
    )
    assert metrics["inter_chain_retained_atom_pairs_lt2A"] == 0


def test_result_metadata_keeps_only_its_own_geometry_rows():
    from rfd3.trainer.rfd3 import _copy_sampler_diagnostics

    trace = {
        "rows": [{"batch": 0, "finite": True}, {"batch": 1, "finite": False}],
        "calls": {"raw_denoiser_prediction": 1},
    }
    metadata = {0: {}, 1: {}}
    _copy_sampler_diagnostics({"control_diagnostics": trace}, metadata)
    assert metadata[0]["control_diagnostics"]["rows"] == [trace["rows"][0]]
    assert metadata[1]["control_diagnostics"]["rows"] == [trace["rows"][1]]
    assert len(trace["rows"]) == 2
    assert (
        metadata[1]["control_diagnostics"]["timing_and_call_count_scope"]
        == "shared_diffusion_batch"
    )


def test_raw_and_repaired_export_remain_distinct(tmp_path, monkeypatch):
    from rfd3.engine import RFD3Output

    a = AtomArray(4)
    a.coord = np.arange(12, dtype=np.float32).reshape(4, 3)
    a.atom_name = ["N", "CA", "C", "O"]
    a.res_name = ["ALA"] * 4
    a.chain_id = ["A"] * 4
    a.res_id = [1] * 4
    a.element = ["N", "C", "C", "O"]
    saved = {}

    def capture(array, path, **kwargs):
        saved[str(path)] = array.coord.copy()

    monkeypatch.setattr("rfd3.engine.to_cif_file", capture)
    raw = a.coord + 2
    output = RFD3Output(
        a,
        {
            "raw_coordinates_before_repair": raw.tolist(),
            "raw_export_geometry_diagnostics": {"accepted": False},
        },
        "probe_model_0",
    )
    output.dump(tmp_path, verbose=False)
    np.testing.assert_array_equal(saved[str(tmp_path / "probe_model_0")], a.coord)
    np.testing.assert_array_equal(saved[str(tmp_path / "probe_model_0_raw")], raw)
    metadata = json.loads((tmp_path / "probe_model_0.json").read_text())
    assert metadata["raw_structure_file"] == "probe_model_0_raw.cif.gz"
    assert "raw_coordinates_before_repair" not in metadata
    assert "raw_coordinates_before_repair" in output.metadata


def test_actual_sampler_trace_preserves_coordinates_rng_and_exact_constraints():
    from rfd3.inference.symmetry.symmetry_utils import apply_symmetry_to_xyz_atomwise
    from rfd3.model.inference_sampler import ConditionalDiffusionSampler
    from test_symmetry_motif_finalization import (
        SymmetryMotifFinalizationTestCase,
        _AsymmetricFakeDiffusion,
    )

    from rfd3_mosaic.minimal_control import MINIMAL_SAMPLER

    f = SymmetryMotifFinalizationTestCase._c3_features()
    x = apply_symmetry_to_xyz_atomwise(
        torch.tensor([[[5.0, 0, 0], [7.0, 1, 0.5]]]).repeat(1, 3, 1),
        f,
        partial_diffusion=True,
    )
    fixed = torch.tensor([True, False] * 3)
    f.update(features(6))
    f.update(
        asym_id=torch.arange(3).repeat_interleave(2),
        residue_index=torch.tensor([0, 1] * 3),
        is_motif_atom_with_fixed_coord=fixed,
        motif_constraint_group_membership=fixed[None],
        ref_element=torch.zeros(6, dtype=torch.long),
    )
    results = []
    rng = []
    for trace in (False, True):
        sampler = ConditionalDiffusionSampler(
            **{
                **MINIMAL_SAMPLER,
                "gamma_0": 0.6,
                "num_timesteps": 3,
                "enable_control_diagnostics": trace,
                "save_pre_repair_coordinates": True,
            }
        ).sampler
        torch.manual_seed(819)
        with torch.no_grad():
            result = sampler.sample_diffusion_like_af3(
                f=f,
                diffusion_module=_AsymmetricFakeDiffusion(),
                diffusion_batch_size=1,
                coord_atom_lvl_to_be_noised=x,
                initializer_outputs={},
                ref_initializer_outputs=None,
                f_ref=None,
            )
        results.append(result)
        rng.append(torch.random.get_rng_state().clone())
        sampler._assert_symmetry_orbit_closed(result["X_L"], f, label="minimal test")
        torch.testing.assert_close(
            result["X_L"][:, fixed], x[:, fixed], atol=1e-5, rtol=0
        )
        assert result["constraint_runtime_diagnostics"]["phase_counts"]["finalize"] == 1
    assert torch.equal(results[0]["X_L"], results[1]["X_L"]) and torch.equal(
        rng[0], rng[1]
    )
    assert (
        results[1]["pre_repair_coordinates"].data_ptr() != results[1]["X_L"].data_ptr()
    )
    calls = results[1]["control_diagnostics"]["calls"]
    assert calls["raw_denoiser_prediction"] == calls["post_euler_state"] == 2
    assert (
        calls.get("post_core_guidance", 0) == calls.get("post_route_guidance", 0) == 0
    )
