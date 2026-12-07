"""CPU transaction regression tests; no NN, CUDA, or sampled GPU trajectory.

The sampler caller, runtime, and chemical guards are real. A deterministic
repair proposal/projector supplies a controlled post-projection C-O failure.
"""
import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from biotite.structure.info import residue
from atomworks.ml.encoding_definitions import AF3SequenceEncoding
from rfd3.inference.symmetry.constraint_runtime import MosaicConstraintRuntime
from rfd3.inference.symmetry.joint_projector import UnifiedJointProjector
from rfd3.model.inference_sampler import SampleDiffusionWithSymmetry


def same_tree(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            same_tree(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            same_tree(a, b)
    else:
        assert actual == expected


def seed_state(seed=43):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())


def check_rng(saved):
    same_tree((random.getstate(), np.random.get_state(), torch.get_rng_state()), saved)


def runtime_state(runtime):
    # Every dataclass field, including the target, mask, projectors, hooks,
    # lifecycle/phase counts, refresh count and final metrics.
    return {k: copy.deepcopy(v) if isinstance(v, (torch.Tensor, dict, list)) else v
            for k, v in vars(runtime).items()}


def check_runtime(runtime, saved, target_ref, mask_ref):
    same_tree(vars(runtime), saved)
    assert runtime.fixed_target is target_ref
    assert runtime.fixed_mask is mask_ref


def make_runtime(target=None, fixed=None, *, symmetry=None, restore=None, validate=None, cylinder=None):
    target = torch.zeros(1, 3, 3) if target is None else target
    fixed = torch.tensor([True, False, True]) if fixed is None else fixed
    def restore_fixed(value, target, mask):
        result = value.clone()
        result[:, mask] = target[:, mask]
        return result
    runtime = MosaicConstraintRuntime(
        UnifiedJointProjector(symmetry or (lambda x: x.clone()),
                              restore or restore_fixed,
                              validate or (lambda x, label: None)),
        target, fixed, cylindrical_projector=cylinder,
        synchronize_conditioning=lambda value: None,
        proposal_hook=lambda *args: None,
    )
    runtime.synchronize_initial_conditioning()
    runtime.initialize_state(target)
    # Preserve nonempty prior committed counters and metrics.
    runtime._phase_counts['proposal'] = 3
    runtime._phase_counts['proposal_applied'] = 2
    runtime.final_fixed_target_rmsd = 17.0
    runtime.final_fixed_target_maximum_error = 18.0
    runtime.final_cylindrical_maximum_error = 19.0
    return runtime


def test_repeated_preparation_is_private_and_does_not_publish_state():
    rng = seed_state()
    runtime = make_runtime(symmetry=lambda x: x.add_(1))
    value = torch.full_like(runtime.fixed_target, 2)
    saved = runtime_state(runtime)
    original = value.clone()
    target_ref, mask_ref = runtime.fixed_target, runtime.fixed_mask
    first = runtime.prepare_final(value)
    second = runtime.prepare_final(value)
    assert torch.equal(first, second)
    assert torch.equal(first[:, runtime.fixed_mask], runtime.fixed_target[:, runtime.fixed_mask])
    assert torch.equal(value, original)
    check_runtime(runtime, saved, target_ref, mask_ref)
    check_rng(rng)
    runtime.finalize_verified(second)
    assert runtime._state == 'finalized'
    assert runtime._phase_counts['finalize'] == 1
    assert runtime.conditioning_refresh_count == saved['conditioning_refresh_count']
    with pytest.raises(RuntimeError, match='cannot execute finalize while finalized'):
        runtime.prepare_final(value)
    with pytest.raises(RuntimeError, match='cannot execute finalize while finalized'):
        runtime.finalize_verified(second)
    assert runtime._phase_counts['finalize'] == 1


@pytest.mark.parametrize('stage', ['projection', 'closure', 'fixed', 'cylinder_projection', 'cylinder_check'])
def test_direct_finalize_failure_restores_every_runtime_field_and_retries(stage):
    armed = False
    def project(value):
        if armed and stage == 'projection':
            value.fill_(float('nan'))
            raise RuntimeError('injected projection failure')
        return value
    def restore(value, target, mask):
        result = value.clone()
        result[:, mask] = target[:, mask]
        if armed and stage == 'fixed':
            result[:, mask] += 1
        return result
    def validate(value, label):
        if armed and stage == 'closure':
            raise RuntimeError('injected closure failure')
    class Cylinder:
        def project(self, value):
            if armed and stage == 'cylinder_projection':
                value.fill_(float('nan'))
                raise RuntimeError('injected cylinder projection failure')
            return value
        def maximum_error(self, value):
            return 1.0 if armed and stage == 'cylinder_check' else 0.0
    runtime = make_runtime(symmetry=project, restore=restore, validate=validate, cylinder=Cylinder())
    value = torch.ones_like(runtime.fixed_target)
    original = value.clone()
    saved = runtime_state(runtime)
    target_ref, mask_ref = runtime.fixed_target, runtime.fixed_mask
    rng = seed_state()
    armed = True
    with pytest.raises(RuntimeError):
        runtime.finalize(value)
    check_runtime(runtime, saved, target_ref, mask_ref)
    assert torch.equal(value, original)
    check_rng(rng)
    armed = False
    result = runtime.finalize(value)
    assert runtime._phase_counts['finalize'] == 1
    assert runtime._state == 'finalized'
    assert runtime.final_fixed_target_rmsd == 0.0
    assert runtime.final_fixed_target_maximum_error == 0.0
    assert runtime.final_cylindrical_maximum_error == 0.0
    assert torch.equal(result[:, runtime.fixed_mask], runtime.fixed_target[:, runtime.fixed_mask])
    with pytest.raises(RuntimeError, match='while finalized'):
        runtime.finalize(value)
    assert runtime._phase_counts['finalize'] == 1


@pytest.mark.parametrize('stage', ['shape', 'nonfinite', 'dtype', 'fixed', 'closure', 'cylinder'])
def test_verified_commit_failure_preserves_state_and_permits_retry(stage):
    armed = False
    def validate(value, label):
        if armed and stage == 'closure':
            value.fill_(7)
            raise ValueError('injected verified closure failure')
    cylinder = SimpleNamespace(project=lambda x: x, maximum_error=lambda x: 1.0 if armed and stage == 'cylinder' else 0.0)
    runtime = make_runtime(validate=validate, cylinder=cylinder)
    value = runtime.fixed_target.clone()
    bad = value.clone()
    if stage == 'shape': bad = bad[:, :1]
    elif stage == 'nonfinite': bad[:, 1] = float('nan')
    elif stage == 'dtype': bad = bad.double()
    elif stage == 'fixed': bad[:, runtime.fixed_mask] += 1
    saved = runtime_state(runtime)
    target_ref, mask_ref = runtime.fixed_target, runtime.fixed_mask
    original = bad.clone()
    rng = seed_state()
    armed = True
    with pytest.raises(ValueError):
        runtime.finalize_verified(bad)
    check_runtime(runtime, saved, target_ref, mask_ref)
    torch.testing.assert_close(bad, original, rtol=0, atol=0, equal_nan=True)
    check_rng(rng)
    armed = False
    assert torch.equal(runtime.finalize_verified(value), value)
    assert runtime._phase_counts['finalize'] == 1


def physical_sampler_case(monkeypatch, *, reject=False, applied=True, fault=None, backbone=False, use_runtime=True, batch_size=1):
    aa = residue('SER')
    aa = aa[aa.element != 'H']
    if backbone:
        from rfd3.constants import ATOM14_ATOM_NAMES, association_schemes
        native = {str(n): coord for n, coord in zip(aa.atom_name, aa.coord)}
        scheme = association_schemes['dense']['SER']
        aa = SimpleNamespace(atom_name=ATOM14_ATOM_NAMES.tolist(),
            coord=np.array([native[n.strip()] if n is not None else np.zeros(3)
                            for n in scheme], dtype=np.float32))
    value = torch.tensor(aa.coord).unsqueeze(0).repeat(batch_size, 1, 1)
    count = len(aa.atom_name)
    features = {
        'atom_to_token_map': torch.zeros(count, dtype=torch.long),
        'is_motif_atom_with_fixed_coord': torch.zeros(count, dtype=torch.bool),
        'is_virtual': torch.tensor([n is None for n in scheme]) if backbone else torch.zeros(count, dtype=torch.bool),
        'is_protein': torch.ones(1, dtype=torch.bool),
        'asym_id': torch.zeros(1, dtype=torch.long),
        'residue_index': torch.zeros(1, dtype=torch.long),
        'restype': torch.tensor(AF3SequenceEncoding().encode(np.array(['SER']))),
        'ref_atom_name_chars': torch.tensor([[ord(c)-32 for c in n.ljust(4)] for n in aa.atom_name]),
        'final_output_uses_sequence_head': True,
    }
    outs = {'sequence_indices_I': features['restype'][None].repeat(batch_size, 1), 'sequence_logits_I': torch.zeros(batch_size, 1, 32)}
    sampler = SampleDiffusionWithSymmetry(gamma_0=.6, enable_generated_peptide_geometry_repair=use_runtime,
        enable_generated_covalent_geometry_repair=False,
        enable_final_covalent_graph_refinement=False,
        generated_geometry_backbone_only=backbone)
    calls = []
    fault_enabled = True
    armed = False
    lookup = {n: i for i, n in enumerate(aa.atom_name)}
    def projection(x):
        if not armed: return x.clone()
        calls.append(x.clone())
        if fault_enabled and fault == 'prepare' and len(calls) == 1:
            x.fill_(float('nan'))
            raise RuntimeError('injected prepare failure')
        result = x.clone()
        if reject and result[0, lookup['N'], 0] > value[0, lookup['N'], 0] + .05:
            c, o = lookup['C'], lookup['O']
            direction = result[0, o] - result[0, c]
            result[0, o] = result[0, c] + direction / torch.linalg.vector_norm(direction) * 1.8
        return result
    runtime = make_runtime(value, features['is_motif_atom_with_fixed_coord'], symmetry=projection) if use_runtime else None
    armed = True
    def repair(x, *args, **kwargs):
        return x.clone() + .1, {'applied': applied, 'absolute_backbone_passed': True}
    monkeypatch.setattr('rfd3.inference.symmetry.peptide_geometry_repair.repair_native_generated_peptides', repair)
    if fault in ('audit_candidate', 'audit_rollback'):
        import rfd3.inference.symmetry.output_geometry_guard as guard
        native_audit = guard.audit_bound_geometry
        audit_calls = 0
        def audit(*args, **kwargs):
            nonlocal audit_calls
            audit_calls += 1
            # First audit is the sampler's pre-final peptide identity check.
            if fault_enabled and audit_calls == (2 if fault == 'audit_candidate' else 3):
                raise RuntimeError('injected audit failure')
            return native_audit(*args, **kwargs)
        monkeypatch.setattr(guard, 'audit_bound_geometry', audit)
    if fault == 'commit':
        metric_calls = 0
        def maximum_error(value):
            nonlocal metric_calls
            metric_calls += 1
            # Two preparations precede the selected snapshot's commit check.
            if fault_enabled and metric_calls == 3:
                raise RuntimeError('injected commit validation failure')
            return 0.0
        runtime.cylindrical_projector = SimpleNamespace(
            project=lambda value: value, maximum_error=maximum_error)
    patch_state = SimpleNamespace(assignments={'prior': (1, 2)}, locked=True, lock_reason='prior')
    observed = []
    def run():
        return sampler._finalize_physical_output(value, features, outs, runtime, None, None, None, None,
            patch_state, lambda stage, x, step, **extra: observed.append((stage, x.clone())),
            198, features['is_motif_atom_with_fixed_coord'], value,
            terminal_baseline=value if backbone else None)
    def disarm():
        nonlocal fault_enabled
        fault_enabled = False
    return run, runtime, value, features, outs, patch_state, calls, disarm


@pytest.mark.parametrize('reject', [False, True])
def test_actual_allatom_caller_real_chemistry_commits_only_selected_snapshot(monkeypatch, reject):
    rng = seed_state()
    run, runtime, value, f, outs, patch, calls, _ = physical_sampler_case(monkeypatch, reject=reject)
    saved_value, saved_f, saved_outs, saved_patch = value.clone(), copy.deepcopy(f), copy.deepcopy(outs), copy.deepcopy(vars(patch))
    result, checks, peptide, covalent = run()
    assert len(calls) == (2 if reject else 1)
    assert runtime._phase_counts['finalize'] == 1 and runtime._state == 'finalized'
    assert checks[0]['absolute_backbone_passed'] and checks[0]['absolute_sidechain_geometry_passed']
    if reject:
        assert torch.equal(result, value)
        assert checks[0]['stage'] == 'finalize_rollback_to_original_prediction'
        assert not checks[0]['rejected_repair_check']['absolute_backbone_passed']
        assert not peptide['applied']
    else:
        assert torch.equal(result, value + .1)
        assert peptide['applied']
    assert covalent is None
    assert torch.equal(value, saved_value)
    same_tree(f, saved_f); same_tree(outs, saved_outs); same_tree(vars(patch), saved_patch)
    check_rng(rng)


@pytest.mark.parametrize('fault', ['prepare', 'audit_candidate', 'audit_rollback', 'commit'])
def test_actual_sampler_failure_before_commit_restores_state_and_seeded_retry_matches_clean(monkeypatch, fault):
    rng = seed_state()
    with monkeypatch.context() as isolated:
        run, runtime, value, f, outs, patch, calls, disarm = physical_sampler_case(isolated, reject=True, fault=fault)
        saved = runtime_state(runtime)
        saved_f, saved_outs, saved_patch, saved_value = copy.deepcopy(f), copy.deepcopy(outs), copy.deepcopy(vars(patch)), value.clone()
        target_ref, mask_ref = runtime.fixed_target, runtime.fixed_mask
        with pytest.raises(RuntimeError, match='injected'):
            run()
        check_runtime(runtime, saved, target_ref, mask_ref)
        assert torch.equal(value, saved_value)
        same_tree(f, saved_f); same_tree(outs, saved_outs); same_tree(vars(patch), saved_patch)
        check_rng(rng)
        # Retry the same callable/runtime/inputs after removing only the
        # injected fault. No counter clearing, runtime reset, or RNG reseed.
        disarm()
        retry = run()
        assert runtime._phase_counts['finalize'] == 1
        check_rng(rng)
    clean_run, *_ = physical_sampler_case(monkeypatch, reject=True)
    clean_result = clean_run()
    same_tree(retry, clean_result)
    check_rng(rng)



@pytest.mark.parametrize('backbone,use_runtime', [(True, True), (False, False)])
def test_existing_BB_and_no_runtime_caller_paths(monkeypatch, backbone, use_runtime):
    seed_state()
    run, runtime, value, *_ = physical_sampler_case(monkeypatch, backbone=backbone, use_runtime=use_runtime)
    result, checks, *_ = run()
    assert checks[0]['absolute_backbone_passed']
    if runtime is not None:
        assert runtime._phase_counts['finalize'] == 1
    else:
        assert torch.equal(result, value)


def test_direct_finalize_preserves_gradient_behavior_for_nonfixed_coordinates():
    runtime = make_runtime()
    value = torch.ones_like(runtime.fixed_target, requires_grad=True)
    result = runtime.finalize(value)
    assert result.requires_grad
    result.sum().backward()
    assert torch.equal(value.grad[:, ~runtime.fixed_mask], torch.ones_like(value.grad[:, ~runtime.fixed_mask]))
    assert torch.equal(value.grad[:, runtime.fixed_mask], torch.zeros_like(value.grad[:, runtime.fixed_mask]))


@pytest.mark.parametrize('method', ['prepare_final', 'finalize_prepared', 'finalize', 'finalize_verified'])
def test_terminal_calls_require_running_state_without_publishing_any_fields(method):
    runtime = MosaicConstraintRuntime(
        UnifiedJointProjector(lambda x: x, lambda x, target, mask: x, lambda x, label: None),
        torch.zeros(1, 3, 3), torch.zeros(3, dtype=torch.bool))
    saved = runtime_state(runtime)
    refs = runtime.fixed_target, runtime.fixed_mask
    with pytest.raises(RuntimeError, match='while created'):
        getattr(runtime, method)(runtime.fixed_target)
    check_runtime(runtime, saved, *refs)


def test_two_design_allatom_rejection_preserves_existing_whole_batch_rollback(monkeypatch):
    rng = seed_state()
    run, runtime, value, *rest = physical_sampler_case(monkeypatch, reject=True, batch_size=2)
    result, checks, peptide, _ = run()
    assert torch.equal(result, value)
    assert len(checks) == 2
    assert not checks[0]['rejected_repair_check']['absolute_backbone_passed']
    assert checks[1]['rejected_repair_check']['absolute_backbone_passed']
    assert all(c['stage'] == 'finalize_rollback_to_original_prediction' for c in checks)
    assert runtime._phase_counts['finalize'] == 1
    assert not peptide['applied']
    check_rng(rng)


def boundary_coordinates(dtype, case):
    value = torch.zeros(1, 2, 3, dtype=dtype)
    boundary = torch.tensor(1e-5, dtype=dtype)
    errors = {
        'zero': torch.tensor(0, dtype=dtype),
        'within': torch.tensor(5e-6, dtype=dtype),
        'below_boundary': torch.nextafter(boundary, torch.tensor(float('-inf'), dtype=dtype)),
        'nominal_boundary': boundary,
        'above_boundary': torch.nextafter(boundary, torch.tensor(float('inf'), dtype=dtype)),
        'outside': torch.tensor(2e-5, dtype=dtype),
    }
    value[0, 0, 0] = errors[case]
    value[0, 1, 0] = 2
    return value


def identity_tolerance_runtime():
    # Simulate a terminal projector's representable residual instead of
    # forcibly restoring it to zero. The original runtime explicitly accepted
    # residuals <=1e-5; this fixture exercises that existing contract.
    return make_runtime(torch.zeros(1, 2, 3), torch.tensor([True, False]),
                        restore=lambda value, target, mask: value)


def run_default_allatom(runtime, value):
    sampler = SampleDiffusionWithSymmetry(gamma_0=.6,
        enable_generated_peptide_geometry_repair=False,
        enable_generated_covalent_geometry_repair=False,
        enable_final_covalent_graph_refinement=False,
        generated_geometry_backbone_only=False)
    features = {'is_motif_atom_with_fixed_coord': runtime.fixed_mask}
    # Deliberately minimal identity metadata: audit rows remain unresolved.
    # This isolates runtime acceptance, never asserts scientific quality.
    return sampler._finalize_physical_output(value, features, {}, runtime,
        None, None, None, None, None, lambda *args, **kwargs: None, 198,
        runtime.fixed_mask, runtime.fixed_target)[0]


@pytest.mark.parametrize('method', ['direct', 'default_allatom'])
@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize('case', ['zero', 'within', 'below_boundary', 'nominal_boundary', 'above_boundary', 'outside'])
def test_original_allatom_tolerance_and_dtype_semantics(method, dtype, case):
    rng = seed_state()
    runtime = identity_tolerance_runtime()
    value = boundary_coordinates(dtype, case)
    original = value.clone()
    # Independent scalar oracle: exactly one XYZ component differs from 0.
    error = abs(float(value[0, 0, 0]))
    allowed = error <= 1e-5
    invoke = runtime.finalize if method == 'direct' else lambda x: run_default_allatom(runtime, x)
    if allowed:
        result = invoke(value)
        assert torch.equal(result, original)
        assert result.dtype == dtype
        assert runtime._state == 'finalized'
        assert runtime._phase_counts['finalize'] == 1
        assert runtime.final_fixed_target_maximum_error == pytest.approx(error, rel=1e-6, abs=1e-12)
        assert runtime.final_fixed_target_rmsd == pytest.approx(error, rel=1e-6, abs=1e-12)
    else:
        with pytest.raises(RuntimeError, match='did not restore the runtime fixed target'):
            invoke(value)
    assert torch.equal(value, original)
    check_rng(rng)


def test_prepared_commit_keeps_nonzero_accepted_metrics_and_does_not_reproject():
    rng = seed_state()
    calls = []
    def project(value):
        calls.append(value.clone())
        result = value.clone()
        result[:, 1] += 1
        return result
    runtime = make_runtime(torch.zeros(1, 2, 3), torch.tensor([True, False]),
                          symmetry=project, restore=lambda x, target, mask: x)
    calls.clear()
    value = boundary_coordinates(torch.float64, 'within')
    saved = runtime_state(runtime)
    refs = runtime.fixed_target, runtime.fixed_mask
    prepared = runtime.prepare_final(value)
    assert len(calls) == 1
    check_runtime(runtime, saved, *refs)
    result = runtime.finalize_prepared(prepared)
    assert torch.equal(result, prepared) and result.dtype == torch.float64
    assert len(calls) == 1
    assert runtime.final_fixed_target_maximum_error == 5e-6
    assert runtime.final_fixed_target_rmsd == 5e-6
    assert runtime._phase_counts['finalize'] == 1
    with pytest.raises(RuntimeError, match='while finalized'):
        runtime.finalize_prepared(prepared)
    assert runtime._phase_counts['finalize'] == 1
    check_rng(rng)


@pytest.mark.parametrize('stage', ['fixed', 'cylinder'])
def test_prepared_commit_exception_restores_all_fields_and_retries(stage):
    rng = seed_state()
    armed = False
    cylinder = SimpleNamespace(project=lambda x: x,
        maximum_error=lambda x: 2e-5 if armed and stage == 'cylinder' else 0.0)
    runtime = make_runtime(torch.zeros(1, 2, 3), torch.tensor([True, False]),
                          cylinder=cylinder, restore=lambda x, target, mask: x)
    prepared = runtime.prepare_final(boundary_coordinates(torch.float64, 'within'))
    saved = runtime_state(runtime)
    refs = runtime.fixed_target, runtime.fixed_mask
    bad = prepared.clone()
    if stage == 'fixed': bad[0, 0, 0] = 2e-5
    original = bad.clone()
    armed = True
    with pytest.raises(RuntimeError):
        runtime.finalize_prepared(bad)
    check_runtime(runtime, saved, *refs)
    assert torch.equal(bad, original)
    check_rng(rng)
    armed = False
    result = runtime.finalize_prepared(prepared)
    assert torch.equal(result, prepared)
    assert runtime._phase_counts['finalize'] == 1
    assert runtime.final_fixed_target_maximum_error == 5e-6


def test_failed_prepare_preserves_original_error_before_geometry_fallback(monkeypatch):
    rng = seed_state()
    runtime = identity_tolerance_runtime()
    baseline = torch.zeros(1, 2, 3)
    candidate = boundary_coordinates(torch.float64, 'outside')
    saved = runtime_state(runtime)
    refs = runtime.fixed_target, runtime.fixed_mask
    audits = []
    def audit(*args, **kwargs):
        audits.append(True)
        return {'identity_bound': True, 'accepted': True,
                'absolute_backbone_passed': True, 'absolute_sidechain_geometry_passed': False}
    monkeypatch.setattr('rfd3.inference.symmetry.predicted_output_binding.bind_predicted_output',
        lambda *args, **kwargs: ({'fixture_only': True}, {'bound': True, 'association_scheme': 'dense'}))
    monkeypatch.setattr('rfd3.inference.symmetry.output_geometry_guard.audit_bound_geometry', audit)
    monkeypatch.setattr('rfd3.inference.symmetry.peptide_geometry_repair.repair_native_generated_peptides',
        lambda *args, **kwargs: (candidate.clone(), {'applied': True, 'absolute_backbone_passed': True}))
    sampler = SampleDiffusionWithSymmetry(gamma_0=.6,
        enable_generated_peptide_geometry_repair=True,
        enable_generated_covalent_geometry_repair=False,
        enable_final_covalent_graph_refinement=False)
    with pytest.raises(RuntimeError, match='did not restore the runtime fixed target'):
        sampler._finalize_physical_output(baseline,
            {'is_motif_atom_with_fixed_coord': runtime.fixed_mask}, {}, runtime,
            None, None, None, None, None, lambda *args, **kwargs: None, 198,
            runtime.fixed_mask, runtime.fixed_target)
    assert len(audits) == 1  # pre-repair identity audit only; no final audit/fallback
    check_runtime(runtime, saved, *refs)
    assert torch.equal(baseline, torch.zeros_like(baseline))
    check_rng(rng)


@pytest.mark.parametrize('input_dtype,output_dtype', [(torch.float32, torch.float64), (torch.float64, torch.float32)])
def test_default_allatom_preserves_projector_dtype_conversion(input_dtype, output_dtype):
    rng = seed_state()
    runtime = make_runtime(torch.zeros(1, 2, 3), torch.tensor([True, False]),
        symmetry=lambda value: value.to(output_dtype), restore=lambda value, target, mask: value)
    value = boundary_coordinates(input_dtype, 'within')
    result = run_default_allatom(runtime, value)
    assert result.dtype == output_dtype
    assert torch.equal(result, value.to(output_dtype))
    assert runtime.final_fixed_target_maximum_error == pytest.approx(abs(float(value[0, 0, 0])), rel=1e-6)
    assert runtime._phase_counts['finalize'] == 1
    check_rng(rng)


@pytest.mark.parametrize('stage', ['shape', 'nan', 'inf'])
def test_prepared_commit_retains_original_shape_finite_preflight_and_retries(stage):
    rng = seed_state()
    runtime = identity_tolerance_runtime()
    prepared = runtime.prepare_final(boundary_coordinates(torch.float64, 'within'))
    saved = runtime_state(runtime)
    refs = runtime.fixed_target, runtime.fixed_mask
    bad = prepared[:, :1].clone() if stage == 'shape' else prepared.clone()
    if stage == 'nan': bad[:, 1, 0] = float('nan')
    if stage == 'inf': bad[:, 1, 0] = float('inf')
    original = bad.clone()
    with pytest.raises(ValueError):
        runtime.finalize_prepared(bad)
    check_runtime(runtime, saved, *refs)
    torch.testing.assert_close(bad, original, rtol=0, atol=0, equal_nan=True)
    check_rng(rng)
    assert torch.equal(runtime.finalize_prepared(prepared), prepared)
    assert runtime._phase_counts['finalize'] == 1
