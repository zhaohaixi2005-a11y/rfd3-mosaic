import copy
from types import SimpleNamespace
import pytest
import torch
from rfd3.model.inference_sampler import SampleDiffusionWithSymmetry
from rfd3.inference.symmetry.geometry_restoration import restore_generated_geometry
from rfd3.inference.symmetry.final_output_geometry import finalize_generated_output
from rfd3.inference.symmetry.scaffold_core_guidance import ScaffoldCoreGuidanceConfig,build_scaffold_core_topology
from test_interface_backbone_guard import native_fixture


def test_default_allatom_restoration_does_not_bind_or_enable_new_BB_guard(monkeypatch):
    import rfd3.inference.symmetry.predicted_output_binding as binding
    calls=[]
    def forbidden(*args,**kwargs):
        calls.append(True)
        raise AssertionError('Default all-atom restoration must not bind new BB identities')
    monkeypatch.setattr(binding,'bind_predicted_output',forbidden)
    features={'final_output_uses_sequence_head':True}
    outputs={'sequence_indices_I':torch.ones((1,5),dtype=torch.long),'sequence_logits_I':torch.zeros((1,5,32))}
    sampler=SimpleNamespace(generated_geometry_backbone_only=False)
    assert SampleDiffusionWithSymmetry._final_restoration_backbone_features(sampler,features,outputs) is None
    assert calls==[]


def test_disabled_BB_guard_preserves_legacy_observer_signature_and_diagnostics():
    healthy,_,f=native_fixture();f['is_ca']=torch.arange(healthy.shape[1])%4==1
    topology=build_scaffold_core_topology(f,f['is_motif_atom_with_fixed_coord'])
    calls=[]
    def legacy_observer(stage,value,iteration,*,scale=None,accepted=None,categories=None,descent=None):
        calls.append((stage,categories))
    _,details=restore_generated_geometry(healthy,topology,
        ScaffoldCoreGuidanceConfig(backbone_distance=2.,backbone_tolerance=.1),
        projector=lambda value:value,observer=legacy_observer,iterations=2)
    assert any(stage=='restoration_trial' for stage,_ in calls)
    assert 'backbone_guard_checks' not in details
    assert all('interface_backbone_physical' not in (categories or {}) for _,categories in calls)
    assert all('backbone_check' not in trial for step in details['steps'] for trial in step['line_search_trials'])


def test_explicit_BB_restoration_binds_actual_final_identity(monkeypatch):
    import rfd3.inference.symmetry.predicted_output_binding as binding
    _,_,features=native_fixture();seq=torch.ones((1,5),dtype=torch.long)
    outputs={'sequence_indices_I':seq,'sequence_logits_I':torch.zeros((1,5,32))}
    calls=[]
    def bound(f,indices,**kwargs):
        calls.append((f,indices,kwargs));return features,{'bound':True}
    monkeypatch.setattr(binding,'bind_predicted_output',bound)
    sampler=SimpleNamespace(generated_geometry_backbone_only=True)
    result=SampleDiffusionWithSymmetry._final_restoration_backbone_features(sampler,features,outputs)
    assert result is features and len(calls)==1
    assert calls[0][0] is features and calls[0][1] is seq and calls[0][2]['batch']==0


def test_restoration_projector_exception_stops_without_mutating_input_or_features():
    healthy,_,f=native_fixture();original=healthy.clone();saved=copy.deepcopy(f);rng=torch.get_rng_state().clone()
    f['is_ca']=torch.arange(healthy.shape[1])%4==1;saved=copy.deepcopy(f)
    topology=build_scaffold_core_topology(f,f['is_motif_atom_with_fixed_coord'])
    def fail_after_local_mutation(value):
        value.fill_(float('nan'))
        raise RuntimeError('injected restoration projector failure')
    with pytest.raises(RuntimeError,match='injected restoration projector failure'):
        restore_generated_geometry(healthy,topology,ScaffoldCoreGuidanceConfig(backbone_distance=2.,backbone_tolerance=.1),
            projector=fail_after_local_mutation,backbone_features=f,iterations=2)
    assert torch.equal(healthy,original) and torch.equal(torch.get_rng_state(),rng)
    assert all(torch.equal(f[k],saved[k]) for k in f)


def test_final_projector_exception_stops_without_polluting_caller_or_Euler():
    healthy,bad,f=native_fixture();saved=bad.clone();euler=healthy.clone();features=copy.deepcopy(f);rng=torch.get_rng_state().clone()
    def fail_after_local_mutation(value):
        value.fill_(float('nan'))
        raise RuntimeError('injected final projector failure')
    with pytest.raises(RuntimeError,match='injected final projector failure'):
        finalize_generated_output(bad,bad,[(f,{'bound':True})],finalizer=fail_after_local_mutation,
            backbone_only=True,terminal_baseline=healthy)
    assert torch.equal(bad,saved) and torch.equal(healthy,euler)
    assert torch.equal(torch.get_rng_state(),rng) and all(torch.equal(f[k],features[k]) for k in f)


def test_incomplete_BB_binding_raises_before_projector_without_success_fallback():
    healthy,_,f=native_fixture();original=healthy.clone();f['is_virtual'][3]=True;features=copy.deepcopy(f)
    calls=[]
    def projector(value):calls.append(True);return value
    with pytest.raises(ValueError,match='complete real'):
        finalize_generated_output(healthy,healthy,[(f,{'bound':True})],finalizer=projector,
            backbone_only=True,terminal_baseline=healthy)
    assert not calls and torch.equal(healthy,original)
    assert all(torch.equal(f[k],features[k]) for k in f)
