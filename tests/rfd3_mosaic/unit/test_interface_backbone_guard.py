import pytest
import torch
from rfd3.inference.symmetry.interface_backbone_guard import interface_backbone_geometry_guard
from interface_boundary_fixture import HEALTHY,BAD


def features(count):
    words=['N','CA','C','O']*count
    chars=torch.zeros((len(words),4,64))
    for index,name in enumerate(words):
        for position,char in enumerate(name.ljust(4)):chars[index,position,ord(char)-32]=1.
    return {'ref_atom_name_chars':chars,'atom_to_token_map':torch.arange(count).repeat_interleave(4),
            'asym_id':torch.zeros(count,dtype=torch.long),'residue_index':torch.arange(count),
            'is_protein':torch.ones(count,dtype=torch.bool),'is_virtual':torch.zeros(4*count,dtype=torch.bool),
            'is_motif_atom_with_fixed_coord':torch.zeros(4*count,dtype=torch.bool)}

def native_fixture():return torch.tensor(HEALTHY).reshape(1,-1,3),torch.tensor(BAD).reshape(1,-1,3),features(5)


def test_actual_native_polish_boundary_new_angles_are_rejected():
    healthy,bad,f=native_fixture();guard=interface_backbone_geometry_guard(healthy,f)
    assert guard(healthy)['passed']
    result=guard(bad)
    assert result['baseline_geometry_passed'] and not result['candidate_geometry_passed']
    assert not result['passed'];assert result['candidate_geometry_failures_by_target']['ALA']>0
    assert torch.equal(healthy,torch.tensor(HEALTHY).reshape(1,-1,3))


def test_actual_existing_bad_geometry_can_improve_but_not_acquire_new_failure():
    healthy,bad,f=native_fixture();guard=interface_backbone_geometry_guard(bad,f)
    assert guard(healthy)['passed'];assert guard(bad)['passed']
    worse=bad.clone();worse[:,0,0]+=1.
    assert not guard(worse)['passed']


def test_backbone_atom_corruption_is_detected_with_unchanged_CA():
    healthy,_,f=native_fixture();bad=healthy.clone();bad[:,0,0]+=1.
    assert torch.equal(bad[:,1::4],healthy[:,1::4])
    assert not interface_backbone_geometry_guard(healthy,f)(bad)['passed']


def test_unknown_generated_identity_cannot_spend_the_larger_ALA_length_bound():
    healthy=torch.tensor(HEALTHY[0]).reshape(1,4,3)
    direction=(healthy[:,0]-healthy[:,1]);direction=direction/torch.linalg.vector_norm(direction,dim=-1,keepdim=True)
    healthy[:,0]=healthy[:,1]+direction*1.458
    bad=healthy.clone();bad[:,0]=bad[:,1]+direction*1.554
    result=interface_backbone_geometry_guard(healthy,features(1))(bad)
    assert result['baseline_geometry_passed']
    assert result['candidate_geometry_failures_by_target']['ALA']==0
    assert result['candidate_geometry_failures_by_target']['GLY']==1
    assert not result['passed']


def test_legacy_CA_only_callers_and_incomplete_full_bindings_are_distinct():
    healthy,_,f=native_fixture();assert interface_backbone_geometry_guard(healthy,{'asym_id':f['asym_id']}) is None
    f['is_virtual'][3]=True
    with pytest.raises(ValueError,match='complete real'):interface_backbone_geometry_guard(healthy,f)


def test_nonfinite_actual_trial_is_rejected_without_changing_baseline():
    healthy,_,f=native_fixture();before=healthy.clone();bad=healthy.clone();bad[:,0,0]=float('nan')
    assert not interface_backbone_geometry_guard(healthy,f)(bad)['passed']
    assert torch.equal(before,healthy)


def test_actual_native_flattened_features_match_preflight_and_encoded_binding():
    from atomworks.ml.encoding_definitions import AF3SequenceEncoding
    healthy,bad,f=native_fixture()
    f['restype']=torch.nn.functional.one_hot(torch.from_numpy(AF3SequenceEncoding().encode(['<G>']*5)).long(),num_classes=32).float()
    uncompressed=interface_backbone_geometry_guard(healthy,f)
    compact=dict(f,ref_atom_name_chars=f['ref_atom_name_chars'].argmax(-1),restype=f['restype'].argmax(-1))
    compressed=interface_backbone_geometry_guard(healthy,compact)
    actual_native=dict(f,ref_atom_name_chars=f['ref_atom_name_chars'].reshape(-1,256),restype=f['restype'].long())
    native=interface_backbone_geometry_guard(healthy,actual_native)
    assert uncompressed(healthy)==native(healthy)
    assert uncompressed(bad)==native(bad)
    assert uncompressed(healthy)==compressed(healthy)
    assert uncompressed(bad)==compressed(bad)
    assert compressed(healthy)['passed'] and not compressed(bad)['passed']
