from pathlib import Path
import numpy as np
import pytest
import torch
from atomworks.ml.encoding_definitions import AF3SequenceEncoding
from rfd3.inference.symmetry.peptide_geometry_repair import repair_native_generated_peptides
from rfd3.inference.symmetry.interface_backbone_guard import interface_backbone_geometry_guard

DATA=Path(__file__).parent/'peptide_geometry_fixtures'


def fixture(name):
    z=np.load(DATA/(name+'.npz'),allow_pickle=False);bb=z['backbone'];n=len(bb)
    # Four actual backbone atoms plus one explicitly synthetic CB, used only
    # to prove that a correction transports every atom of the same residue.
    atoms=np.concatenate([bb,bb[:,1:2]+[0,0,1.5]],axis=1)
    x=torch.tensor(atoms.reshape(1,-1,3),dtype=torch.float32)
    labels=['N','CA','C','O','CB']*n
    codes=torch.tensor([[ord(ch)-32 for ch in label.ljust(4)] for label in labels])
    chain_ids={c:i for i,c in enumerate(dict.fromkeys(z['chains'].tolist()))}
    f={'ref_atom_name_chars':codes,'atom_to_token_map':torch.arange(n).repeat_interleave(5),
       'is_motif_atom_with_fixed_coord':torch.from_numpy(z['fixed'].copy()).repeat_interleave(5),
       'is_virtual':torch.zeros(5*n,dtype=torch.bool),'is_protein':torch.ones(n,dtype=torch.bool),
       'asym_id':torch.tensor([chain_ids[c] for c in z['chains']]),'residue_index':torch.from_numpy(z['resnums'].copy()),
       'restype':torch.tensor(AF3SequenceEncoding().encode(z['names']))}
    return x,f


@pytest.mark.parametrize('name,failures',[('prism_failed',3),('t_failed',60)])
def test_actual_failed_cases_become_absolutely_feasible(name,failures):
    x,f=fixture(name);guard=interface_backbone_geometry_guard(x,f)
    assert guard(x)['baseline_geometry_failures_by_target']['known']==failures
    rng=torch.random.get_rng_state().clone()
    y,d=repair_native_generated_peptides(x,f,projector=lambda value:value)
    assert d['applied'] and d['absolute_backbone_passed']
    assert guard(y)['candidate_geometry_passed']
    assert d['maximum_atom_step']<=.5
    assert torch.equal(x[:,f['is_motif_atom_with_fixed_coord']],y[:,f['is_motif_atom_with_fixed_coord']])
    assert torch.equal(rng,torch.random.get_rng_state())
    # Proper rigid residue transforms retain backbone and CB internal distances.
    before=torch.cdist(x.reshape(-1,5,3),x.reshape(-1,5,3))
    after=torch.cdist(y.reshape(-1,5,3),y.reshape(-1,5,3))
    torch.testing.assert_close(before,after,atol=3e-5,rtol=3e-5)


@pytest.mark.parametrize('name',['d3_healthy','quotient_healthy'])
def test_healthy_other_symmetry_routes_remain_bitwise_unchanged(name):
    x,f=fixture(name);y,d=repair_native_generated_peptides(x,f,projector=lambda value:value)
    assert torch.equal(x,y)
    assert not d['applied'] and d['absolute_backbone_passed']


def test_recheck_after_actual_hard_projection_rejects_new_bad_geometry():
    x,f=fixture('prism_failed')
    def broken_projection(value):
        result=value.clone();token=int(torch.nonzero(~f['is_motif_atom_with_fixed_coord']).flatten()[0]);result[:,token]+=torch.tensor([2.,0,0]);return result
    y,d=repair_native_generated_peptides(x,f,projector=broken_projection)
    assert torch.equal(x,y)
    assert not d['applied'] and not d['absolute_backbone_passed']


def test_fixed_partial_atoms_and_task_contract_cannot_be_bypassed():
    x,f=fixture('prism_failed');fixed=f['is_motif_atom_with_fixed_coord']
    y,d=repair_native_generated_peptides(x,f,projector=lambda value:value,candidate_validator=lambda value:{'accepted':False,'reason':'required_interface_would_regress'})
    assert torch.equal(x,y) and d['reason']=='task_guard_rejected'
    # An immovable generated residue is never silently transported as a group.
    f['is_motif_atom_with_fixed_coord']=fixed.clone();f['is_motif_atom_with_fixed_coord'][93*5]=True
    y,d=repair_native_generated_peptides(x,f,projector=lambda value:value)
    assert torch.equal(y[:,f['is_motif_atom_with_fixed_coord']],x[:,f['is_motif_atom_with_fixed_coord']])
    assert not d['applied'] and not d['absolute_backbone_passed']


def test_bad_intrarez_geometry_is_not_excused_by_nonregression():
    x,f=fixture('prism_failed');x[:,9*5]+=torch.tensor([2.,0,0])
    y,d=repair_native_generated_peptides(x,f,projector=lambda value:value)
    assert torch.equal(x,y) and not d['absolute_backbone_passed']
