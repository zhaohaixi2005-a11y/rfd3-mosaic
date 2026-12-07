from types import SimpleNamespace
import pytest
import torch
from interface_boundary_fixture import HEALTHY
from rfd3.inference.symmetry.terminal_kinematics import terminal_kinematic_candidate
from rfd3.inference.symmetry.graph_interface_guidance import GraphInterfaceGuidanceConfig
from rfd3.inference.symmetry.interface_backbone_guard import interface_backbone_geometry_guard


def fixture():
    x=torch.tensor(HEALTHY).reshape(1,-1,3)
    words=['N','CA','C','O']*5
    codes=torch.tensor([[ord(c)-32 for c in n.ljust(4)] for n in words])
    fixed=torch.zeros(20,dtype=torch.bool);fixed[8:12]=True
    f={'ref_atom_name_chars':codes,'atom_to_token_map':torch.arange(5).repeat_interleave(4),
       'asym_id':torch.zeros(5,dtype=torch.long),'residue_index':torch.arange(5),
       'is_protein':torch.ones(5,dtype=torch.bool),'is_virtual':torch.zeros(20,dtype=torch.bool),
       'is_motif_atom_with_fixed_coord':fixed}
    gradient=torch.zeros_like(x);gradient[:,1,0]=1.;gradient[:,17,1]=-1.
    return x,gradient,f,SimpleNamespace(generated_atom_mask=~fixed)


def test_both_anchored_termini_preserve_real_bonds_angles_fixed_atoms_and_rng():
    x,g,f,t=fixture();before=x.clone();rng=torch.get_rng_state().clone()
    p,d=terminal_kinematic_candidate(x,g,f,t,GraphInterfaceGuidanceConfig())
    assert p is not None and d['hinge_count']>=4
    assert torch.equal(p[:,f['is_motif_atom_with_fixed_coord']],x[:,f['is_motif_atom_with_fixed_coord']])
    assert not torch.equal(p[:,:8],x[:,:8]) and not torch.equal(p[:,12:],x[:,12:])
    assert float(torch.linalg.vector_norm(p-x,dim=-1).max())<=.25
    result=interface_backbone_geometry_guard(x,f)(p)
    assert result['baseline_geometry_passed'] and result['candidate_geometry_passed'] and result['passed']
    assert torch.equal(x,before) and torch.equal(torch.get_rng_state(),rng)


def test_backtracking_recomputes_exact_axes_preserving_covalent_geometry():
    x,g,f,t=fixture();config=GraphInterfaceGuidanceConfig()
    full,_=terminal_kinematic_candidate(x,g,f,t,config)
    half,_=terminal_kinematic_candidate(x,g,f,t,config,line_search_scale=.5)
    assert float(torch.linalg.vector_norm(half-x,dim=-1).max())<float(torch.linalg.vector_norm(full-x,dim=-1).max())
    assert interface_backbone_geometry_guard(x,f)(half)['passed']
    assert not torch.equal(half,(x+full)/2)


def test_native_flat_atom_name_format_gives_same_candidate():
    x,g,f,t=fixture();encoded=f['ref_atom_name_chars'].clone()
    a,_=terminal_kinematic_candidate(x,g,f,t,GraphInterfaceGuidanceConfig())
    f['ref_atom_name_chars']=torch.nn.functional.one_hot(encoded,num_classes=64).reshape(20,256).float()
    b,_=terminal_kinematic_candidate(x,g,f,t,GraphInterfaceGuidanceConfig())
    assert torch.equal(a,b)


def test_unanchored_chain_and_zero_gradient_have_no_terminal_proposal():
    x,g,f,t=fixture();f['is_motif_atom_with_fixed_coord'].zero_()
    assert terminal_kinematic_candidate(x,g,f,t,GraphInterfaceGuidanceConfig())[0] is None
    x,g,f,t=fixture()
    assert terminal_kinematic_candidate(x,torch.zeros_like(g),f,t,GraphInterfaceGuidanceConfig())[0] is None


def test_partial_fixed_anchor_is_not_rotated_or_used_as_a_hinge():
    x,g,f,t=fixture();f['is_motif_atom_with_fixed_coord'][9]=False
    assert terminal_kinematic_candidate(x,g,f,t,GraphInterfaceGuidanceConfig())[0] is None


def test_missing_backbone_and_nonfinite_gradient_fail_closed():
    x,g,f,t=fixture();f['is_virtual'][3]=True
    with pytest.raises(ValueError,match='complete N/CA/C/O'):
        terminal_kinematic_candidate(x,g,f,t,GraphInterfaceGuidanceConfig())
    x,g,f,t=fixture();g[:,0]=float('nan')
    with pytest.raises(ValueError,match='finite'):
        terminal_kinematic_candidate(x,g,f,t,GraphInterfaceGuidanceConfig())
