from pathlib import Path
import json
import numpy as np
import pytest
import torch
from atomworks.ml.encoding_definitions import AF3SequenceEncoding
from rfd3.inference.symmetry.covalent_geometry_repair import (
    _bounded_residue_transport,
    repair_native_covalent_geometry,
)
from rfd3.inference.symmetry.interface_backbone_guard import interface_backbone_geometry_guard
from rfd3.inference.symmetry.scaffold_core_guidance import build_scaffold_core_topology,ScaffoldCoreGuidanceConfig,scaffold_geometry_guard
from rfd3.inference.symmetry.symmetry_utils import project_symmetry_orbit_average
from rfd3.model.inference_sampler import SampleDiffusionWithSymmetry
from test_peptide_geometry_repair import fixture

DATA=Path(__file__).parent/'covalent_geometry_fixtures'


def test_distal_sidechain_rotation_falls_back_without_relaxing_atom_budget():
    atoms=np.array([[0.,0.,0.],[10.,0.,0.],[10.,1.,0.]])
    origin=np.zeros(3);target=np.array([.75,0.,0.])
    rotation=np.diag([-1.,-1.,1.])
    moved,detail=_bounded_residue_transport(atoms,origin,target,rotation,3.)
    assert detail['mode']=='translation_fallback'
    assert detail['full_rigid_maximum_atom_step']>3.
    assert np.linalg.norm(moved-atoms,axis=-1).max()<=3.
    np.testing.assert_allclose(
        np.linalg.norm(atoms[:,None]-atoms[None,:],axis=-1),
        np.linalg.norm(moved[:,None]-moved[None,:],axis=-1),
    )

def lhd_fixture(name):
    z=np.load(DATA/(name+'.npz'),allow_pickle=False)
    f={k:torch.from_numpy(z[k].copy()) for k in z.files if k!='coordinates'}
    return torch.from_numpy(z['coordinates'].copy()),f

@pytest.mark.parametrize('name',['lhd_locked','lhd_mobile'])
def test_actual_lhd_clashes_repaired_with_fixed_atoms_rng_and_proline_rings(name):
    x,f=lhd_fixture(name);rng=torch.random.get_rng_state().clone()
    y,d=repair_native_covalent_geometry(x,f,projector=lambda value:value)
    assert d['applied'] and d['absolute_backbone_passed']
    assert interface_backbone_geometry_guard(x,f)(y)['candidate_geometry_passed']
    assert torch.equal(x[:,f['is_motif_atom_with_fixed_coord']],y[:,f['is_motif_atom_with_fixed_coord']])
    assert torch.equal(rng,torch.random.get_rng_state())
    assert d['maximum_atom_step']<=3.
    assert d['proline_ring_checks']
    assert d['final_identity_geometry']['allheavy_pair_regression_count']==0
    assert not d['final_identity_geometry']['sidechain_regressions']
    assert all(abs(v-1.47)<=.1 for row in d['proline_ring_checks'] for v in row['N_CD_lengths'])

@pytest.mark.parametrize('name',['d3_healthy','quotient_healthy'])
def test_actual_healthy_other_symmetry_fixtures_remain_bitwise_unchanged(name):
    x,f=fixture(name);y,d=repair_native_covalent_geometry(x,f,projector=lambda value:value)
    assert torch.equal(x,y) and not d['applied'] and d['absolute_backbone_passed']

def test_actual_cylindrical_native_tensor_without_prediction_is_rejected():
    z=np.load(DATA/'cyl_features.npz',allow_pickle=False)
    f={k:torch.from_numpy(z[k].copy()) for k in z.files if k!='metadata_json'}
    f.update(json.loads(bytes(z['metadata_json']).decode()));f['sym_transform']={int(k):tuple(torch.as_tensor(part) for part in v) for k,v in f['sym_transform'].items()}
    z=np.load(DATA/'cyl_pre_finalize.npz',allow_pickle=False);m=json.loads(bytes(z['metadata_json']).decode())
    x=torch.from_numpy(z['coordinates_storage'].copy()).view(getattr(torch,m['dtype'].split('.')[-1])).reshape(m['shape'])
    sampler=SampleDiffusionWithSymmetry(allow_realignment=False,symmetry_state_mode='orbit_average',symmetry_noise_mode='coupled',gamma_0=.6)
    cylinder=sampler._cylindrical_projector(f,x)
    def project(value):return cylinder.project(project_symmetry_orbit_average(value,f,partial_diffusion=True))
    topology=build_scaffold_core_topology(f,f['is_motif_atom_with_fixed_coord']);guard=scaffold_geometry_guard(x,topology,ScaffoldCoreGuidanceConfig())
    y,d=repair_native_covalent_geometry(x,f,projector=project,candidate_validator=guard)
    assert torch.equal(x,y) and not d['applied']
    assert d['reason']=='final_output_identity_unresolved'

def test_new_fallback_cannot_bypass_task_guard():
    x,f=lhd_fixture('lhd_mobile')
    y,d=repair_native_covalent_geometry(x,f,projector=lambda value:value,candidate_validator=lambda value:{'accepted':False})
    assert torch.equal(x,y) and d['reason']=='task_guard_rejected'

def test_new_fallback_rechecks_the_actual_projected_coordinates():
    x,f=lhd_fixture('lhd_locked')
    def broken(value):
        y=value.clone();idx=torch.nonzero(~f['is_motif_atom_with_fixed_coord']).flatten()[0];y[:,idx]+=torch.tensor([5.,0,0]);return y
    y,d=repair_native_covalent_geometry(x,f,projector=broken)
    assert torch.equal(x,y) and not d['absolute_backbone_passed']
