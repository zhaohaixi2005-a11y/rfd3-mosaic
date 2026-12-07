from pathlib import Path
import json,numpy as np,pytest,torch
from rfd3.inference.symmetry.partial_cylindrical_conditioning import condition_partial_cylindrical_cas
from rfd3.model.inference_sampler import SampleDiffusionWithSymmetry
DATA=Path(__file__).parent/'covalent_geometry_fixtures'


def features():
    z=np.load(DATA/'cyl_features.npz');f={k:torch.from_numpy(z[k].copy()) for k in z.files if k!='metadata_json'};f.update(json.loads(bytes(z['metadata_json']).decode()));f['sym_transform']={int(k):tuple(torch.tensor(p) for p in v) for k,v in f['sym_transform'].items()};return f


def test_known_partial_CA_chart_keeps_rz_azimuth_free_runtime_masks_and_generation_noise():
    f=features();x=f['cylindrical_reference'].unsqueeze(0).clone();angle=.9;rotation=torch.tensor([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]],dtype=x.dtype);x=x@rotation.T
    active=f['is_ca']&f['is_motif_atom_with_fixed_seq']&f['cylindrical_keep_mask'].any(-1)
    x[:,~active]=torch.arange(int((~active).sum())*3,dtype=x.dtype).reshape(1,-1,3)/100
    prior={k:v.clone() for k,v in f.items() if isinstance(v,torch.Tensor)};rng=torch.random.get_rng_state().clone()
    y,network,d=condition_partial_cylindrical_cas(x,f)
    assert d['applicable'] and d['active_CA_atoms']==27
    assert torch.equal(x[:,~active],y[:,~active]) and torch.equal(rng,torch.random.get_rng_state())
    for k,v in prior.items():assert torch.equal(f[k],v),k
    assert not f['is_motif_atom_with_fixed_coord'].any()
    assert network['is_motif_atom_with_fixed_coord'].sum()==27
    assert not network['is_motif_token_with_fully_fixed_coord'].any()
    assert all(g['maximum_free_azimuth_change_radians']>.5 for g in d['groups'])
    target=f['cylindrical_reference'];torch.testing.assert_close(torch.linalg.vector_norm(y[0,active,:2],dim=-1),torch.linalg.vector_norm(target[active,:2],dim=-1),atol=1e-5,rtol=0)
    torch.testing.assert_close(y[0,active,2],target[active,2],atol=1e-5,rtol=0)
    assert [g['symmetry_reused'] for g in d['groups']]==[False,True,True]


def test_no_partial_constraints_remains_same_objects_and_experiment_default_off():
    f=features();f=dict(f);f['cylindrical_keep_mask']=torch.zeros_like(f['cylindrical_keep_mask']);x=f['cylindrical_reference'].unsqueeze(0)
    y,network,d=condition_partial_cylindrical_cas(x,f)
    assert y is x and network is f and not d['applicable']
    assert not SampleDiffusionWithSymmetry(allow_realignment=False,symmetry_state_mode='orbit_average',symmetry_noise_mode='coupled',gamma_0=.6).enable_partial_cylindrical_network_conditioning


def test_experimental_shared_conditioning_cannot_silently_mix_batches():
    f=features();x=f['cylindrical_reference'].unsqueeze(0).repeat(2,1,1)
    with pytest.raises(ValueError,match='one diffusion batch'):condition_partial_cylindrical_cas(x,f)
