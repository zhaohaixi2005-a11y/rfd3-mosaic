"""Exercise RFD3.forward -> wrapper -> real sampler up to the denoiser call.

The learned initializer/denoiser are spies: this proves execution wiring and
immutable task features, not checkpoint predictions or structural quality.
"""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from rfd3.model.RFD3 import RFD3
from rfd3.model.inference_sampler import ConditionalDiffusionSampler
from test_partial_cylindrical_conditioning import features


class DenoiserReached(RuntimeError):
    pass


def run_forward(enabled=None):
    f=features()
    before={k:v.clone() for k,v in f.items() if isinstance(v,torch.Tensor)}
    initializer_calls=[]
    observed={}

    def initializer(view):
        initializer_calls.append(view)
        return {"initializer_generation":len(initializer_calls)}

    def denoiser(**kwargs):
        observed.update(kwargs)
        observed["X_noisy_L"]=kwargs["X_noisy_L"].clone()
        raise DenoiserReached("real sampler reached its denoiser")

    config=dict(kind="symmetry",gamma_0=.6,num_timesteps=2,
                allow_realignment=False,symmetry_state_mode="orbit_average",
                symmetry_noise_mode="coupled",
                fixed_motif_finalization_mode="motif_precedence",
                preserve_fixed_motif_during_symmetry=True,
                require_motif_constraint_groups=True,
                generated_polymer_continuity_target_ca_distance=3.8,
                generated_polymer_continuity_tolerance=.5)
    if enabled is not None:
        config["enable_partial_cylindrical_network_conditioning"]=enabled
    sampler=ConditionalDiffusionSampler(**config)
    model=SimpleNamespace(training=False,inference_sampler=sampler,
                          token_initializer=initializer,diffusion_module=denoiser,
                          use_classifier_free_guidance=False)
    torch.manual_seed(960)
    with torch.no_grad(),pytest.raises(DenoiserReached):
        RFD3.forward(model,{"f":f},f["motif_pos"].unsqueeze(0).clone())
    for key,value in before.items():
        assert torch.equal(f[key],value),key
    return f,initializer_calls,observed,torch.random.get_rng_state().clone()


@pytest.mark.parametrize("enabled",[False,True])
def test_actual_wrapper_reaches_denoiser_with_expected_initializer_refresh(enabled):
    f,calls,observed,_=run_forward(enabled)
    assert calls[0] is f
    assert len(calls)==(2 if enabled else 1)
    assert observed["initializer_generation"]==len(calls)
    assert observed["f"] is calls[-1]
    if enabled:
        active=f["is_ca"]&f["is_motif_atom_with_fixed_seq"]&f["cylindrical_keep_mask"].any(-1)
        assert observed["f"]["is_motif_atom_with_fixed_coord"].sum()==27
        assert not observed["f"]["is_motif_token_with_fully_fixed_coord"].any()
        assert torch.equal(observed["f"]["motif_pos"][active],observed["X_noisy_L"][0,active])
        torch.testing.assert_close(torch.linalg.vector_norm(observed["X_noisy_L"][0,active,:2],dim=-1),torch.linalg.vector_norm(f["cylindrical_reference"][active,:2],dim=-1),atol=1e-5,rtol=0)
        torch.testing.assert_close(observed["X_noisy_L"][0,active,2],f["cylindrical_reference"][active,2],atol=1e-5,rtol=0)
        reference=f["cylindrical_reference"][active].numpy()
        actual=observed["X_noisy_L"][0,active].numpy()
        angles=np.angle(np.exp(1j*(np.arctan2(actual[:,1],actual[:,0])-np.arctan2(reference[:,1],reference[:,0]))))
        assert abs(angles).max()>1e-3


def test_default_off_matches_explicit_off_at_real_denoiser_boundary():
    _,default_calls,default,default_rng=run_forward()
    _,off_calls,off,off_rng=run_forward(False)
    assert len(default_calls)==len(off_calls)==1
    assert torch.equal(default["X_noisy_L"],off["X_noisy_L"])
    assert torch.equal(default_rng,off_rng)


def test_on_preserves_generated_noise_rng_and_original_hard_masks():
    off_f,_,off,off_rng=run_forward(False)
    on_f,_,on,on_rng=run_forward(True)
    active=off_f["is_ca"]&off_f["is_motif_atom_with_fixed_seq"]&off_f["cylindrical_keep_mask"].any(-1)
    assert torch.equal(off["X_noisy_L"][:,~active],on["X_noisy_L"][:,~active])
    assert torch.equal(off_rng,on_rng)
    for key in ["is_motif_atom_with_fixed_coord","is_motif_atom_with_fixed_seq",
                "cylindrical_keep_mask","cylindrical_reference","cylindrical_axis"]:
        assert torch.equal(off_f[key],on_f[key]),key
    assert not on_f["is_motif_atom_with_fixed_coord"].any()
