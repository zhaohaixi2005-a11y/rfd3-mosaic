"""Dependency correctness, actual query pruning and geometry for padded Mosaic."""

import copy
from dataclasses import replace

import pytest
import torch
from rfd3.inference.symmetry.representative_monomer import build_representative_monomer
from rfd3.model import batched_denoiser, batched_representative
from rfd3.model.mosaic_acceleration import MosaicDenoiser, network_autocast
from rfd3_batch_fixtures import tiny_model
from test_mosaic_acceleration import c3_example


def setup_case(blocks=3, d=1, bf16=False):
    model = tiny_model(bf16=bf16)
    decoder = model.diffusion_module.decoder
    decoder.upcast = torch.nn.ModuleList(
        [copy.deepcopy(decoder.upcast[0]) for _ in range(blocks)]
    )
    decoder.atom_transformer = torch.nn.ModuleList(
        [copy.deepcopy(decoder.atom_transformer[0]) for _ in range(blocks)]
    )
    decoder.n_blocks = blocks
    ex = c3_example()
    f, x = ex["feats"], ex["coord_atom_lvl_to_be_noised"].expand(d, -1, -1).clone()
    x = x + torch.randn_like(x) * 0.3  # break coordinate ties and initial symmetry
    context = replace(
        build_representative_monomer(f, x), hidden_policy="decoder_dependencies"
    )
    return model, f, x, context


@pytest.mark.parametrize("blocks,d", [(1, 1), (3, 1), (3, 3)])
def test_pruned_padded_matches_legacy_consumed_dependencies_and_refresh(blocks, d):
    model, f, x, context = setup_case(blocks, d)
    adapter = MosaicDenoiser(
        model.diffusion_module, f, x, backend="padded", precision="32-true"
    )
    with torch.no_grad():
        init = model.token_initializer(f)
        for refresh in (False, True):
            if refresh:
                f["motif_pos"][0] += 4
                changed = model.token_initializer(f)
                init["P_LL"].copy_(changed["P_LL"])
                init["Z_II"] = changed["Z_II"]
            args = dict(
                X_noisy_L=x,
                t=torch.ones(d),
                f=f,
                n_recycle=2,
                representative_context=context,
                **init,
            )
            expected = model.diffusion_module(**args)
            actual = adapter(**args)
            for key in ("X_L", "sequence_logits_I"):
                torch.testing.assert_close(
                    actual[key], expected[key], rtol=3e-5, atol=3e-5
                )
            if not refresh:
                before = actual["X_L"].clone()
        assert not torch.equal(before, actual["X_L"])
    assert adapter.padded_pruning_diagnostics["decoder_query_atoms_per_block"] == [
        24
    ] * (blocks - 1) + [8]


@pytest.mark.parametrize("precision", ["32-true", "bf16-mixed"])
def test_query_shapes_and_dense_padded_representative_oracle(precision, monkeypatch):
    model, f, x, context = setup_case(bf16=precision == "bf16-mixed")
    adapter = MosaicDenoiser(
        model.diffusion_module, f, x, backend="padded", precision=precision
    )
    observed = {"query": [], "key": [], "ffn": [], "head": []}
    handles = []
    last = model.diffusion_module.decoder.atom_transformer[-1]
    for name, layer in [
        ("query", last.attention_pair_bias.to_q),
        ("key", last.attention_pair_bias.to_k),
        ("ffn", last.transition_block),
        ("head", model.diffusion_module.to_r_update),
    ]:
        handles.append(
            layer.register_forward_pre_hook(
                lambda _, args, name=name: observed[name].append(args[0].shape[-2])
            )
        )
    with torch.no_grad(), network_autocast(precision, x.device):
        init = model.token_initializer(f)
    args = dict(
        X_noisy_L=x,
        t=torch.ones(1),
        f=f,
        n_recycle=3,
        representative_context=context,
        **init,
    )
    with torch.no_grad():
        actual = adapter(**args)
        for handle in handles:
            handle.remove()
        original = batched_denoiser.transformer_block

        def dense(*args, **kwargs):
            kwargs.pop("query_indices", None)
            return original(*args, **kwargs)

        monkeypatch.setattr(batched_denoiser, "transformer_block", dense)
        expected = adapter(**args)
    assert observed == {
        "query": [8] * 3,
        "key": [24] * 3,
        "ffn": [8] * 3,
        "head": [8] * 3,
    }
    for key in ("X_L", "sequence_logits_I"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-5)
    assert actual["X_L"].dtype == torch.float32
    for ids, _, rotation, translation in context.copies:
        torch.testing.assert_close(
            actual["X_L"][:, ids],
            actual["X_L"][:, context.atoms] @ rotation.T + translation,
            rtol=0,
            atol=2e-5,
        )


def test_compiled_fullgraph_pruned_matches_eager():
    model, f, x, context = setup_case(blocks=2)
    adapter = MosaicDenoiser(
        model.diffusion_module, f, x, backend="padded", precision="32-true"
    )
    with torch.no_grad():
        init = model.token_initializer(f)
        args = dict(
            X_noisy_L=x,
            t=torch.ones(1),
            f=f,
            n_recycle=2,
            representative_context=context,
            **init,
        )
        expected = adapter(**args)
        model.diffusion_module.forward_batched = torch.compile(
            model.diffusion_module.forward_batched, backend="eager", fullgraph=True
        )
        actual = adapter(**args)
    for key in ("X_L", "sequence_logits_I"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_fp32_orbit_expansion_with_nonidentity_master_and_permuted_storage():
    _, f, x, context = setup_case()
    permutation = torch.randperm(context.atom_count)
    copies = tuple(
        (permutation[atoms], tokens, r, torch.tensor([0.3, -1.7, 2.1]))
        for atoms, tokens, r, _ in context.copies
    )
    context = replace(
        context,
        atoms=copies[1][0],
        tokens=copies[1][1],
        copies=copies,
        master_transform=copies[1][2:],
    )
    tensors = batched_representative.prepare_representative(context, decoder_blocks=2)
    master = torch.randn(2, len(context.atoms), 3) * 12
    expected = context.expand_coordinates(master)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = batched_representative.expand_coordinates(master[None], tensors)[0]
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-6)


def test_adapter_rejects_unsupported_policy_and_topology_change():
    model, f, x, context = setup_case()
    adapter = MosaicDenoiser(
        model.diffusion_module, f, x, backend="padded", precision="32-true"
    )
    with torch.no_grad():
        args = dict(
            X_noisy_L=x, t=torch.ones(1), f=f, n_recycle=1, **model.token_initializer(f)
        )
        with pytest.raises(ValueError, match="decoder_dependencies"):
            adapter(
                **args, representative_context=replace(context, hidden_policy="copy")
            )
        adapter(**args, representative_context=context)
        with pytest.raises(ValueError, match="topology changed"):
            adapter(**args, representative_context=None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel validation")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_rectangular_attention_matches_tensor_reference(dtype):
    from rfd3.model.kernel_ops import padded_attention

    torch.manual_seed(77)
    b, d, nq, nk, c, h, slots = 2, 3, 5, 13, 16, 2, 4
    device = "cuda"
    q = torch.randn(b, d, nq, c, device=device, dtype=dtype)
    k = torch.randn(b, d, nk, c, device=device, dtype=dtype)
    v = torch.randn_like(k)
    gate = torch.randn_like(q)
    bias = torch.randn(b, d, nq, slots, h, device=device, dtype=dtype)
    indices = torch.randint(nk, (b, d, nq, slots), device=device)
    indices[..., 1] = indices[..., 0]  # duplicate slots must retain multiplicity
    valid = torch.ones_like(indices, dtype=torch.bool)
    valid[:, :, 0] = False  # empty query row
    batch = torch.arange(b, device=device)[:, None, None, None]
    diffusion = torch.arange(d, device=device)[None, :, None, None]
    kg = k[batch, diffusion, indices].unflatten(-1, (h, c // h))
    vg = v[batch, diffusion, indices].unflatten(-1, (h, c // h))
    logits = (q.unflatten(-1, (h, c // h)).unsqueeze(-3) * kg).sum(-1) / (
        c // h
    ) ** 0.5 + bias
    from rfd3.model.layers.batched import masked_softmax

    probability = masked_softmax(
        logits.transpose(-1, -2), valid.unsqueeze(-2)
    ).transpose(-1, -2)
    expected = (probability[..., None] * vg).sum(-3).flatten(-2) * gate
    actual = padded_attention(q, k, v, bias, indices, valid, gate, h)
    assert actual.shape == q.shape
    torch.testing.assert_close(
        actual,
        expected,
        atol=3e-5 if dtype == torch.float32 else 0.032,
        rtol=3e-5 if dtype == torch.float32 else 0.02,
    )
    compiled = torch.compile(padded_attention, fullgraph=True)
    torch.testing.assert_close(
        compiled(q, k, v, bias, indices, valid, gate, h), actual, atol=0, rtol=0
    )
