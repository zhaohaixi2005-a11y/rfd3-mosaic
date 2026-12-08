"""Rectangular representative-query attention using the existing trained weights."""

import torch


def attend_representative(
    module,
    states,
    conditioning,
    pairs,
    query_indices,
    indices,
    f,
    chunked_pairwise_embedder,
    initializer_outputs,
):
    from rfd3.model.layers.attention import sparse_pairbias_attention

    # Context K/V include all copies. Only Q/gating/output rows are evaluated
    # for the representative monomer. The enclosing transformer block broadcasts
    # its updated hidden states before the next block reads neighbour K/V.
    normalized = (
        module.ada_ln_1(states, conditioning)
        if conditioning is not None
        else module.ln_1(states)
    )
    selected = normalized[:, query_indices]
    q, k, v = module.to_q(selected), module.to_k(normalized), module.to_v(normalized)
    if module.kq_norm:
        q, k = module.ln_q(q), module.ln_k(k)
    neighbours = indices[:, query_indices]
    if chunked_pairwise_embedder is not None and pairs is None:
        pair_rows = chunked_pairwise_embedder.forward_queries(
            f,
            neighbours,
            initializer_outputs["C_L"],
            initializer_outputs["Z_II"],
            f["atom_to_token_map"],
            query_indices,
        )
    else:
        batch = torch.arange(states.shape[0], device=states.device)[:, None, None]
        rows = query_indices[None, :, None]
        if pairs.ndim == 3:
            pair_rows = pairs[rows, neighbours]
        elif pairs.ndim == 4:
            pair_rows = pairs[batch, rows, neighbours]
        else:
            raise ValueError("Expected full batched or unbatched pair features")
    output = sparse_pairbias_attention(
        Q=q,
        K=k,
        V=v,
        B=module.to_b(pair_rows),
        indices=neighbours,
        H=module.n_head,
        gather_bias=False,
        G=module.to_g(selected),
        full=False,
    )
    output = module.to_o(output)
    if conditioning is not None:
        output = output * module.linear_output_project(conditioning[:, query_indices])
    return output
