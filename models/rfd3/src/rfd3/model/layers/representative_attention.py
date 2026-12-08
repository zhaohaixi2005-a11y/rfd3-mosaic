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
    full=False,
):
    from rfd3.model.layers.attention import sparse_pairbias_attention

    # Rectangular attention supports arbitrary query rows. Representative output
    # inference supplies all hidden rows so every neighbour updates each block.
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
    if full and pairs is not None:
        # Rectangular dense attention, with exactly the native neighbour mask.
        pair_rows = pairs[query_indices] if pairs.ndim == 3 else pairs[:, query_indices]
        bias = module.to_b(pair_rows)
        if bias.ndim == 3:
            bias = bias.unsqueeze(0).expand(states.shape[0], -1, -1, -1)
        batch, queries, channels = q.shape
        keys, heads = k.shape[1], module.n_head
        qh = q.reshape(batch, queries, heads, channels // heads).transpose(1, 2)
        kh = k.reshape(batch, keys, heads, channels // heads).transpose(1, 2)
        vh = v.reshape(batch, keys, heads, channels // heads).transpose(1, 2)
        scores = (qh @ kh.transpose(-1, -2)) / (channels // heads) ** 0.5
        mask = torch.zeros((batch, queries, keys), device=q.device, dtype=torch.bool)
        mask.scatter_(-1, neighbours, True)
        scores = (scores + bias.permute(0, 3, 1, 2)).masked_fill(~mask[:, None], float('-inf'))
        output = (scores.softmax(-1) @ vh).transpose(1, 2).reshape(batch, queries, channels)
        output = module.to_o(output * module.to_g(selected))
        if conditioning is not None:
            output = output * module.linear_output_project(conditioning[:, query_indices])
        return output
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
