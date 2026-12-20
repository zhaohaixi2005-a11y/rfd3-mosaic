"""Rectangular representative-query attention using the existing trained weights."""

import torch


class StaticAtomPairBiasCache:
    """One run's initializer P_LL projections, in eval only.

    This cache must never receive time-dependent token pair features. Normal
    tensor/weight mutations invalidate entries; inference tensors have no version
    counter and require explicit block replacement or invalidation. Keeping the
    tensor itself prevents allocator-address reuse from producing a false hit.
    """

    def __init__(self):
        self.entries = {}
        self.hits = self.misses = self.block_updates = 0

    @staticmethod
    def _signature(module, pairs):
        if module.training or torch.is_grad_enabled():
            raise ValueError(
                "Static atom pair-bias caching requires eval and no gradients"
            )
        try:
            version = pairs._version
        except RuntimeError:  # torch.inference_mode tensors
            version = None
        autocast = torch.is_autocast_enabled(pairs.device.type)
        return (
            version,
            id(module.to_b.weight),
            module.to_b.weight._version,
            pairs.dtype,
            pairs.device,
            autocast,
            torch.get_autocast_dtype(pairs.device.type) if autocast else None,
        )

    def replace_block(self, pairs, atoms, block):
        """Replace a private initializer block and its pointwise projections.

        Validate versions before writing. Drop stale entries and re-key after
        the write, since ordinary tensors increment their version in place.
        """
        if torch.is_grad_enabled() or pairs.ndim != 3:
            raise ValueError("Block refresh requires unbatched inference pairs")
        current = {
            layer: bias
            for layer, (source, signature, bias) in self.entries.items()
            if source is pairs and signature == self._signature(layer, pairs)
        }
        self.entries.clear()
        index = (atoms[:, None], atoms)
        pairs[index] = block
        for layer, bias in current.items():
            bias[index] = layer.to_b(block)
            self.entries[layer] = (pairs, self._signature(layer, pairs), bias)
            self.block_updates += 1

    def project(self, module, pairs):
        signature = self._signature(module, pairs)
        entry = self.entries.get(module)
        if entry is None or entry[0] is not pairs or entry[1] != signature:
            entry = (pairs, signature, module.to_b(pairs))
            self.entries[module] = entry
            self.misses += 1
        else:
            self.hits += 1
        return entry[2]

    def diagnostics(self):
        return {
            "hits": self.hits,
            "misses": self.misses,
            "block_updates": self.block_updates,
            "projected_bias_bytes": sum(
                e[2].numel() * e[2].element_size() for e in self.entries.values()
            ),
        }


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
    projected_bias=None,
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
        bias = (
            module.to_b(pair_rows)
            if projected_bias is None
            else projected_bias[query_indices]
            if projected_bias.ndim == 3
            else projected_bias[:, query_indices]
        )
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
        scores = (scores + bias.permute(0, 3, 1, 2)).masked_fill(
            ~mask[:, None], float("-inf")
        )
        output = (
            (scores.softmax(-1) @ vh).transpose(1, 2).reshape(batch, queries, channels)
        )
        output = module.to_o(output * module.to_g(selected))
        if conditioning is not None:
            output = output * module.linear_output_project(
                conditioning[:, query_indices]
            )
        return output
    if projected_bias is not None:
        batch = torch.arange(states.shape[0], device=states.device)[:, None, None]
        rows = query_indices[None, :, None]
        bias = (
            projected_bias[rows, neighbours]
            if projected_bias.ndim == 3
            else projected_bias[batch, rows, neighbours]
        )
    elif chunked_pairwise_embedder is not None and pairs is None:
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
    if projected_bias is None:
        bias = module.to_b(pair_rows)
    output = sparse_pairbias_attention(
        Q=q,
        K=k,
        V=v,
        B=bias,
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
