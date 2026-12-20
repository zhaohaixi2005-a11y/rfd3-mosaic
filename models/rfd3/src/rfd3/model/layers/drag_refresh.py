"""Run-local updates for the dense Cn and Dn initializer during rigid drag."""

import torch


class DnDragRefresh:
    """Reuse only entries outside the motif-pair mask in a single trajectory.

    The standard initializer has no atom transformer. Its 1D inputs and
    pre-pooling token features are independent of motif_pos. Each move
    therefore changes only fixed x fixed atom pairs and their token pairs.
    Always repool whole tokens, including nonfixed atoms in partial tokens.
    Outputs are private mutable scratch space owned by a single sampler run.
    """

    def __init__(self, initializer):
        self.initializer = initializer
        self.outputs = None
        self.refreshes = 0
        self.pair_bias_cache = None

    @staticmethod
    def supported(initializer):
        if initializer.use_chunked_pll or initializer.atom_transformer is not None:
            return False
        dynamic = {"motif_pos", "motif_constraint_target_coordinates"}
        return all(
            dynamic.isdisjoint(layer.features)
            for layer in (
                initializer.token_1d_embedder,
                initializer.atom_1d_embedder_1,
                initializer.atom_1d_embedder_2,
            )
        )

    def __call__(self, f):
        self.outputs = self.initializer(f, drag_cache=self)
        return self.outputs

    def capture(self, f, z_before_pool, projections):
        atom_tokens = f["atom_to_token_map"].long()
        fixed = f["is_motif_atom_with_fixed_coord"].bool()
        selected = torch.zeros(
            z_before_pool.shape[0], dtype=torch.bool, device=fixed.device
        )
        selected[atom_tokens[fixed]] = True
        self.atoms = torch.where(selected[atom_tokens])[0]
        self.tokens, self.local_tokens = torch.unique(
            atom_tokens[self.atoms], sorted=True, return_inverse=True
        )
        self.base_z = z_before_pool
        # Slice after projection to keep the original GEMM dimensions.
        left, right, token_pairs = projections
        self.projections = (
            left[self.atoms],
            right[self.atoms],
            token_pairs[self.tokens[:, None], self.tokens],
        )
        self.features = {
            k: f[k][self.atoms]
            for k in (
                "ref_space_uid",
                "ref_pos",
                "is_motif_atom_with_fixed_coord",
                "is_motif_atom_with_fixed_seq",
            )
        }

    def refresh(self, f):
        # Use current absolute coordinates, never accumulate rounded deltas.
        outputs = self.outputs
        fields = dict(self.features, motif_pos=f["motif_pos"][self.atoms])
        pairs = self.initializer._pairs_from_projections(
            fields, self.local_tokens, self.projections
        )
        if self.pair_bias_cache is None:
            outputs["P_LL"][self.atoms[:, None], self.atoms] = pairs
        else:
            self.pair_bias_cache.replace_block(outputs["P_LL"], self.atoms, pairs)
        # Keep the original reduction shape. Compact GEMMs can change the
        # summation order and amplify tiny differences over the trajectory.
        outputs["Z_II"] = self.base_z + self.initializer._pool_atom_pairs(
            outputs["P_LL"], f["atom_to_token_map"]
        )
        self.refreshes += 1
        return outputs
