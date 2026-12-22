import unittest

import torch
from rfd3.model.layers.block_utils import (
    create_attention_indices,
    get_mosaic_inter_chain_indices,
    get_sparse_attention_indices,
)


class InterChainAttentionTestCase(unittest.TestCase):
    @staticmethod
    def _five_chain_case(atoms_per_chain: int = 10):
        chain_id = torch.arange(5).repeat_interleave(atoms_per_chain)
        atom_count = len(chain_id)
        coordinates = torch.arange(
            atom_count,
            dtype=torch.float32,
        ).reshape(1, atom_count, 1)
        coordinates = torch.cat(
            [coordinates, torch.zeros((1, atom_count, 2))],
            dim=-1,
        )
        distances = torch.cdist(coordinates, coordinates)
        token_index = torch.arange(atom_count)
        base_mask = torch.ones(
            (atom_count, atom_count),
            dtype=torch.bool,
        )
        return chain_id, distances, token_index, base_mask

    def test_every_query_receives_only_inter_chain_reserved_keys(self):
        chain_id, distances, token_index, base_mask = self._five_chain_case()

        indices = get_mosaic_inter_chain_indices(
            token_index,
            distances,
            n_seq_neighbours=1,
            k_intra=4,
            k_inter=3,
            chain_id=chain_id,
            base_mask=base_mask,
        )

        reserved = indices[0, :, -3:]
        query_chains = chain_id.unsqueeze(-1)
        self.assertTrue(torch.all(chain_id[reserved] != query_chains))

    def test_small_attention_budget_remains_valid_for_many_chains(self):
        chain_id, _, token_index, _ = self._five_chain_case(atoms_per_chain=2)
        atom_count = len(chain_id)
        features = {
            "atom_to_token_map": token_index,
            "_mosaic_orbit_attention": True,
            "asym_id": chain_id,
            "unindexing_pair_mask": torch.zeros(
                (atom_count, atom_count),
                dtype=torch.bool,
            ),
        }
        coordinates = torch.randn((1, atom_count, 3))

        indices = create_attention_indices(
            features,
            n_attn_keys=8,
            n_attn_seq_neighbours=1,
            X_L=coordinates,
        )

        self.assertEqual(tuple(indices.shape), (1, atom_count, 8))
        reserved = indices[0, :, -7:]
        self.assertTrue(torch.all(chain_id[reserved] != chain_id.unsqueeze(-1)))


class BatchedInterChainEquivalenceTests(unittest.TestCase):
    @staticmethod
    def reference_reserved(distances, chains, mask, budget):
        batch, length, _ = distances.shape
        result = torch.empty(
            batch, length, budget, dtype=torch.long, device=distances.device
        )
        for b in range(batch):
            for i in range(length):
                candidates = torch.where((chains != chains[i]) & mask[i])[0]
                count = min(budget, len(candidates))
                if count:
                    selected = candidates[
                        distances[b, i, candidates].topk(count, largest=False).indices
                    ]
                    result[b, i] = selected[
                        torch.arange(budget, device=distances.device) % count
                    ]
                else:
                    result[b, i] = i
        return result

    def check_case(self, device, tied=False, budget=7, length=43):
        torch.manual_seed(293)
        chains = (torch.arange(length, device=device) % 5) * 3 + 7
        tokens = torch.arange(length, device=device)
        distances = torch.rand(2, length, length, device=device)
        if tied:
            distances = (distances * 4).floor()
        mask = torch.rand(length, length, device=device) > 0.25
        mask[0] = False
        mask[1] = False
        mask[1, 2] = True
        mask[2] = False
        mask[2, 0] = True
        mask[2, 1] = True
        expected = self.reference_reserved(distances, chains, mask, budget)
        actual = get_mosaic_inter_chain_indices(
            tokens, distances, 0, 3, budget, chains, mask
        )
        torch.testing.assert_close(actual[..., -budget:], expected, rtol=0, atol=0)
        intra = get_sparse_attention_indices(tokens, distances, 0, 3, chains, mask)
        torch.testing.assert_close(actual[..., :3], intra, rtol=0, atol=0)

    def test_masks_padding_and_multiple_batches_cpu(self):
        self.check_case("cpu")

    def test_exact_tie_decisions_cpu(self):
        self.check_case("cpu", tied=True)

    def test_budget_above_atom_count_cpu(self):
        self.check_case("cpu", budget=16, length=9)

    def test_across_query_chunk_boundary_cpu(self):
        self.check_case("cpu", length=270)

    def test_zero_interchain_budget(self):
        chains, distances, tokens, mask = InterChainAttentionTestCase._five_chain_case()
        actual = get_mosaic_inter_chain_indices(
            tokens, distances, 1, 4, 0, chains, mask
        )
        expected = get_sparse_attention_indices(tokens, distances, 1, 4, chains, mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_c3_route_unchanged(self):
        from unittest.mock import patch

        from rfd3.model.layers import block_utils

        tokens = torch.arange(30)
        chains = torch.arange(3).repeat_interleave(10)
        xyz = torch.randn(1, 30, 3)
        f = {
            "atom_to_token_map": tokens,
            "_mosaic_orbit_attention": True,
            "asym_id": chains,
            "unindexing_pair_mask": torch.zeros(30, 30, dtype=torch.bool),
        }
        with patch.object(
            block_utils,
            "get_mosaic_inter_chain_indices",
            side_effect=AssertionError("C3 entered Dn branch"),
        ):
            actual = create_attention_indices(f, 8, 1, X_L=xyz)
        expected = get_sparse_attention_indices(
            tokens,
            torch.cdist(xyz, xyz),
            1,
            8,
            chains,
            torch.ones(30, 30, dtype=torch.bool),
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA needed")
    def test_cuda_equivalence_and_ties(self):
        self.check_case("cuda")
        self.check_case("cuda", tied=True)
        self.check_case("cuda", budget=16, length=9)
        self.check_case("cuda", length=270)


if __name__ == "__main__":
    unittest.main()
