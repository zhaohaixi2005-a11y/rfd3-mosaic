"""Check the exact dense pair formulas on full and partial motif tokens."""

import unittest
from types import SimpleNamespace

import torch
from rfd3.model.layers.blocks import PositionPairDistEmbedder, SinusoidalDistEmbed
from rfd3.model.layers.drag_refresh import DnDragRefresh
from rfd3.model.layers.encoders import TokenInitializer
from rfd3.model.layers.representative_attention import StaticAtomPairBiasCache
from torch import nn


class DnRefreshTest(unittest.TestCase):
    @torch.inference_mode()
    def test_multiple_moves_match_dense_including_partial_tokens(self):
        torch.manual_seed(13)
        net = TokenInitializer.__new__(TokenInitializer)
        nn.Module.__init__(net)
        net.motif_pos_embedder = SinusoidalDistEmbed(8)
        net.ref_pos_embedder = PositionPairDistEmbedder(8, embed_frame=False)
        for name in (
            "process_single_l",
            "process_single_m",
            "process_z",
            "process_pll",
            "project_pll",
        ):
            setattr(net, name, nn.Linear(8, 8, bias=False))
        net.pair_mlp = nn.Sequential(nn.ReLU(), nn.Linear(8, 8))
        net.use_chunked_pll = False
        net.atom_transformer = None
        net.eval()
        tok = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4])
        f = {
            "atom_to_token_map": tok,
            "ref_pos": torch.randn(12, 3),
            "ref_space_uid": tok,
            "motif_pos": torch.randn(12, 3),
            "is_motif_atom_with_fixed_seq": torch.rand(12) > 0.3,
        }
        c, z = torch.randn(12, 8), torch.randn(5, 5, 8)

        def dense():
            pairs = net._dense_atom_pairs(f, c, z, tok)
            return {
                "P_LL": pairs,
                "Z_II": z + net._pool_atom_pairs(pairs, tok),
                "C_L": c,
            }

        for indices in ([2, 3, 4, 7, 8], [0, 4, 8, 11], [0, 5]):
            fixed = torch.zeros(12, dtype=torch.bool)
            fixed[indices] = True
            f["is_motif_atom_with_fixed_coord"] = fixed
            cache = DnDragRefresh(net)
            net._dense_atom_pairs(f, c, z, tok, cache)
            cache.outputs = dense()
            initial = cache.outputs["P_LL"].clone()
            for move in range(3):
                f["motif_pos"][fixed] += torch.randn(len(indices), 3)
                actual = cache(f)
                expected = dense()
                for key in expected:
                    torch.testing.assert_close(
                        actual[key], expected[key], atol=2e-6, rtol=1e-5
                    )
                self.assertFalse(torch.equal(initial, actual["P_LL"]))
                self.assertEqual(cache.refreshes, move + 1)
            with self.assertRaisesRegex(ValueError, "dense evaluation"):
                net.train()
                cache(f)
            net.eval()

    @torch.inference_mode()
    def test_neighbour_cache_reuses_only_static_keys(self):
        from rfd3.model.layers.block_utils import (
            SequenceNeighbourCache,
            create_attention_indices,
        )

        for chains in (3, 4, 6):
            n = chains * 12
            f = {
                "atom_to_token_map": torch.arange(n),
                "_mosaic_orbit_attention": True,
                "asym_id": torch.arange(chains).repeat_interleave(12),
                "unindexing_pair_mask": torch.zeros(n, n, dtype=torch.bool),
            }
            cache = SequenceNeighbourCache()

            def compare():
                x = torch.randn(1, n, 3)
                actual = create_attention_indices(
                    dict(f, _sequence_neighbour_cache=cache), 12, 1, X_L=x
                )
                expected = create_attention_indices(f, 12, 1, X_L=x)
                self.assertTrue(torch.equal(actual, expected))
                return actual

            self.assertFalse(torch.equal(compare(), compare()))
            self.assertEqual((cache.hits, cache.misses), (1, 1))
            f["unindexing_pair_mask"][1, 2] = True
            compare()
            self.assertEqual(cache.misses, 2)
            f["asym_id"][0] = 1
            compare()
            self.assertEqual(cache.misses, 3)

    def test_pair_bias_block_refresh_and_external_mutation(self):
        for context in (torch.inference_mode, torch.no_grad):
            layer = nn.Module()
            layer.to_b = nn.Linear(8, 4, bias=False)
            layer.eval()
            with context():
                pairs = torch.randn(18, 18, 8)
                cache = StaticAtomPairBiasCache()
                ids = torch.tensor([1, 3, 9, 14])
                cache.project(layer, pairs)
                for step in range(4):
                    cache.replace_block(pairs, ids, torch.randn(4, 4, 8))
                    torch.testing.assert_close(
                        cache.project(layer, pairs), layer.to_b(pairs)
                    )
                self.assertEqual(cache.block_updates, 4)
                self.assertEqual(cache.misses, 1)
                layer.to_b.weight.add_(1)
                cache.replace_block(pairs, ids, torch.randn(4, 4, 8))
                torch.testing.assert_close(
                    cache.project(layer, pairs), layer.to_b(pairs)
                )
                self.assertEqual(cache.misses, 2)
                if context is torch.no_grad:
                    pairs.add_(0.1)
                    cache.replace_block(pairs, ids, torch.randn(4, 4, 8))
                    torch.testing.assert_close(
                        cache.project(layer, pairs), layer.to_b(pairs)
                    )
                    self.assertEqual(cache.misses, 3)

    def test_incompatible_initializers_use_dense_path(self):
        layer = SimpleNamespace(features={"ref_pos": 3})
        model = SimpleNamespace(
            atom_transformer=None,
            use_chunked_pll=False,
            atom_1d_embedder_1=layer,
            atom_1d_embedder_2=layer,
            token_1d_embedder=layer,
        )
        self.assertTrue(DnDragRefresh.supported(model))
        model.atom_transformer = object()
        self.assertFalse(DnDragRefresh.supported(model))
        model.atom_transformer = None
        layer.features["motif_pos"] = 3
        self.assertFalse(DnDragRefresh.supported(model))
