"""CPU contracts for the experimental query-only denoiser (not quality tests)."""

import math
import unittest
from dataclasses import replace

import torch
from rfd3.inference.symmetry.representative_monomer import (
    build_representative_monomer,
    decoder_query_dependencies,
)
from rfd3.model.inference_sampler import SampleDiffusionWithSymmetry
from rfd3.model.layers.attention import LocalAttentionPairBias
from rfd3.model.layers.blocks import LocalAtomTransformer
from rfd3.model.layers.chunked_pairwise import create_chunked_embedders


def features(order=3, size=4, master=0):
    count = order * size
    transforms = {}
    for index in range(order):
        a = 2 * math.pi * index / order
        rotation = torch.tensor(
            [
                [math.cos(a), -math.sin(a), 0.0],
                [math.sin(a), math.cos(a), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        center = torch.tensor([2.0, -3.0, 1.0])
        transforms[str(index)] = (rotation, center - rotation @ center)
    return {
        "symmetry_id": f"C{order}",
        "sym_transform": transforms,
        "sym_entity_id": torch.zeros(count, dtype=torch.long),
        "sym_transform_id": torch.arange(order).repeat_interleave(size),
        "is_sym_asu": torch.arange(order).repeat_interleave(size) == master,
        "sym_orbit_slot": torch.arange(size).repeat(order),
        "sym_orbit_slot_verified": torch.tensor(True),
        "atom_to_token_map": torch.arange(count),
        "asym_id": torch.arange(order).repeat_interleave(size),
        "is_protein": torch.ones(count, dtype=torch.bool),
        "is_ca": torch.ones(count, dtype=torch.bool),
        "ref_element": torch.zeros(count, dtype=torch.long),
        "is_motif_atom_with_fixed_coord": torch.zeros(count, dtype=torch.bool),
        "is_motif_atom_with_fixed_seq": torch.zeros(count, dtype=torch.bool),
        "is_motif_token_with_fully_fixed_coord": torch.zeros(count, dtype=torch.bool),
        "unindexing_pair_mask": torch.zeros(count, count, dtype=torch.bool),
    }


class RepresentativeMonomerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)

    def test_nonzero_master_and_permuted_atom_storage(self):
        f = features(master=2)
        permutation = torch.randperm(12)
        for name in (
            "sym_entity_id",
            "sym_transform_id",
            "is_sym_asu",
            "sym_orbit_slot",
            "atom_to_token_map",
            "is_ca",
            "ref_element",
            "is_motif_atom_with_fixed_coord",
            "is_motif_atom_with_fixed_seq",
        ):
            f[name] = f[name][permutation]
        context = build_representative_monomer(f, torch.zeros(2, 12, 3))
        master = torch.randn(2, 4, 3)
        expanded = context.expand_coordinates(master)
        torch.testing.assert_close(expanded[:, context.atoms], master)
        r, t = f["sym_transform"]["2"]
        canonical = (master - t) @ r
        for atoms, _, rotation, translation in context.copies:
            torch.testing.assert_close(
                expanded[:, atoms], canonical @ rotation.T + translation
            )
        logits = context.expand_tokens(torch.randn(2, 4, 32))
        for _, tokens, _, _ in context.copies:
            torch.testing.assert_close(logits[:, tokens], logits[:, context.tokens])

    def test_invalid_orbits_and_asymmetric_conditioning_rejected(self):
        for change in (
            lambda f: f.update(symmetry_id="D3"),
            lambda f: f["is_protein"].fill_(False),
            lambda f: f["is_motif_atom_with_fixed_coord"].__setitem__(5, True),
            lambda f: f["asym_id"].fill_(0),
        ):
            f = features()
            change(f)
            with self.assertRaises(ValueError):
                build_representative_monomer(f, torch.zeros(1, 12, 3))

    def test_attention_matches_selected_rows_and_uses_neighbour_context(self):
        for conditioned in (False, True):
            for batched_pairs in (False, True):
                with self.subTest(conditioned=conditioned, batched_pairs=batched_pairs):
                    layer = LocalAttentionPairBias(
                        16, 8 if conditioned else None, 4, 4
                    ).eval()
                    states = torch.randn(2, 12, 16)
                    cond = torch.randn(2, 12, 8) if conditioned else None
                    pairs = torch.randn(*((2,) if batched_pairs else ()), 12, 12, 4)
                    indices = torch.tensor([0, 2, 4, 5, 7, 9, 11]).expand(2, 12, 7)
                    query = torch.tensor([8, 3, 6, 1])
                    with torch.no_grad():
                        expected = layer(states, cond, pairs, indices=indices)[:, query]
                        actual = layer(
                            states, cond, pairs, indices=indices, query_indices=query
                        )
                        changed = states.clone()
                        changed[:, 11] += torch.randn(16) * 5
                        other = layer(
                            changed, cond, pairs, indices=indices, query_indices=query
                        )
                    torch.testing.assert_close(actual, expected)
                    with torch.no_grad():
                        rectangular_dense = layer(
                            states,
                            cond,
                            pairs,
                            indices=indices,
                            query_indices=query,
                            full=True,
                        )
                    torch.testing.assert_close(rectangular_dense, expected)
                    self.assertGreater((other - actual).abs().max().item(), 1e-5)

    def test_static_atom_pair_bias_cache_preserves_attention_and_invalidates(self):
        from rfd3.model.layers.representative_attention import StaticAtomPairBiasCache

        layer = LocalAttentionPairBias(16, 8, 4, 4).eval()
        states = torch.randn(2, 12, 16)
        cond = torch.randn(2, 12, 8)
        indices = torch.arange(12).expand(2, 12, 12)
        query = torch.tensor([1, 5, 8])
        for batched in (False, True):
            pairs = torch.randn(*((2,) if batched else ()), 12, 12, 4)
            cache = StaticAtomPairBiasCache()
            with torch.no_grad():
                for selection in (None, query):
                    expected = layer(
                        states, cond, pairs, indices=indices, query_indices=selection
                    )
                    for _ in range(2):
                        actual = layer(
                            states,
                            cond,
                            pairs,
                            indices=indices,
                            query_indices=selection,
                            pair_bias_cache=cache,
                        )
                        torch.testing.assert_close(actual, expected)
                self.assertEqual((cache.misses, cache.hits), (1, 3))
                pairs.add_(torch.randn_like(pairs))
                actual = layer(
                    states, cond, pairs, indices=indices, pair_bias_cache=cache
                )
                torch.testing.assert_close(
                    actual, layer(states, cond, pairs, indices=indices)
                )
                self.assertEqual(cache.misses, 2)
                layer.to_b.weight.add_(0.1)
                actual = layer(
                    states, cond, pairs, indices=indices, pair_bias_cache=cache
                )
                torch.testing.assert_close(
                    actual, layer(states, cond, pairs, indices=indices)
                )
                self.assertEqual(cache.misses, 3)
                layer(
                    states, cond, pairs.clone(), indices=indices, pair_bias_cache=cache
                )
                self.assertEqual(cache.misses, 4)
            with self.assertRaisesRegex(ValueError, "no gradients"):
                layer(states, cond, pairs, indices=indices, pair_bias_cache=cache)

    def test_only_master_queries_and_transitions_run(self):
        net = LocalAtomTransformer(
            16,
            8,
            4,
            {
                "n_head": 4,
                "dropout": 0.0,
                "no_residual_connection_between_attention_and_transition": False,
            },
            3,
        ).eval()
        states, cond, pairs = (
            torch.randn(2, 12, 16),
            torch.randn(2, 12, 8),
            torch.randn(12, 12, 4),
        )
        query = torch.tensor([0, 1, 2, 3])
        indices = torch.arange(12).expand(2, 12, 12)
        query_counts, transition_counts, key_counts = [], [], []
        for block in net.blocks:
            block.attention_pair_bias.to_q.register_forward_pre_hook(
                lambda m, x: query_counts.append(x[0].shape[1])
            )
            block.attention_pair_bias.to_k.register_forward_pre_hook(
                lambda m, x: key_counts.append(x[0].shape[1])
            )
            block.transition_block.register_forward_pre_hook(
                lambda m, x: transition_counts.append(x[0].shape[1])
            )
        with torch.no_grad():
            result = net(states, cond, pairs, indices=indices, query_indices=query)
        self.assertEqual(query_counts, [4] * 3)
        self.assertEqual(transition_counts, [4] * 3)
        self.assertEqual(key_counts, [12] * 3)
        torch.testing.assert_close(result[:, 4:], states[:, 4:], rtol=0, atol=0)
        with torch.no_grad():
            full = net(states, cond, pairs, indices=indices)
            selected_all = net(
                states, cond, pairs, indices=indices, query_indices=torch.arange(12)
            )
        torch.testing.assert_close(full, selected_all)

    def test_synchronized_layers_update_neighbours_without_neighbour_queries(self):
        net = LocalAtomTransformer(
            16,
            8,
            4,
            {
                "n_head": 4,
                "dropout": 0.0,
                "no_residual_connection_between_attention_and_transition": False,
            },
            3,
        ).eval()
        context = build_representative_monomer(
            features(master=2), torch.zeros(1, 12, 3)
        )
        states, cond, pairs = (
            torch.randn(1, 12, 16),
            torch.randn(1, 12, 8),
            torch.randn(12, 12, 4),
        )
        indices = torch.arange(12).expand(1, 12, 12)
        for policy in ("copy", "residual"):
            seen = []

            def check(module, args, kwargs, output):
                before = args[0]
                seen.append(len(kwargs["query_indices"]))
                if policy == "copy":
                    torch.testing.assert_close(
                        output, output[:, context.atoms][:, context.atom_copy_slots]
                    )
                else:
                    delta = output - before
                    torch.testing.assert_close(
                        delta,
                        delta[:, context.atoms][:, context.atom_copy_slots],
                        atol=1e-6,
                        rtol=1e-5,
                    )
                self.assertGreater(
                    (output[:, :8] - before[:, :8]).abs().max().item(), 1e-5
                )

            handles = [
                b.register_forward_hook(check, with_kwargs=True) for b in net.blocks
            ]
            q_counts, transition_counts = [], []
            handles += [
                b.attention_pair_bias.to_q.register_forward_pre_hook(
                    lambda m, a: q_counts.append(a[0].shape[1])
                )
                for b in net.blocks
            ]
            handles += [
                b.transition_block.register_forward_pre_hook(
                    lambda m, a: transition_counts.append(a[0].shape[1])
                )
                for b in net.blocks
            ]
            with torch.no_grad():
                net(
                    states,
                    cond,
                    pairs,
                    indices=indices,
                    query_indices=context.atoms,
                    **replace(context, hidden_policy=policy).sync_options(),
                )
            self.assertEqual(seen, [4] * 3)
            self.assertEqual(q_counts, [4] * 3)
            self.assertEqual(transition_counts, [4] * 3)
            for handle in handles:
                handle.remove()

    def test_dependency_closure_preserves_consumed_rows_without_hidden_copy(self):
        net = LocalAtomTransformer(
            16,
            8,
            4,
            {
                "n_head": 4,
                "dropout": 0.0,
                "no_residual_connection_between_attention_and_transition": False,
            },
            3,
        ).eval()
        states, cond, pairs = (
            torch.randn(2, 24, 16),
            torch.randn(2, 24, 8),
            torch.randn(24, 24, 4),
        )
        ids = torch.arange(24)
        indices = torch.stack((ids, (ids + 1) % 24), dim=-1).expand(2, -1, -1)
        master = torch.tensor([0, 1])
        queries = decoder_query_dependencies(indices, master, 3)
        self.assertEqual([len(q) for q in queries], [4, 3, 2])
        with torch.no_grad():
            expected = net(states, cond, pairs, indices=indices)
            pruned = states
            for block, query in zip(net.blocks, queries):
                pruned = block(
                    pruned, cond, pairs, indices=indices, query_indices=query
                )
        torch.testing.assert_close(pruned[:, master], expected[:, master])
        # Batch union must include neighbours from every sample, not just sample 0.
        other = indices.clone()
        other[1, 0, 1] = 12
        queries = decoder_query_dependencies(other, master, 3)
        self.assertIn(12, queries[-2].tolist())

    def test_chunked_pairs_match_full_rows_with_masks_and_cache(self):
        embedder = create_chunked_embedders(8)
        f = features(size=48)
        length = 144
        f.update(
            motif_pos=torch.randn(length, 3),
            ref_pos=torch.randn(length, 3),
            ref_space_uid=torch.arange(length) // 7,
        )
        f["is_motif_atom_with_fixed_coord"][::3] = True
        f["is_motif_atom_with_fixed_seq"][::2] = True
        c, z = torch.randn(length, 128), torch.randn(length, length, 128)
        indices = torch.randint(length, (2, length, 9))
        # Cross the 128-query block boundary and exercise reordered queries.
        query = torch.randperm(length)[:135]
        with torch.no_grad():
            for cached in (False, True):
                if cached:
                    embedder.cache_static_projections(c, z)
                expected = embedder.forward_chunked(
                    f, indices, c, z, f["atom_to_token_map"]
                )[:, query]
                actual = embedder.forward_queries(
                    f, indices[:, query], c, z, f["atom_to_token_map"], query
                )
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)

    def test_sampler_passes_context_and_returns_full_symmetric_assembly(self):
        f = features()
        calls = []

        class Diffusion(torch.nn.Module):
            def forward(self, X_noisy_L, representative_context, **kwargs):
                calls.append(representative_context.diagnostics())
                return {
                    "X_L": representative_context.expand_coordinates(
                        X_noisy_L[:, representative_context.atoms] * 0.5
                    )
                }

        sampler = SampleDiffusionWithSymmetry(
            num_timesteps=3,
            gamma_0=0.6,
            symmetry_execution_backend="representative_monomer",
            symmetry_state_mode="orbit_average",
            symmetry_noise_mode="coupled",
            preserve_fixed_motif_during_symmetry=True,
        )
        with torch.no_grad():
            output = sampler.sample_diffusion_like_af3(
                f=f,
                diffusion_module=Diffusion(),
                diffusion_batch_size=1,
                coord_atom_lvl_to_be_noised=torch.zeros(1, 12, 3),
                initializer_outputs={},
                ref_initializer_outputs=None,
                f_ref=None,
            )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["query_atoms"], 12)
        self.assertEqual(calls[0]["output_atoms"], 4)
        self.assertEqual(calls[0]["context_atoms"], 12)
        self.assertEqual(output["X_L"].shape, (1, 12, 3))
        context = build_representative_monomer(f, output["X_L"])
        torch.testing.assert_close(
            output["X_L"], context.expand_coordinates(output["X_L"][:, context.atoms])
        )
        self.assertTrue(output["representative_monomer_diagnostics"]["experimental"])

    def test_native_denoiser_dense_and_chunked_with_recycling(self):
        from rfd3.model.layers.chunked_pairwise import ChunkedPairwiseEmbedder
        from rfd3.model.RFD3_diffusion_module import RFD3DiffusionModule

        block = {
            "n_head": 4,
            "dropout": 0.0,
            "no_residual_connection_between_attention_and_transition": False,
        }
        downcast = {
            "method": "cross_attention",
            "cross_attention_block": {
                "n_head": 4,
                "c_model": 16,
                "dropout": 0.0,
                "kq_norm": True,
            },
        }
        model = RFD3DiffusionModule(
            c_atom=16,
            c_atompair=8,
            c_token=24,
            c_s=16,
            c_z=8,
            c_t_embed=16,
            sigma_data=16.0,
            f_pred="edm",
            n_attn_seq_neighbours=1,
            n_attn_keys=12,
            n_recycle=2,
            atom_attention_encoder={"n_blocks": 2, "atom_transformer_block": block},
            diffusion_token_encoder={
                "sigma_data": 16.0,
                "n_pairformer_blocks": 1,
                "pairformer_block": {
                    "use_triangle_attn": False,
                    "use_triangle_mult": False,
                    "attention_pair_bias": {"n_head": 4, "kq_norm": True},
                },
                "use_distogram": True,
                "use_self": True,
                "use_sinusoidal_distogram_embedder": False,
            },
            diffusion_transformer={"n_block": 2, "diffusion_transformer_block": block},
            atom_attention_decoder={
                "n_blocks": 2,
                "atom_transformer_block": block,
                "upcast": {
                    "method": "cross_attention",
                    "n_split": 3,
                    "cross_attention_block": downcast["cross_attention_block"],
                },
                "downcast": downcast,
            },
            downcast=downcast,
        ).eval()
        f = features(size=8)
        f.update(
            atom_to_token_map=torch.arange(12).repeat_interleave(2),
            asym_id=torch.arange(3).repeat_interleave(4),
            is_ca=torch.arange(24) % 2 == 0,
            is_motif_token_with_fully_fixed_coord=torch.zeros(12, dtype=torch.bool),
            unindexing_pair_mask=torch.zeros(12, 12, dtype=torch.bool),
        )
        context = build_representative_monomer(f, torch.zeros(1, 24, 3))
        x = context.expand_coordinates(torch.randn(1, 8, 3))
        initial = {
            "Q_L_init": torch.randn(24, 16),
            "C_L": torch.randn(24, 16),
            "S_I": torch.randn(12, 16),
            "Z_II": torch.randn(12, 12, 8),
        }
        embedder = ChunkedPairwiseEmbedder(
            8,
            None,
            None,
            process_single_l=torch.nn.Linear(16, 8),
            process_single_m=torch.nn.Linear(16, 8),
            process_z=torch.nn.Linear(8, 8),
        )
        embedder.cache_static_projections(initial["C_L"], initial["Z_II"])
        indices = torch.arange(24).expand(1, 24, 24)
        pairs = embedder.forward_chunked(
            f, indices, initial["C_L"], initial["Z_II"], f["atom_to_token_map"]
        )[0]
        synchronized_blocks = []
        from rfd3.model.layers.blocks import StructureLocalAtomTransformerBlock

        def verify_sync(module, args, kwargs, output):
            query = kwargs.get("query_indices")
            if query is not None:
                self.assertEqual(len(query), args[0].shape[1])
                synchronized_blocks.append(len(query))

        sync_handles = []
        for block in model.modules():
            if isinstance(block, StructureLocalAtomTransformerBlock):
                sync_handles.append(
                    block.register_forward_hook(verify_sync, with_kwargs=True)
                )
        head_counts = []
        model.to_r_update.register_forward_pre_hook(
            lambda m, args: head_counts.append(args[0].shape[1])
        )
        with torch.no_grad():
            dense = model(
                X_noisy_L=x,
                t=torch.tensor([2.0]),
                f=f,
                P_LL=pairs,
                representative_context=context,
                **initial,
            )
            chunked = model(
                X_noisy_L=x,
                t=torch.tensor([2.0]),
                f=f,
                P_LL=None,
                chunked_pairwise_embedder=embedder,
                initializer_outputs=initial,
                representative_context=context,
                **initial,
            )
            ordinary = model(
                X_noisy_L=x, t=torch.tensor([2.0]), f=f, P_LL=pairs, **initial
            )
        self.assertEqual(head_counts, [8, 8, 8, 8, 24, 24])
        self.assertEqual(synchronized_blocks.count(24), 6)
        self.assertEqual(synchronized_blocks.count(12), 4)
        for key in ("X_L", "sequence_logits_I"):
            torch.testing.assert_close(dense[key], chunked[key])
            self.assertTrue(torch.isfinite(dense[key]).all())
        torch.testing.assert_close(
            dense["X_L"], context.expand_coordinates(dense["X_L"][:, context.atoms])
        )
        self.assertEqual(ordinary["X_L"].shape, (1, 24, 3))
        for handle in sync_handles:
            handle.remove()
        from rfd3.model.layers.representative_attention import StaticAtomPairBiasCache

        cache = StaticAtomPairBiasCache()
        with torch.no_grad():
            for _ in range(2):
                cached_full = model(
                    X_noisy_L=x,
                    t=torch.tensor([2.0]),
                    f=f,
                    P_LL=pairs,
                    atom_pair_bias_cache=cache,
                    **initial,
                )
                for key in ("X_L", "sequence_logits_I", "sequence_indices_I"):
                    torch.testing.assert_close(
                        cached_full[key], ordinary[key], atol=0, rtol=0
                    )
            with self.assertRaisesRegex(ValueError, "standard memory"):
                model(
                    X_noisy_L=x,
                    t=torch.tensor([2.0]),
                    f=f,
                    P_LL=None,
                    chunked_pairwise_embedder=embedder,
                    atom_pair_bias_cache=cache,
                    **initial,
                )
        self.assertGreater(cache.hits, 0)
        self.assertGreater(cache.misses, 0)
        for policy in ("decoder_dependencies", "decoder_cached", "token_ffn"):
            counts = []
            handles = [
                b.register_forward_pre_hook(
                    lambda m, args, kw: counts.append(
                        (
                            len(kw["query_indices"])
                            if kw.get("query_indices") is not None
                            else args[0].shape[1],
                            args[0].shape[1],
                        )
                    ),
                    with_kwargs=True,
                )
                for b in model.modules()
                if isinstance(b, StructureLocalAtomTransformerBlock)
            ]
            with torch.no_grad():
                optimized = model(
                    X_noisy_L=x,
                    t=torch.tensor([2.0]),
                    f=f,
                    P_LL=pairs,
                    representative_context=replace(context, hidden_policy=policy),
                    **initial,
                )
            if policy in ("decoder_dependencies", "decoder_cached"):
                for key in ("X_L", "sequence_logits_I"):
                    torch.testing.assert_close(
                        optimized[key], dense[key], atol=1e-5, rtol=1e-5
                    )
                self.assertEqual(counts[-1], (8, 24))
            else:
                self.assertTrue(all(q == n for q, n in counts))
                self.assertTrue(torch.isfinite(optimized["X_L"]).all())
            for handle in handles:
                handle.remove()
        for policy in ("copy", "residual"):
            queried = []
            handles = [
                b.register_forward_pre_hook(
                    lambda m, args, kw: queried.append(
                        (len(kw["query_indices"]), args[0].shape[1])
                    ),
                    with_kwargs=True,
                )
                for b in model.modules()
                if isinstance(b, StructureLocalAtomTransformerBlock)
            ]
            with torch.no_grad():
                result = model(
                    X_noisy_L=x,
                    t=torch.tensor([2.0]),
                    f=f,
                    P_LL=pairs,
                    representative_context=replace(context, hidden_policy=policy),
                    **initial,
                )
            self.assertTrue(all(q * 3 == n for q, n in queried))
            self.assertEqual(len(queried), 10)
            self.assertTrue(torch.isfinite(result["X_L"]).all())
            torch.testing.assert_close(
                result["X_L"],
                context.expand_coordinates(result["X_L"][:, context.atoms]),
            )
            for handle in handles:
                handle.remove()

    def test_real_lhd101_native_feature_pipeline(self):
        import tempfile
        from pathlib import Path

        from rfd3_mosaic.output import compile_rfd3_input
        from rfd3_mosaic.rfd3_prevalidate import prevalidate_rfd3_input

        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as directory:
            compiled = compile_rfd3_input(
                root / "configs/rfd3_mosaic/single_interface/lhd101_c3.yaml",
                Path(directory),
                base_directory=root,
            )
            report = prevalidate_rfd3_input(
                compiled.input_path,
                inference_sampler={
                    "kind": "symmetry",
                    "symmetry_execution_backend": "representative_monomer",
                    "symmetry_state_mode": "orbit_average",
                    "symmetry_noise_mode": "coupled",
                    "preserve_fixed_motif_during_symmetry": True,
                },
            )
        diagnostics = report["runtime_feature_audit"]["representative_monomer"]
        self.assertEqual(diagnostics["context_atoms"], 3 * diagnostics["output_atoms"])
        self.assertEqual(
            diagnostics["context_tokens"], 3 * diagnostics["output_tokens"]
        )

    def test_hoyeung_both_neighbour_directions_native_preflight(self):
        import tempfile
        from pathlib import Path

        from rfd3_mosaic.hoyeung_initialization import prepare_hoyeung_poses
        from rfd3_mosaic.output import compile_rfd3_input
        from rfd3_mosaic.pose_optimizer import _write_assembly
        from rfd3_mosaic.rfd3_prevalidate import prevalidate_rfd3_input
        from rfd3_mosaic.schema import load_user_design

        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for seed in (0, 8):
                staged = prepare_hoyeung_poses(
                    root / "examples/rfd3_mosaic/representative_monomer_c3.yaml",
                    directory / f"poses-{seed}",
                    count=1,
                    seed=seed,
                )
                task = load_user_design(Path(staged["attempts"][0]["task"]))
                self.assertEqual(
                    task.sampling.execution_backend, "representative_monomer"
                )
                self.assertEqual(task.sampling.timesteps, 50)
                assembly = directory / f"assembly-{seed}.yaml"
                _write_assembly(task, assembly)
                compiled = compile_rfd3_input(
                    assembly, directory / f"compiled-{seed}", base_directory=root
                )
                report = prevalidate_rfd3_input(
                    compiled.input_path,
                    inference_sampler={
                        "kind": "symmetry",
                        "symmetry_execution_backend": "representative_monomer",
                        "symmetry_state_mode": "orbit_average",
                        "symmetry_noise_mode": "coupled",
                        "preserve_fixed_motif_during_symmetry": True,
                    },
                )
                self.assertEqual(
                    report["runtime_feature_audit"]["representative_monomer"][
                        "copy_count"
                    ],
                    3,
                )

    def test_diagnostics_survive_json_serialization(self):
        import json

        from rfd3.trainer.rfd3 import _copy_sampler_diagnostics

        diagnostics = build_representative_monomer(
            features(), torch.zeros(1, 12, 3)
        ).diagnostics()
        metadata = {0: {}, 1: {}}
        _copy_sampler_diagnostics(
            {"representative_monomer_diagnostics": diagnostics}, metadata
        )
        for entry in json.loads(json.dumps(metadata)).values():
            self.assertEqual(entry["representative_monomer_diagnostics"], diagnostics)

    def test_unsupported_sampler_settings_fail_explicitly(self):
        base = {
            "gamma_0": 0.6,
            "symmetry_execution_backend": "representative_monomer",
            "symmetry_state_mode": "orbit_average",
            "symmetry_noise_mode": "coupled",
            "preserve_fixed_motif_during_symmetry": True,
        }
        for changes in (
            {"symmetry_state_mode": "legacy_asu"},
            {"symmetry_noise_mode": "independent"},
            {"preserve_fixed_motif_during_symmetry": False},
            {"use_classifier_free_guidance": True},
            {"allow_realignment": True},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                SampleDiffusionWithSymmetry(**{**base, **changes})


if __name__ == "__main__":
    unittest.main()


def test_exact_sampler_keeps_attention_flag_local():
    from rfd3.model.layers.block_utils import create_attention_indices

    class Denoiser(torch.nn.Module):
        def forward(self, X_noisy_L, f, **kwargs):
            observed.append(f.get("_mosaic_orbit_attention", False))
            return {"X_L": X_noisy_L * 0.5}

    with torch.no_grad():
        for order in (3, 4):
            f = features(order=order, size=24)
            coords = torch.randn(
                1, order * 24, 3, generator=torch.Generator().manual_seed(5)
            )
            before = create_attention_indices(f, 48, 1, X_L=coords)
            for exact in (False, True, False):
                observed = []
                settings = (
                    dict(
                        symmetry_state_mode="orbit_average",
                        symmetry_noise_mode="coupled",
                        preserve_fixed_motif_during_symmetry=True,
                    )
                    if exact
                    else {}
                )
                sampler = SampleDiffusionWithSymmetry(
                    num_timesteps=3, gamma_0=0.6, **settings
                )
                sampler.sample_diffusion_like_af3(
                    f=f,
                    diffusion_module=Denoiser(),
                    diffusion_batch_size=1,
                    coord_atom_lvl_to_be_noised=torch.zeros_like(coords),
                    initializer_outputs={},
                    ref_initializer_outputs=None,
                    f_ref=None,
                )
                assert observed == [exact, exact]
                assert "_mosaic_orbit_attention" not in f
                assert torch.equal(
                    create_attention_indices(f, 48, 1, X_L=coords), before
                )
