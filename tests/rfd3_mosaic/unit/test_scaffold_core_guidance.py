import json
import tempfile
import unittest
from pathlib import Path

import torch
from rfd3.inference.symmetry.scaffold_core_guidance import (
    ScaffoldCoreGuidanceConfig,
    apply_scaffold_core_guidance,
    build_scaffold_core_topology,
    compiled_capture_chain_indices,
    generated_chain_core_centers,
    project_generated_polymer_continuity,
    robust_interface_capture_energy,
    scaffold_core_energy,
    scaffold_geometry_guard,
    worst_support_deficit_energy,
)
from rfd3.trainer.rfd3 import _copy_sampler_diagnostics

from rfd3_mosaic.rfd3_scaffold_core_audit import (
    audit_scaffold_core_guidance,
)


def features(tokens_per_chain: int = 8):
    count = 2 * tokens_per_chain
    return {
        "atom_to_token_map": torch.arange(count),
        "asym_id": torch.tensor([0] * tokens_per_chain + [1] * tokens_per_chain),
        "residue_index": torch.tensor(list(range(tokens_per_chain)) * 2),
        "is_ca": torch.ones(count, dtype=torch.bool),
        "is_protein": torch.ones(count, dtype=torch.bool),
    }


class ScaffoldCoreGuidanceTestCase(unittest.TestCase):
    def test_geometry_guard_rejects_new_clash_even_when_an_old_clash_improves(self):
        topology = build_scaffold_core_topology(
            {
                "atom_to_token_map": torch.arange(6),
                "asym_id": torch.arange(3).repeat_interleave(2),
                "residue_index": torch.arange(2).repeat(3),
                "is_ca": torch.ones(6, dtype=torch.bool),
                "is_protein": torch.ones(6, dtype=torch.bool),
            },
            torch.zeros(6, dtype=torch.bool),
        )
        before = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 3.8, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 3.8, 0.0],
                    [10.0, 0.0, 0.0],
                    [10.0, 3.8, 0.0],
                ]
            ]
        )
        after = before.clone()
        after[:, 2:4, 0] = 4.0
        after[:, 4:6, 0] = 5.0
        guard = scaffold_geometry_guard(before, topology, ScaffoldCoreGuidanceConfig())
        self.assertTrue(guard(before)["accepted"])
        self.assertFalse(guard(after)["accepted"])

    def test_continuity_repair_rolls_back_if_projected_candidate_collides(self):
        topology = build_scaffold_core_topology(
            features(2), torch.tensor([True, False, True, False])
        )
        before = torch.tensor(
            [[[0.0, 0.0, 0.0], [7.0, 0.0, 0.0], [0.0, 10.0, 0.0], [7.0, 10.0, 0.0]]]
        )

        def damaging_projection(candidate):
            value = candidate.clone()
            value[:, 3] = value[:, 1]
            return value

        after, diagnostic = project_generated_polymer_continuity(
            before,
            topology,
            projector=damaging_projection,
            candidate_validator=scaffold_geometry_guard(
                before, topology, ScaffoldCoreGuidanceConfig()
            ),
        )
        self.assertTrue(torch.equal(after, before))
        self.assertFalse(diagnostic["applied"])
        self.assertFalse(diagnostic["within_tolerance"])
        self.assertEqual(diagnostic["reason"], "geometry_regression")

    def test_core_audit_accepts_explained_noop_and_enforces_measurement_only_quality(
        self,
    ):
        topology = build_scaffold_core_topology(
            features(2), torch.zeros(4, dtype=torch.bool)
        )
        coordinates = torch.tensor(
            [[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [0.0, 10.0, 0.0], [3.8, 10.0, 0.0]]]
        )
        config = ScaffoldCoreGuidanceConfig()
        _, step = apply_scaffold_core_guidance(
            coordinates, topology, progress=0.5, config=config
        )
        self.assertFalse(step["applied"])
        with tempfile.TemporaryDirectory() as directory:
            compiled, result = (
                Path(directory) / "input.json",
                Path(directory) / "result.json",
            )
            plan = {
                "intra_chain_weight": 0.0,
                "inter_chain_weight": 1.0,
                "quality_contract": {"required": False},
            }
            diagnostic = {
                "runtime_active": True,
                "chain_count": 2,
                "config": vars(config),
                "steps": [step],
                "applied_steps": 0,
                "final_metrics": scaffold_core_energy(
                    coordinates[0], topology, config
                ).detached_dict(),
            }
            compiled.write_text(
                json.dumps({"example": {"extra": {"scaffold_core_guidance": plan}}})
            )
            result.write_text(
                json.dumps({"scaffold_core_guidance_diagnostics": diagnostic})
            )
            self.assertTrue(
                audit_scaffold_core_guidance(
                    compiled_input=compiled, result_json=result
                )["passed"]
            )
            diagnostic.update(steps=[], execution_mode="measurement_only")
            plan["quality_contract"] = {
                "required": True,
                "maximum_mean_normalized_rg": 0.0,
                "minimum_mean_tertiary_support_fraction": 0.5,
                "maximum_long_range_contact_deficit": 0.25,
            }
            compiled.write_text(
                json.dumps({"example": {"extra": {"scaffold_core_guidance": plan}}})
            )
            result.write_text(
                json.dumps({"scaffold_core_guidance_diagnostics": diagnostic})
            )
            audit = audit_scaffold_core_guidance(
                compiled_input=compiled, result_json=result
            )
            self.assertTrue(audit["summary"]["step_contract_valid"])
            self.assertFalse(audit["passed"])

    def test_capture_binding_uses_polymer_endpoints_for_cyclic_and_dihedral_copies(
        self,
    ) -> None:
        from rfd3_mosaic.geometry import build_cyclic_registry, build_dihedral_registry

        for builder in (build_cyclic_registry, build_dihedral_registry):
            for order in (2, 3, 5, 10):
                registry = builder(order)
                with self.subTest(group=registry.group_name):
                    count = registry.order
                    topology = build_scaffold_core_topology(
                        {
                            "atom_to_token_map": torch.arange(count * 4),
                            "asym_id": torch.arange(count).repeat_interleave(4) + 10,
                            "residue_index": torch.arange(4).repeat(count),
                            "is_ca": torch.ones(count * 4, dtype=torch.bool),
                            "is_protein": torch.ones(count * 4, dtype=torch.bool),
                        },
                        torch.tensor([True, False, False, True] * count),
                    )
                    target = [
                        registry.transform_ids.index(
                            registry.transform_id_for_offset(1, source_copy_index=i)
                        )
                        for i in range(count)
                    ]
                    predecessor = [target.index(i) for i in range(count)]
                    # Seed i contains the first fixed endpoint of chain i
                    # and the last fixed endpoint of its predecessor chain.
                    groups = torch.tensor(
                        [[4 * i, 4 * predecessor[i] + 3] for i in range(count)]
                    )
                    expected = tuple(
                        tuple(sorted((i, predecessor[i]))) for i in range(count)
                    )
                    self.assertEqual(
                        compiled_capture_chain_indices(topology, groups), expected
                    )
                    self.assertEqual(
                        compiled_capture_chain_indices(topology, groups.flip(0)),
                        expected[::-1],
                    )

    def test_unconnected_nearby_chain_cannot_replace_a_capture_neighbour(self) -> None:
        topology = build_scaffold_core_topology(
            {
                "atom_to_token_map": torch.arange(12),
                "asym_id": torch.arange(3).repeat_interleave(4),
                "residue_index": torch.arange(4).repeat(3),
                "is_ca": torch.ones(12, dtype=torch.bool),
                "is_protein": torch.ones(12, dtype=torch.bool),
            },
            torch.tensor([True, False, False, True] * 3),
        )
        coordinates = torch.zeros(12, 3)
        coordinates[1:3, 0] = -20.0
        coordinates[5:7, 0] = 20.0
        coordinates[9:11, 0] = 1.0  # Closer, but not connected to this seed.
        original = coordinates.clone()
        groups = torch.tensor([[0, 7]])
        energy = robust_interface_capture_energy(
            coordinates,
            topology,
            ScaffoldCoreGuidanceConfig(),
            groups,
            capture_progress=0.0,
        )
        self.assertEqual(float(energy), 0.0)
        self.assertTrue(torch.equal(coordinates, original))
        coordinates[9:11, 0] = -0.1
        self.assertEqual(
            float(
                robust_interface_capture_energy(
                    coordinates,
                    topology,
                    ScaffoldCoreGuidanceConfig(),
                    groups,
                    capture_progress=0.0,
                )
            ),
            0.0,
        )

    def test_fixed_backbone_sidechain_is_not_generated_scaffold(self) -> None:
        topology = build_scaffold_core_topology(
            {
                "atom_to_token_map": torch.tensor([0, 0, 1, 1]),
                "asym_id": torch.tensor([0, 0]),
                "residue_index": torch.tensor([0, 1]),
                "is_ca": torch.tensor([True, False, True, False]),
                "is_protein": torch.tensor([True, True]),
            },
            torch.tensor([True, False, False, False]),
        )

        self.assertEqual(topology.generated_token_mask.tolist(), [False, True])
        self.assertEqual(
            topology.generated_atom_mask.tolist(),
            [False, False, True, True],
        )

    def test_support_weighted_center_downweights_one_long_unsupported_arm(self) -> None:
        topology = build_scaffold_core_topology(
            {
                "atom_to_token_map": torch.arange(7),
                "asym_id": torch.zeros(7, dtype=torch.long),
                "residue_index": torch.arange(7),
                "is_ca": torch.ones(7, dtype=torch.bool),
                "is_protein": torch.ones(7, dtype=torch.bool),
            },
            torch.tensor([True, False, False, False, False, False, False]),
        )
        coordinates = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, 1.0, 0.0],
                [1.0, 0.5, 0.0],
                [30.0, 0.5, 0.0],
            ]
        )
        ordinary, supported = generated_chain_core_centers(
            coordinates,
            topology,
            ScaffoldCoreGuidanceConfig(sequence_separation=2),
        )

        self.assertLess(float(supported[0, 0]), float(ordinary[0, 0]))

    def test_capture_targets_each_seed_copy_to_local_two_chain_midpoint(self) -> None:
        topology = build_scaffold_core_topology(
            features(tokens_per_chain=4),
            torch.tensor([True, False, False, False] * 2),
        )
        coordinates = torch.tensor(
            [
                [-2.0, 0.0, 0.0],
                [-2.0, 1.0, 0.0],
                [-2.0, 2.0, 0.0],
                [-2.0, 3.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 1.0, 0.0],
                [2.0, 2.0, 0.0],
                [2.0, 3.0, 0.0],
            ]
        )
        groups = torch.tensor([[0, 4]])
        centered = robust_interface_capture_energy(
            coordinates,
            topology,
            ScaffoldCoreGuidanceConfig(sequence_separation=2),
            groups,
            capture_progress=0.0,
        )
        shifted = coordinates.clone()
        shifted[[0, 4], 0] += 4.0
        displaced = robust_interface_capture_energy(
            shifted,
            topology,
            ScaffoldCoreGuidanceConfig(sequence_separation=2),
            groups,
            capture_progress=0.0,
        )

        self.assertLess(float(centered), float(displaced))

    def test_worst_support_focuses_on_one_contiguous_unsupported_run(self) -> None:
        config = ScaffoldCoreGuidanceConfig(
            sequence_separation=4,
            target_supported_contacts=2.0,
        )
        contiguous = torch.tensor([2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0])
        scattered = torch.tensor([0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0])

        contiguous_energy = worst_support_deficit_energy(contiguous, config)
        scattered_energy = worst_support_deficit_energy(scattered, config)

        self.assertGreater(contiguous_energy.item(), scattered_energy.item())

    def test_routing_ownership_penalizes_generated_run_in_wrong_chain_cell(
        self,
    ) -> None:
        topology = build_scaffold_core_topology(
            features(tokens_per_chain=5),
            torch.tensor(
                [True, False, False, False, True] * 2,
                dtype=torch.bool,
            ),
        )
        coordinates = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [2.0, 8.0, 0.0],
                [4.0, 8.0, 0.0],
                [6.0, 8.0, 0.0],
                [8.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [2.0, 10.0, 0.0],
                [4.0, 10.0, 0.0],
                [6.0, 10.0, 0.0],
                [8.0, 10.0, 0.0],
            ]
        )
        config = ScaffoldCoreGuidanceConfig(
            routing_ownership_weight=1.0,
            clash_weight=0.0,
            continuity_weight=0.0,
        )

        wrong = scaffold_core_energy(coordinates, topology, config)
        corrected = coordinates.clone()
        corrected[1:4, 1] = 0.0
        right = scaffold_core_energy(corrected, topology, config)

        self.assertEqual(len(topology.generated_runs), 2)
        self.assertGreater(wrong.routing_ownership.item(), 0.0)
        self.assertGreater(
            wrong.routing_ownership_violation_fraction.item(),
            0.0,
        )
        self.assertAlmostEqual(right.routing_ownership.item(), 0.0)

    def test_routing_guidance_moves_only_generated_tokens_toward_own_cell(
        self,
    ) -> None:
        fixed = torch.tensor(
            [True, False, False, False, True] * 2,
            dtype=torch.bool,
        )
        topology = build_scaffold_core_topology(
            features(tokens_per_chain=5),
            fixed,
        )
        coordinates = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [2.0, 8.0, 0.0],
                    [4.0, 8.0, 0.0],
                    [6.0, 8.0, 0.0],
                    [8.0, 0.0, 0.0],
                    [0.0, 10.0, 0.0],
                    [2.0, 10.0, 0.0],
                    [4.0, 10.0, 0.0],
                    [6.0, 10.0, 0.0],
                    [8.0, 10.0, 0.0],
                ]
            ]
        )
        config = ScaffoldCoreGuidanceConfig(
            routing_ownership_weight=1.0,
            clash_weight=0.0,
            continuity_weight=0.0,
            maximum_token_step=0.4,
        )

        guided, diagnostics = apply_scaffold_core_guidance(
            coordinates,
            topology,
            progress=0.5,
            config=config,
            projector=lambda value: value,
        )

        self.assertTrue(diagnostics["accepted"])
        self.assertLess(
            diagnostics["final"]["routing_ownership"],
            diagnostics["initial"]["routing_ownership"],
        )
        self.assertTrue(torch.equal(guided[0, fixed], coordinates[0, fixed]))

    def test_polymer_projection_restores_generated_path_without_moving_fixed(
        self,
    ) -> None:
        f = {
            "atom_to_token_map": torch.arange(5),
            "asym_id": torch.zeros(5, dtype=torch.long),
            "residue_index": torch.arange(5),
            "is_ca": torch.ones(5, dtype=torch.bool),
            "is_protein": torch.ones(5, dtype=torch.bool),
        }
        fixed = torch.tensor([True, False, False, False, False])
        topology = build_scaffold_core_topology(f, fixed)
        coordinates = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [40.0, 0.0, 0.0],
                    [41.0, 0.0, 0.0],
                    [42.0, 0.0, 0.0],
                    [43.0, 0.0, 0.0],
                ]
            ]
        )

        projected, diagnostics = project_generated_polymer_continuity(
            coordinates,
            topology,
            iterations=128,
            projector=lambda value: value,
        )

        distances = torch.linalg.vector_norm(
            projected[0, 1:] - projected[0, :-1],
            dim=-1,
        )
        self.assertTrue(diagnostics["applied"])
        self.assertTrue(diagnostics["within_tolerance"])
        self.assertTrue(torch.equal(projected[0, 0], coordinates[0, 0]))
        self.assertTrue(torch.all(torch.abs(distances - 3.8) <= 0.5 + 1e-6))

    def test_polymer_projection_does_not_modify_valid_backbone(self) -> None:
        f = {
            "atom_to_token_map": torch.arange(5),
            "asym_id": torch.zeros(5, dtype=torch.long),
            "residue_index": torch.arange(5),
            "is_ca": torch.ones(5, dtype=torch.bool),
            "is_protein": torch.ones(5, dtype=torch.bool),
        }
        fixed = torch.tensor([True, False, False, False, True])
        topology = build_scaffold_core_topology(f, fixed)
        coordinates = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [3.9, 0.0, 0.0],
                    [7.7, 0.0, 0.0],
                    [11.6, 0.0, 0.0],
                    [15.4, 0.0, 0.0],
                ]
            ]
        )

        projected, diagnostics = project_generated_polymer_continuity(
            coordinates,
            topology,
            projector=lambda value: value + 100.0,
        )

        self.assertTrue(torch.equal(projected, coordinates))
        self.assertFalse(diagnostics["applied"])
        self.assertEqual(diagnostics["directed_sweeps"], 0)
        self.assertEqual(diagnostics["iterations"], 0)
        self.assertTrue(diagnostics["within_tolerance"])

    def test_polymer_projection_respects_both_fixed_linker_anchors(self) -> None:
        f = {
            "atom_to_token_map": torch.arange(5),
            "asym_id": torch.zeros(5, dtype=torch.long),
            "residue_index": torch.arange(5),
            "is_ca": torch.ones(5, dtype=torch.bool),
            "is_protein": torch.ones(5, dtype=torch.bool),
        }
        fixed = torch.tensor([True, False, False, False, True])
        topology = build_scaffold_core_topology(f, fixed)
        coordinates = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [20.0, 8.0, 0.0],
                    [21.0, -4.0, 0.0],
                    [18.0, 2.0, 0.0],
                    [15.2, 0.0, 0.0],
                ]
            ]
        )

        projected, diagnostics = project_generated_polymer_continuity(
            coordinates,
            topology,
            iterations=128,
            projector=lambda value: value,
        )

        distances = torch.linalg.vector_norm(
            projected[0, 1:] - projected[0, :-1],
            dim=-1,
        )
        self.assertTrue(diagnostics["within_tolerance"])
        self.assertTrue(torch.equal(projected[0, fixed], coordinates[0, fixed]))
        self.assertTrue(torch.all(torch.abs(distances - 3.8) <= 0.5 + 1e-6))

    def test_crossing_backbone_segments_are_detected_without_ca_point_clash(
        self,
    ) -> None:
        topology = build_scaffold_core_topology(
            features(tokens_per_chain=2),
            torch.zeros(4, dtype=torch.bool),
        )
        coordinates = torch.tensor(
            [
                [-3.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, -3.0, 0.0],
                [0.0, 3.0, 0.0],
            ]
        )
        energy = scaffold_core_energy(
            coordinates,
            topology,
            ScaffoldCoreGuidanceConfig(
                intra_chain_weight=0.0,
                inter_chain_excess_penalty=0.0,
                continuity_weight=0.0,
                clash_distance=3.2,
            ),
        )

        self.assertEqual(energy.clash.item(), 0.0)
        self.assertAlmostEqual(
            energy.cross_chain_segment_clash.item(),
            3.2**2,
            places=5,
        )
        self.assertAlmostEqual(
            energy.minimum_cross_chain_segment_distance.item(),
            0.0,
        )
        self.assertGreater(energy.total.item(), 0.0)

    def test_fixed_fixed_segments_are_not_repulsed(self) -> None:
        f = {
            "atom_to_token_map": torch.arange(5),
            "asym_id": torch.tensor([0, 0, 1, 1, 1]),
            "residue_index": torch.tensor([0, 1, 0, 1, 2]),
            "is_ca": torch.ones(5, dtype=torch.bool),
            "is_protein": torch.ones(5, dtype=torch.bool),
        }
        fixed = torch.tensor([True, True, True, True, False])
        topology = build_scaffold_core_topology(f, fixed)
        coordinates = torch.tensor(
            [
                [-3.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, -3.0, 0.0],
                [0.0, 3.0, 0.0],
                [10.0, 3.0, 0.0],
            ]
        )
        energy = scaffold_core_energy(
            coordinates,
            topology,
            ScaffoldCoreGuidanceConfig(
                intra_chain_weight=0.0,
                continuity_weight=0.0,
                clash_distance=1.0,
            ),
        )

        self.assertEqual(energy.cross_chain_segment_clash.item(), 0.0)

    def test_result_writer_preserves_core_diagnostics_for_every_design(
        self,
    ) -> None:
        payload = {
            "scaffold_core_guidance_diagnostics": {
                "runtime_active": True,
                "applied_steps": 3,
            },
            "generated_polymer_continuity_diagnostics": {
                "runtime_active": True,
                "all_steps_within_tolerance": True,
            },
        }
        metadata = {0: {"metrics": {}}, 1: {"metrics": {}}}

        _copy_sampler_diagnostics(payload, metadata)

        for design in metadata.values():
            self.assertIs(
                design["scaffold_core_guidance_diagnostics"],
                payload["scaffold_core_guidance_diagnostics"],
            )
            self.assertIs(
                design["generated_polymer_continuity_diagnostics"],
                payload["generated_polymer_continuity_diagnostics"],
            )

    def test_explicit_soft_inter_penalty_distinguishes_broad_contact(
        self,
    ) -> None:
        f = features()
        fixed = torch.zeros(16, dtype=torch.bool)
        topology = build_scaffold_core_topology(f, fixed)
        config = ScaffoldCoreGuidanceConfig(
            intra_chain_weight=0.0,
            inter_chain_weight=0.0,
            inter_chain_excess_penalty=1.0,
            clash_weight=0.0,
            continuity_weight=0.0,
            sequence_separation=2,
        )
        left = torch.stack(
            (torch.arange(8.0) * 4.0, torch.zeros(8), torch.zeros(8)),
            dim=-1,
        )
        scattered_right = left + torch.tensor([0.0, 30.0, 0.0])
        scattered_right[0] = left[0] + torch.tensor([0.0, 7.0, 0.0])
        broad_right = left + torch.tensor([0.0, 7.0, 0.0])

        scattered = scaffold_core_energy(
            torch.cat((left, scattered_right)), topology, config
        )
        broad = scaffold_core_energy(torch.cat((left, broad_right)), topology, config)

        self.assertGreater(
            broad.inter_chain_excess.item(),
            scattered.inter_chain_excess.item(),
        )
        self.assertGreater(
            broad.generated_inter_chain_contact_coverage.item(),
            scattered.generated_inter_chain_contact_coverage.item(),
        )
        self.assertGreater(broad.total.item(), scattered.total.item())

    def test_inter_weight_has_no_implicit_repulsive_core_energy(self) -> None:
        f = features()
        topology = build_scaffold_core_topology(
            f,
            torch.zeros(16, dtype=torch.bool),
        )
        chain = torch.stack(
            (torch.arange(8.0) * 4.0, torch.zeros(8), torch.zeros(8)),
            dim=-1,
        )
        coordinates = torch.cat((chain, chain + torch.tensor([0.0, 7.0, 0.0])))
        low_inter = scaffold_core_energy(
            coordinates,
            topology,
            ScaffoldCoreGuidanceConfig(
                intra_chain_weight=1.0,
                inter_chain_weight=0.1,
                sequence_separation=2,
            ),
        )
        high_inter = scaffold_core_energy(
            coordinates,
            topology,
            ScaffoldCoreGuidanceConfig(
                intra_chain_weight=1.0,
                inter_chain_weight=1.0,
                sequence_separation=2,
            ),
        )

        self.assertGreater(low_inter.inter_chain_excess.item(), 0.0)
        self.assertAlmostEqual(low_inter.total.item(), high_inter.total.item())

    def test_intra_guidance_moves_only_generated_tokens_and_lowers_energy(
        self,
    ) -> None:
        f = features()
        fixed = torch.zeros(16, dtype=torch.bool)
        fixed[[0, 7, 8, 15]] = True
        topology = build_scaffold_core_topology(f, fixed)
        config = ScaffoldCoreGuidanceConfig(
            intra_chain_weight=1.0,
            inter_chain_weight=0.0,
            sequence_separation=2,
            clash_distance=0.1,
            backbone_tolerance=100.0,
            maximum_token_step=0.4,
        )
        chain = torch.stack(
            (torch.arange(8.0) * 6.0, torch.zeros(8), torch.zeros(8)),
            dim=-1,
        )
        coordinates = torch.cat((chain, chain + torch.tensor([0.0, 40.0, 0.0])))[
            None, ...
        ]

        guided, diagnostics = apply_scaffold_core_guidance(
            coordinates,
            topology,
            progress=0.5,
            config=config,
            projector=lambda value: value,
        )

        self.assertTrue(diagnostics["accepted"])
        self.assertLess(
            diagnostics["final"]["total"],
            diagnostics["initial"]["total"],
        )
        self.assertTrue(torch.equal(guided[0, fixed], coordinates[0, fixed]))
        self.assertFalse(torch.equal(guided, coordinates))
        self.assertLessEqual(
            diagnostics["maximum_adjacent_token_step_difference"],
            config.maximum_adjacent_token_step_difference + 1e-6,
        )

    def test_adjacent_step_bound_survives_sequential_edge_corrections(self):
        fixed = torch.zeros(16, dtype=torch.bool)
        fixed[[0, 7, 8, 15]] = True
        topology = build_scaffold_core_topology(features(), fixed)
        config = ScaffoldCoreGuidanceConfig(
            intra_chain_weight=30.0,
            sequence_separation=2,
            clash_distance=0.001,
            backbone_tolerance=100.0,
            maximum_token_step=2.0,
            maximum_adjacent_token_step_difference=0.01,
        )
        generator = torch.Generator().manual_seed(1)
        coordinates = torch.randn(1, 16, 3, generator=generator) * 10
        guided, report = apply_scaffold_core_guidance(
            coordinates,
            topology,
            progress=0.5,
            config=config,
            projector=lambda value: value,
        )
        assert report["accepted"]
        displacement = guided - coordinates
        pairs = topology.adjacent_ca_atom_pairs
        observed = torch.linalg.vector_norm(
            displacement[:, pairs[:, 0]] - displacement[:, pairs[:, 1]], dim=-1
        ).max()
        # Before the final contraction, this actual accepted perturbation was
        # 0.2185 A even though the requested hard per-edge bound was 0.01 A.
        assert observed <= config.maximum_adjacent_token_step_difference + 1e-5
        assert torch.equal(guided[:, fixed], coordinates[:, fixed])

    def test_audit_reports_metrics_without_hard_coding_lhd_contact_counts(
        self,
    ) -> None:
        metrics = {
            "total": 1.0,
            "long_range_contacts": 0.2,
            "normalized_rg": 0.1,
            "tertiary_support": 0.3,
            "inter_chain_excess": 0.1,
            "clash": 0.0,
            "continuity": 0.0,
            "mean_normalized_rg": 2.5,
            "mean_tertiary_support_fraction": 0.7,
            "generated_inter_chain_contact_pairs": 4.0,
            "generated_inter_chain_contact_coverage": 0.05,
            "minimum_generated_inter_chain_distance": 6.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiled = root / "input.json"
            result = root / "result.json"
            compiled.write_text(
                json.dumps(
                    {
                        "case": {
                            "extra": {
                                "scaffold_core_guidance": {
                                    "mode": "intra_inter",
                                    "intra_chain_weight": 1.0,
                                    "inter_chain_weight": 0.1,
                                    "inter_chain_excess_penalty": 0.0,
                                    "quality_contract": {
                                        "required": True,
                                        "maximum_mean_normalized_rg": 2.6,
                                        "minimum_mean_tertiary_support_fraction": 0.5,
                                        "maximum_long_range_contact_deficit": 0.25,
                                    },
                                }
                            }
                        }
                    }
                )
            )
            result.write_text(
                json.dumps(
                    {
                        "scaffold_core_guidance_diagnostics": {
                            "runtime_active": True,
                            "chain_count": 3,
                            "config": {
                                "intra_chain_weight": 1.0,
                                "inter_chain_weight": 0.1,
                                "inter_chain_excess_penalty": 0.0,
                            },
                            "steps": [
                                {
                                    "applied": True,
                                    "initial": {"total": 2.0},
                                    "final": {"total": 1.5},
                                }
                            ],
                            "applied_steps": 1,
                            "final_metrics": metrics,
                        }
                    }
                )
            )
            report = audit_scaffold_core_guidance(
                compiled_input=compiled,
                result_json=result,
            )

        self.assertTrue(report["passed"])
        self.assertEqual(
            report["summary"]["final_metrics"]["generated_inter_chain_contact_pairs"],
            4.0,
        )
        self.assertTrue(report["summary"]["scientific_quality_satisfied"])
        self.assertTrue(report["summary"]["declared_quality_targets_satisfied"])

    def test_audit_rejects_executed_but_open_scaffold(self) -> None:
        metrics = {
            "total": 1.0,
            "long_range_contacts": 1.0,
            "normalized_rg": 1.0,
            "tertiary_support": 1.0,
            "inter_chain_excess": 0.0,
            "clash": 0.0,
            "continuity": 0.0,
            "mean_normalized_rg": 3.4,
            "mean_tertiary_support_fraction": 0.1,
            "generated_inter_chain_contact_pairs": 0.0,
            "generated_inter_chain_contact_coverage": 0.0,
            "minimum_generated_inter_chain_distance": 20.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiled = root / "input.json"
            result = root / "result.json"
            compiled.write_text(
                json.dumps(
                    {
                        "case": {
                            "extra": {
                                "scaffold_core_guidance": {
                                    "mode": "intra_inter",
                                    "intra_chain_weight": 1.0,
                                    "inter_chain_weight": 0.1,
                                    "inter_chain_excess_penalty": 0.0,
                                    "quality_contract": {
                                        "required": True,
                                        "maximum_mean_normalized_rg": 2.6,
                                        "minimum_mean_tertiary_support_fraction": 0.5,
                                        "maximum_long_range_contact_deficit": 0.25,
                                    },
                                }
                            }
                        }
                    }
                )
            )
            result.write_text(
                json.dumps(
                    {
                        "scaffold_core_guidance_diagnostics": {
                            "runtime_active": True,
                            "chain_count": 3,
                            "config": {
                                "intra_chain_weight": 1.0,
                                "inter_chain_weight": 0.1,
                                "inter_chain_excess_penalty": 0.0,
                            },
                            "steps": [
                                {
                                    "applied": True,
                                    "initial": {"total": 2.0},
                                    "final": {"total": 1.0},
                                }
                            ],
                            "applied_steps": 1,
                            "final_metrics": metrics,
                        }
                    }
                )
            )
            report = audit_scaffold_core_guidance(
                compiled_input=compiled,
                result_json=result,
            )

            report_only_payload = json.loads(compiled.read_text())
            report_only_payload["case"]["extra"]["scaffold_core_guidance"][
                "quality_contract"
            ]["required"] = False
            compiled.write_text(json.dumps(report_only_payload))
            report_only = audit_scaffold_core_guidance(
                compiled_input=compiled,
                result_json=result,
            )

        self.assertFalse(report["passed"])
        self.assertFalse(report["summary"]["scientific_quality_satisfied"])
        self.assertFalse(report["summary"]["declared_quality_targets_satisfied"])
        self.assertTrue(report_only["passed"])
        self.assertFalse(report_only["summary"]["scientific_quality_satisfied"])
        self.assertTrue(report_only["summary"]["quality_gate_satisfied"])


if __name__ == "__main__":
    unittest.main()
