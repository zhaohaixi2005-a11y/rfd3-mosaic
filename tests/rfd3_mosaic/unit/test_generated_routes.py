import math
import unittest
from unittest.mock import patch

import torch
from rfd3.inference.symmetry.generated_routes import (
    apply_generated_route_guidance,
    generated_route_deficits,
    route_nonregression_check,
)
from rfd3.inference.symmetry.scaffold_core_guidance import (
    ScaffoldCoreGuidanceConfig,
    build_scaffold_core_topology,
    scaffold_geometry_deficits,
    scaffold_geometry_guard,
)


def topology(chains, tokens=3, residue_indices=None):
    fixed = torch.tensor(([True] + [False] * (tokens - 2) + [True]) * chains)
    features = {
        "atom_to_token_map": torch.arange(chains * tokens),
        "asym_id": torch.arange(chains).repeat_interleave(tokens),
        "residue_index": torch.arange(tokens).repeat(chains)
        if residue_indices is None
        else residue_indices,
        "is_ca": torch.ones(chains * tokens, dtype=torch.bool),
        "is_protein": torch.ones(chains * tokens, dtype=torch.bool),
    }
    return build_scaffold_core_topology(features, fixed), fixed


class GeneratedRouteTests(unittest.TestCase):
    def test_route_guard_allows_improvement_that_trades_existing_violations(self):
        before = torch.tensor([2.0, 4.0, 0.0])
        after = torch.tensor([3.0, 3.0, 0.0])
        check = route_nonregression_check(before, after)
        self.assertTrue(check["passed"])
        self.assertEqual(check["maximum_pairwise_increase_angstrom"], 1.0)
        self.assertLess(
            check["squared_excess_after_angstrom2"],
            check["squared_excess_before_angstrom2"],
        )

    def test_route_guard_rejects_new_violations_or_worse_sum_or_maximum(self):
        cases = (
            ([2.0, 4.0, 0.0], [2.0, 3.0, 0.01], "satisfied_pairs_preserved"),
            ([3.0, 4.0], [1.0, 4.1], "maximum_nonregression"),
            ([1.0, 4.0], [3.5, 3.5], "squared_sum_nonregression"),
        )
        for before, after, failed_rule in cases:
            with self.subTest(rule=failed_rule):
                check = route_nonregression_check(
                    torch.tensor(before), torch.tensor(after)
                )
                self.assertFalse(check["passed"])
                self.assertFalse(check[failed_rule])

    def test_route_guard_handles_empty_nonfinite_and_mismatched_residuals(self):
        self.assertTrue(
            route_nonregression_check(torch.empty(0), torch.empty(0))["passed"]
        )
        cases = (
            (torch.tensor([float("nan")]), torch.tensor([0.0])),
            (torch.tensor([0.0]), torch.tensor([float("inf")])),
            (torch.tensor([0.0, 1.0]), torch.tensor([0.0])),
        )
        for before, after in cases:
            self.assertFalse(route_nonregression_check(before, after)["passed"])
        for tolerance in (float("nan"), float("inf"), -1.0):
            with self.assertRaises(ValueError):
                route_nonregression_check(
                    torch.tensor([0.0]), torch.tensor([0.0]), tolerance=tolerance
                )

    def test_shared_guard_allows_route_tradeoff_but_still_rejects_physical_regression(
        self,
    ):
        topo, _ = topology(2)
        x = torch.tensor(
            [
                [
                    [-3.8, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [3.8, 0.0, 0.0],
                    [-3.8, 12.0, 0.0],
                    [0.0, 12.0, 0.0],
                    [3.8, 12.0, 0.0],
                ]
            ]
        )
        config = ScaffoldCoreGuidanceConfig(routing_ownership_weight=1.0)
        before, after = torch.tensor([2.0, 4.0, 0.0]), torch.tensor([3.0, 3.0, 0.0])
        # Isolate the route acceptance rule while retaining actual physical
        # geometry: the second candidate breaks a previously valid CA bond.
        route_function = (
            "rfd3.inference.symmetry.scaffold_core_guidance.route_deficits_from_config"
        )
        for break_bond in (False, True):
            with (
                self.subTest(break_bond=break_bond),
                patch(route_function, side_effect=[before, after]),
            ):
                guard = scaffold_geometry_guard(x, topo, config)
                candidate = x.clone()
                if break_bond:
                    candidate[0, 1, 2] += 3.0
                report = guard(candidate)
            checks = {item["rule"]: item for item in report["checks"]}
            self.assertTrue(checks["route_ownership_regression"]["passed"])
            self.assertEqual(report["accepted"], not break_bond)
            self.assertEqual(checks["continuity_regression"]["passed"], not break_bond)

    def test_invalid_coordinates_and_multi_design_batches_fail_explicitly(self):
        topo, _ = topology(2)
        config = ScaffoldCoreGuidanceConfig(routing_ownership_weight=1.0)
        for coordinates in (torch.zeros(2, 6, 3), torch.full((1, 6, 3), float("nan"))):
            with self.assertRaises(ValueError):
                apply_generated_route_guidance(
                    coordinates,
                    topo,
                    progress=0.5,
                    config=config,
                    projector=lambda v: v,
                )

    def test_c3_centre_has_outward_gradient_and_rotation_equivariance(self):
        topo, _ = topology(3)
        rotations = []
        master = torch.tensor(
            [[12.0, -5.0, 0.0], [0.0, 0.0, 0.0], [12.0, 5.0, 0.0]], dtype=torch.float64
        )
        for k in range(3):
            angle = k * 2 * math.pi / 3
            rotations.append(
                torch.tensor(
                    [
                        [math.cos(angle), -math.sin(angle), 0.0],
                        [math.sin(angle), math.cos(angle), 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=torch.float64,
                )
            )
        x = torch.cat([master @ rotation.T for rotation in rotations]).requires_grad_(
            True
        )
        deficits = generated_route_deficits(x, topo)
        self.assertGreater(float(deficits.detach().square().sum()), 0.0)
        gradient = torch.autograd.grad(deficits.square().sum(), x)[0]
        self.assertLess(float(gradient[1, 0]), 0.0)
        self.assertAlmostEqual(float(gradient[1, 1]), 0.0, places=8)
        for k, rotation in enumerate(rotations):
            torch.testing.assert_close(gradient[3 * k + 1], gradient[1] @ rotation.T)

    def test_cyclic_and_dihedral_separated_routes_pass(self):
        from rfd3_mosaic.geometry import build_cyclic_registry, build_dihedral_registry

        master = torch.tensor(
            [[30.0, -3.8, 12.0], [30.0, 0.0, 12.0], [30.0, 3.8, 12.0]],
            dtype=torch.float64,
        )
        for builder in (build_cyclic_registry, build_dihedral_registry):
            for order in (2, 3, 4, 6):
                registry = builder(order)
                topo, _ = topology(registry.order)
                copies = []
                for name in registry.transform_ids:
                    transform = torch.tensor(
                        registry.transform(name), dtype=master.dtype
                    )
                    copies.append(master @ transform[:3, :3].T + transform[:3, 3])
                with self.subTest(group=registry.group_name):
                    self.assertEqual(
                        float(generated_route_deficits(torch.cat(copies), topo).max()),
                        0.0,
                    )

    def test_no_clash_tie_is_corrected_even_at_final_progress_without_moving_seed(self):
        topo, fixed = topology(2)
        x = torch.tensor(
            [
                [
                    [-3.0, 0.0, 0.0],
                    [0.0, 5.0, 0.0],
                    [3.0, 0.0, 0.0],
                    [-3.0, 10.0, 0.0],
                    [0.0, 5.0, 8.0],
                    [3.0, 10.0, 0.0],
                ]
            ]
        )
        config = ScaffoldCoreGuidanceConfig(routing_ownership_weight=1.0)
        initial = scaffold_geometry_deficits(x, topo, config)
        self.assertEqual(float(initial["ca_overlap"].sum()), 0.0)
        self.assertGreater(float(initial["route_ownership"].sum()), 0.0)
        result, diagnostic = apply_generated_route_guidance(
            x,
            topo,
            progress=1.0,
            config=config,
            projector=lambda v: v,
        )
        self.assertTrue(diagnostic["applied"])
        self.assertLess(
            diagnostic["final"]["squared_excess_angstrom2"],
            diagnostic["initial"]["squared_excess_angstrom2"],
        )
        self.assertTrue(torch.equal(result[:, fixed], x[:, fixed]))
        final = scaffold_geometry_deficits(result, topo, config)
        for name in ("ca_overlap", "continuity", "cross_chain_segment_overlap"):
            self.assertTrue(torch.all(final[name] <= initial[name] + 1e-6))

    def test_missing_residues_do_not_create_a_fictitious_anchored_route(self):
        topo, _ = topology(2, 4, torch.tensor([0, 1, 4, 5] * 2))
        self.assertEqual(len(topo.generated_runs), 0)

    def test_coincident_reference_is_nonzero_and_cannot_silently_pass(self):
        topo, _ = topology(2)
        x = torch.tensor(
            [
                [-3.0, 0.0, 0.0],
                [0.0, 5.0, 0.0],
                [3.0, 0.0, 0.0],
                [-3.0, 0.0, 0.0],
                [0.0, -5.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        )
        residual = generated_route_deficits(x, topo)
        self.assertGreater(float(residual.min()), 0.0)

    def test_mobile_reference_moves_with_seed_rigid_transform(self):
        topo, _ = topology(2)
        x = torch.tensor(
            [
                [-3.0, 0.0, 0.0],
                [0.0, 5.0, 0.0],
                [3.0, 0.0, 0.0],
                [-3.0, 10.0, 0.0],
                [0.0, 5.0, 8.0],
                [3.0, 10.0, 0.0],
            ],
            dtype=torch.float64,
        )
        rotation = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=x.dtype
        )
        moved = x @ rotation.T + torch.tensor([5.0, 7.0, 12.0], dtype=x.dtype)
        torch.testing.assert_close(
            generated_route_deficits(x, topo), generated_route_deficits(moved, topo)
        )

    def test_disabled_guidance_preserves_coordinates(self):
        topo, _ = topology(2)
        x = torch.randn(1, 6, 3)
        result, diagnostic = apply_generated_route_guidance(
            x,
            topo,
            progress=0.5,
            config=ScaffoldCoreGuidanceConfig(),
            projector=lambda v: v,
        )
        self.assertTrue(torch.equal(x, result))
        self.assertFalse(diagnostic["applied"])
