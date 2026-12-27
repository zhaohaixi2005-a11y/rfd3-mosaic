"""Apply Ho Yeung Chim's Cα displacement rule to a rigid interface.

For identical symmetric Cα coordinates and random multipliers, the Cα
displacement matches the original RFD1 rule. All atoms in an interface
share the same translation to preserve its internal geometry.
"""

from __future__ import annotations

import math
import random

import torch
from rfd3.inference.symmetry.constraint_orbit import ConstraintOrbitLayout


class HoyeungRigidDrag:
    def __init__(
        self,
        features,
        target,
        sym_transforms,
        *,
        seed,
        weight=1.0,
        random_drag=True,
        transport="none",
    ):
        self.base = target.clone()
        self.weight = float(weight)
        if not 0 < self.weight <= 10:
            raise ValueError("Drag weight must be in (0, 10]")
        self.rng = random.Random(int(seed))
        self.random_drag = bool(random_drag)
        device = target.device
        fixed = torch.as_tensor(
            features["is_motif_atom_with_fixed_coord"], device=device, dtype=torch.bool
        )
        self.fixed = fixed
        self.ca = torch.as_tensor(features["is_ca"], device=device, dtype=torch.bool)
        token = torch.as_tensor(
            features["atom_to_token_map"], device=device, dtype=torch.long
        )
        asym = torch.as_tensor(features["asym_id"], device=device, dtype=torch.long)[
            token
        ]
        protein = torch.as_tensor(
            features["is_protein"], device=device, dtype=torch.bool
        )[token]
        symmetry = str(features.get("symmetry_id", "")).upper()
        if (
            target.shape[0] != 1
            or not symmetry.startswith(("C", "D"))
            or not symmetry[1:].isdigit()
        ):
            raise ValueError(
                "Ho-Yeung drag requires one explicit protein Cn or Dn assembly"
            )
        n = int(symmetry[1:])
        dihedral = symmetry.startswith("D")
        count = 2 * n if dihedral else n
        self.symmetry = symmetry
        if n < (2 if dihedral else 3) or not bool(protein.all()):
            raise ValueError(
                "Ho-Yeung drag supports pure protein Cn (n >= 3) or Dn (n >= 2)"
            )
        layout = ConstraintOrbitLayout.from_features(
            features, atom_count=target.shape[1], device=device
        )
        if layout is None or len(layout.orbits) != 1 or len(layout.groups) != count:
            raise ValueError("Ho-Yeung drag requires one complete interface-seed orbit")
        if layout.mobile_orbits:
            raise ValueError(
                "Do not combine Ho-Yeung drag with legacy bounded motif mobility"
            )
        self.groups = [g.atom_indices for g in layout.groups]
        union = torch.cat(self.groups)
        if len(union) != len(torch.unique(union)) or not torch.equal(
            torch.sort(union).values, torch.where(fixed)[0]
        ):
            raise ValueError("Interface groups must partition all fixed atoms")
        if len({len(g) for g in self.groups}) != 1:
            raise ValueError(
                "Interface copies must contain corresponding complete atoms"
            )
        if transport not in {"none", "sequence_linear"}:
            raise ValueError("Drag transport must be none or sequence_linear")
        self.transport_kind = transport
        self.transport = None
        if transport == "sequence_linear":
            from rfd3.inference.symmetry.drag_transport import SequenceDragTransport

            self.transport = SequenceDragTransport(features, self.groups, fixed)
        if {g.transform_id for g in layout.groups} != set(sym_transforms):
            raise ValueError("Interface orbit must cover every symmetry transform")
        self.rotations = torch.stack(
            [sym_transforms[g.transform_id][0] for g in layout.groups]
        )
        self.seed_ca = [g[self.ca[g]] for g in self.groups]
        chains = torch.unique(asym[self.ca], sorted=True)
        if len(chains) != count:
            raise ValueError("One complete monomer chain per symmetry copy is required")
        self.chains = [int(c) for c in chains]
        self.chain_ca = [torch.where(self.ca & (asym == c))[0] for c in chains]
        self.generated_ca = [g[~fixed[g]] for g in self.chain_ca]
        if (
            len({len(g) for g in self.chain_ca}) != 1
            or len({len(g) for g in self.generated_ca}) != 1
            or not len(self.generated_ca[0])
        ):
            raise ValueError("Equal, nonempty generated monomer regions are required")
        self.incident = []
        for g in self.seed_ca:
            owners = torch.unique(asym[g]).tolist()
            if len(owners) != 2:
                raise ValueError(
                    "Each complete interface must connect exactly two monomer chains"
                )
            self.incident.append([self.chains.index(int(c)) for c in owners])
        # Check physical owners, independent of chain numbering. D2 has
        # two distinct interfaces between each pair of monomers.
        neighbours = [[] for _ in range(count)]
        for a, b in self.incident:
            neighbours[a].append(b)
            neighbours[b].append(a)
        if any(len(adj) != 2 for adj in neighbours):
            raise ValueError("Each chain must participate in two interfaces")
        unseen = set(range(count))
        self.component_sizes = []
        while unseen:
            stack = [unseen.pop()]
            size = 0
            while stack:
                c = stack.pop()
                size += 1
                for other in neighbours[c]:
                    if other in unseen:
                        unseen.remove(other)
                        stack.append(other)
            self.component_sizes.append(size)
        if self.component_sizes != ([n, n] if dihedral else [n]):
            raise ValueError("Expected one Cn ring or two Dn cyclic-subgroup rings")
        self.conditioning_refreshes = 0
        self.cache_invalidations = 0
        self.fraction = len(self.generated_ca[0]) / len(self.chain_ca[0])
        self.total = torch.zeros(3, device=device, dtype=torch.float64)
        self.steps = []
        self.initial_contacts = None

    def contacts(self, coordinates):
        ids = self.chain_ca[0]
        xyz = coordinates[0, ids]
        # Source includes diagonal self contacts and counts contacts to motif CA.
        counts = (torch.sqrt(((xyz[:, None] - xyz[None]) ** 2).sum(-1)) <= 8).sum(0)
        return counts[self.fixed[ids]].sum()

    def initialize(self, coordinates):
        self.initial_contacts = self.contacts(coordinates).detach()
        if int(self.initial_contacts) <= 0:
            raise ValueError("Initial motif contact count is undefined")

    def step(self, coordinates, *, step_num, timesteps, motion_scale=1.0):
        if step_num == 0:
            return coordinates, self.base
        if self.initial_contacts is None or not 0 < step_num < timesteps:
            raise ValueError("Invalid drag lifecycle")
        if not math.isfinite(motion_scale) or not 0 < motion_scale <= 1:
            raise ValueError("Active drag motion_scale must be finite and in (0, 1]")
        contact = self.contacts(coordinates)
        if int(contact) <= 0:
            raise ValueError("Current motif contact count is undefined")
        q = self.rng.randint(5, 15) * 0.1 if self.random_drag else 1.0
        coefficient = (
            q
            * (self.initial_contacts / contact)
            * self.weight
            / timesteps
            * self.fraction
        )
        # Preserve the historical arithmetic exactly for the default schedule.
        if motion_scale != 1.0:
            coefficient = coefficient * motion_scale
        centers = torch.stack([coordinates[0, g].mean(0) for g in self.generated_ca])
        motifs = torch.stack([coordinates[0, g].mean(0) for g in self.seed_ca])
        goals = torch.stack([(centers[a] + centers[b]) / 2 for a, b in self.incident])
        raw = (goals - motifs) * coefficient
        canonical = torch.einsum("gji,gj->gi", self.rotations, raw)
        delta = canonical.mean(0)
        copied = torch.einsum("gij,j->gi", self.rotations, delta)
        error = torch.max(torch.abs(copied - raw))
        if float(error) > 1e-3:
            raise ValueError("Drag CA state is not symmetry-consistent")
        total = self.total + delta.double()
        target = self.base.clone()
        for indices, rotation in zip(self.groups, self.rotations, strict=True):
            target[0, indices] = (
                self.base[0, indices].double() + (rotation.double() @ total)[None]
            ).to(target.dtype)
        candidate = coordinates.clone()
        candidate[:, self.fixed] = target[:, self.fixed]
        transported = None
        if self.transport is not None:
            transported = self.transport.apply(coordinates, candidate, copied)
        self.total = total
        self.steps.append(
            {
                "step": step_num,
                "random_multiplier": q,
                "motion_scale": motion_scale,
                "contacts": contact.detach(),
                "coefficient": coefficient.detach(),
                "master_delta": delta.detach(),
                "symmetry_formula_max_error_A": error.detach(),
            }
        )
        if transported is not None:
            self.steps[-1]["generated_displacement_max_A"] = (
                torch.linalg.vector_norm(transported, dim=-1).max().detach()
            )
        return candidate, target

    def diagnostics(self, final_coordinates):
        errors = [
            torch.max(
                torch.abs(
                    torch.pdist(final_coordinates[0, g].double())
                    - torch.pdist(self.base[0, g].double())
                )
            )
            for g in self.groups
        ]
        internal_error = float(torch.stack(errors).max())
        if internal_error > 1e-3:
            raise ValueError("Drag changed complete interface internal geometry")
        rows = [
            {
                k: v.detach().cpu().tolist() if torch.is_tensor(v) else v
                for k, v in row.items()
            }
            for row in self.steps
        ]
        return {
            "protocol": "hoyeung_CA_rigid_drag_v1",
            "application_phase": "before_EDM_churn_before_denoiser",
            "source_equivalence": "CA formula for matched state; rigid all-atom adaptation, not original atom-slot motion",
            "initial_contacts": int(self.initial_contacts),
            "weight": self.weight,
            "transport": self.transport_kind,
            "random_drag": self.random_drag,
            "updates": len(rows),
            "steps": rows,
            "master_translation_A": self.total.detach().cpu().tolist(),
            "interface_internal_distance_error_A": internal_error,
            "symmetry": self.symmetry,
            "seed_component_sizes": self.component_sizes,
            "conditioning_refreshes": self.conditioning_refreshes,
            "static_pair_cache_invalidations": self.cache_invalidations,
            "fixed_atom_indices": torch.where(self.fixed)[0].cpu().tolist(),
            "final_fixed_positions": final_coordinates[0, self.fixed]
            .detach()
            .cpu()
            .tolist(),
        }
