"""Identify representative queries within one complete protein orbit.

The layout supports cyclic symmetry and experimental dihedral symmetry.
Orbit membership follows the symmetry transforms and atom correspondence,
independent of chain names and storage order. Representative predictions
can differ from the full-copy average.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import torch
from rfd3.inference.symmetry.symmetry_utils import build_symmetry_orbit_layout


@dataclass(frozen=True)
class RepresentativeMonomer:
    atoms: torch.Tensor
    tokens: torch.Tensor
    copies: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...]
    master_transform: tuple[torch.Tensor, torch.Tensor]
    atom_count: int
    token_count: int
    hidden_policy: str = "independent"

    @cached_property
    def atom_pair_bias_cache(self):
        from rfd3.model.layers.representative_attention import StaticAtomPairBiasCache

        return StaticAtomPairBiasCache()

    @cached_property
    def atom_copy_slots(self):
        slots = torch.empty(self.atom_count, device=self.atoms.device, dtype=torch.long)
        for atoms, _, _, _ in self.copies:
            slots[atoms] = torch.arange(len(self.atoms), device=slots.device)
        return slots

    @cached_property
    def token_copy_slots(self):
        slots = torch.empty(
            self.token_count, device=self.tokens.device, dtype=torch.long
        )
        for _, tokens, _, _ in self.copies:
            slots[tokens] = torch.arange(len(self.tokens), device=slots.device)
        return slots

    def query_indices(self, *, tokens=False, chunked=False):
        master = self.tokens if tokens else self.atoms
        if self.hidden_policy in {"copy", "residual"}:
            return master
        # Standard-memory independent updates should use the native dense kernel.
        count = self.token_count if tokens else self.atom_count
        return torch.arange(count, device=master.device) if chunked else None

    def sync_options(self, *, tokens=False):
        if self.hidden_policy == "decoder_cached" and not tokens:
            return {"pair_bias_cache": self.atom_pair_bias_cache}
        if self.hidden_policy in {"copy", "residual"}:
            return {
                "orbit_sync_slots": self.token_copy_slots
                if tokens
                else self.atom_copy_slots,
                "orbit_sync_policy": self.hidden_policy,
            }
        if self.hidden_policy == "token_ffn" and tokens:
            return {
                "shared_transition_queries": self.tokens,
                "shared_transition_slots": self.token_copy_slots,
            }
        return {}

    def expand_coordinates(self, master: torch.Tensor) -> torch.Tensor:
        rotation, translation = self.master_transform
        canonical = (master - translation.to(master)) @ rotation.to(master)
        output = master.new_empty((master.shape[0], self.atom_count, 3))
        for atoms, _, rotation, translation in self.copies:
            output[:, atoms] = canonical @ rotation.to(master).T + translation.to(
                master
            )
        return output

    def expand_tokens(self, master: torch.Tensor) -> torch.Tensor:
        output = master.new_empty(
            (master.shape[0], self.token_count, *master.shape[2:])
        )
        for _, tokens, _, _ in self.copies:
            output[:, tokens] = master
        return output

    def diagnostics(self) -> dict[str, Any]:
        return {
            "backend": "representative_monomer",
            "experimental": True,
            "query_atoms": len(self.atoms)
            if self.hidden_policy in {"copy", "residual"}
            else self.atom_count,
            "output_atoms": len(self.atoms),
            "context_atoms": self.atom_count,
            "query_tokens": len(self.tokens)
            if self.hidden_policy in {"copy", "residual"}
            else self.token_count,
            "output_tokens": len(self.tokens),
            "context_tokens": self.token_count,
            "copy_count": len(self.copies),
            "context_policy": "full_assembly_keys_values; "
            + self.hidden_policy
            + "_neighbour_updates_each_block",
            "hidden_policy": self.hidden_policy,
            "decoder_dependency_pruning": self.hidden_policy
            in {"decoder_dependencies", "decoder_cached"},
            "static_atom_pair_bias_cache": self.atom_pair_bias_cache.diagnostics()
            if self.hidden_policy == "decoder_cached"
            else None,
            "token_transition_only_sharing": self.hidden_policy == "token_ffn",
            "query_counts_scope": "encoder/token counts; decoder counts vary by layer under decoder_dependencies",
            "full_key_value_projections_retained": True,
            "full_pooling_and_decoder_upcast_retained": True,
            "full_token_pair_encoding_retained": True,
            "full_attention_neighbour_search_retained": True,
            "equivalent_to_all_copy": False,
        }


def decoder_query_dependencies(indices, output_atoms, n_blocks):
    """Exact backward closure of decoder row dependencies, unioned across batch.

    Upcast and FFN are row/token-local. Attention reads the pre-block states of
    each query and its indexed neighbours. Unneeded outputs can therefore be
    omitted without replacing any consumed neighbour state by a copied state.
    The sequence downcast must also be token-local; output_atoms must cover all
    atoms of the representative tokens (validated by build_representative_monomer).
    """
    required = output_atoms
    result = []
    for layer in range(n_blocks):
        result.append(required)
        if layer + 1 < n_blocks:
            required = torch.unique(
                torch.cat((required, indices[:, required].reshape(-1)))
            )
    return tuple(reversed(result))


def build_representative_monomer(
    f: dict[str, Any], coordinates: torch.Tensor
) -> RepresentativeMonomer:
    if f.get("partial_t") is not None:
        raise ValueError("representative_monomer requires full-noise diffusion")
    symmetry = str(f.get("symmetry_id", "")).upper()
    if (
        not symmetry.startswith(("C", "D"))
        or not symmetry[1:].isdigit()
        or int(symmetry[1:]) < 2
    ):
        raise ValueError("representative_monomer requires protein Cn or Dn, n >= 2")
    layout = build_symmetry_orbit_layout(f, like=coordinates)
    if len(layout.entity_orbits) != 1:
        raise ValueError("representative_monomer requires one complete monomer orbit")
    _, master_id, orbit = layout.entity_orbits[0]
    copies_required = int(symmetry[1:]) * (2 if symmetry.startswith("D") else 1)
    if len(orbit) != copies_required or {t for t, _ in orbit} != set(
        layout.sym_transforms
    ):
        raise ValueError("representative_monomer requires every Cn or Dn copy")
    tok = f["atom_to_token_map"].long()
    if not bool(f["is_protein"].all()):
        raise ValueError(
            "representative_monomer currently supports protein-only inputs"
        )
    atoms = next(ids for transform, ids in orbit if transform == master_id)
    tokens, token_slots = torch.unique(tok[atoms], sorted=True, return_inverse=True)
    if len(torch.unique(f["asym_id"][tokens])) != 1:
        raise ValueError(
            "Representative orbit must contain exactly one physical monomer"
        )
    copies = []
    for transform, ids in orbit:
        copy_tokens, slots = torch.unique(tok[ids], sorted=True, return_inverse=True)
        if len(ids) != len(atoms) or not torch.equal(slots, token_slots):
            raise ValueError(
                "Monomer copies have inconsistent atom/token correspondence"
            )
        if len(torch.unique(f["asym_id"][copy_tokens])) != 1:
            raise ValueError("Each symmetry copy must be one physical monomer")
        for key in (
            "is_motif_atom_with_fixed_coord",
            "is_motif_atom_with_fixed_seq",
            "is_ca",
            "ref_element",
        ):
            if not torch.equal(f[key][ids], f[key][atoms]):
                raise ValueError(f"Monomer copies disagree on {key}")
        rotation, translation = layout.sym_transforms[transform]
        copies.append((ids, copy_tokens, rotation, translation))
    all_atoms = torch.cat([c[0] for c in copies])
    all_tokens = torch.cat([c[1] for c in copies])
    n_tokens = int(tok.max()) + 1
    if (
        len(all_atoms) != coordinates.shape[1]
        or len(torch.unique(all_atoms)) != len(all_atoms)
        or len(all_tokens) != n_tokens
        or len(torch.unique(all_tokens)) != n_tokens
    ):
        raise ValueError(
            "Representative copies must cover all atoms and complete tokens exactly once"
        )
    if len(torch.unique(f["asym_id"][all_tokens])) != len(copies):
        raise ValueError("Monomer copies must belong to distinct physical chains")
    return RepresentativeMonomer(
        atoms,
        tokens,
        tuple(copies),
        layout.sym_transforms[master_id],
        coordinates.shape[1],
        n_tokens,
    )
