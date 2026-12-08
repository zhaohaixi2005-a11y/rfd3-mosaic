"""Experimental representative queries with full, geometry-aware neighbour context.

This changes the pretrained network's information flow. It is not an exact
factorization of all-copy inference. Only one complete protein Cn chain orbit
is supported; no atom-prefix or chain-name assumptions are used.
"""

from dataclasses import dataclass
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
    atom_query_slots: torch.Tensor
    token_query_slots: torch.Tensor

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
            "query_atoms": len(self.atoms),
            "context_atoms": self.atom_count,
            "query_tokens": len(self.tokens),
            "context_tokens": self.token_count,
            "copy_count": len(self.copies),
            "context_policy": "full_assembly_keys_values; broadcast_representative_hidden_states_after_each_block",
            "full_token_pair_encoding_retained": True,
            "full_attention_neighbour_search_retained": True,
            "equivalent_to_all_copy": False,
        }


def build_representative_monomer(
    f: dict[str, Any], coordinates: torch.Tensor
) -> RepresentativeMonomer:
    if f.get("partial_t") is not None:
        raise ValueError("representative_monomer requires full-noise diffusion")
    symmetry = str(f.get("symmetry_id", "")).upper()
    if (
        not symmetry.startswith("C")
        or not symmetry[1:].isdigit()
        or int(symmetry[1:]) < 2
    ):
        raise ValueError("representative_monomer requires protein Cn, n >= 2")
    layout = build_symmetry_orbit_layout(f, like=coordinates)
    if len(layout.entity_orbits) != 1:
        raise ValueError("representative_monomer requires one complete monomer orbit")
    _, master_id, orbit = layout.entity_orbits[0]
    if len(orbit) != int(symmetry[1:]):
        raise ValueError("representative_monomer requires every Cn copy")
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
    atom_query_slots = torch.empty(coordinates.shape[1], dtype=torch.long, device=tok.device)
    token_query_slots = torch.empty(n_tokens, dtype=torch.long, device=tok.device)
    for ids, copy_tokens, _, _ in copies:
        atom_query_slots[ids] = torch.arange(len(atoms), device=tok.device)
        token_query_slots[copy_tokens] = torch.arange(len(tokens), device=tok.device)
    return RepresentativeMonomer(
        atoms,
        tokens,
        tuple(copies),
        layout.sym_transforms[master_id],
        coordinates.shape[1],
        n_tokens,
        atom_query_slots,
        token_query_slots,
    )
