"""Static representative topology and FP32 orbit expansion for padded inference.

Decoder dependencies are covered by a static superset: all rows in earlier
blocks, representative rows in the last block. This preserves consumed neighbor
states without variable-size unique() operations inside a compiled CUDA graph.
Encoder, token network, key/value projections, pooling and upcast remain full.
"""

import torch
from rfd3.model.layers.batched import gather_nodes


def prepare_representative(context, *, decoder_blocks):
    """Called outside compilation once per rollout; no weights or RNG changes."""
    if context.hidden_policy != "decoder_dependencies":
        raise ValueError(
            "Padded representative inference requires decoder_dependencies"
        )
    if decoder_blocks < 1:
        raise ValueError("Padded representative inference requires a decoder block")
    all_atoms = torch.cat([copy[0] for copy in context.copies])
    inverse = torch.empty_like(all_atoms)
    inverse[all_atoms] = torch.arange(len(all_atoms), device=all_atoms.device)
    rotation, translation = context.master_transform
    return {
        "mosaic_query_atoms": context.atoms[None],
        "mosaic_query_tokens": context.tokens[None],
        "mosaic_atom_output_order": inverse[None],
        "mosaic_token_copy_slots": context.token_copy_slots[None],
        "mosaic_master_rotation": rotation.float(),
        "mosaic_master_translation": translation.float(),
        "mosaic_copy_rotations": torch.stack(
            [copy[2] for copy in context.copies]
        ).float(),
        "mosaic_copy_translations": torch.stack(
            [copy[3] for copy in context.copies]
        ).float(),
    }


def expand_coordinates(master, f):
    # This is geometry, even though it lives inside the compiled denoiser.
    # Casting to float without disabling autocast would still round matmuls.
    with torch.autocast(device_type=master.device.type, enabled=False):
        canonical = (master.float() - f["mosaic_master_translation"]) @ f[
            "mosaic_master_rotation"
        ]
        copies = canonical[:, :, None] @ f["mosaic_copy_rotations"].transpose(-1, -2)
        copies = copies + f["mosaic_copy_translations"][:, None, :]
        return gather_nodes(copies.flatten(2, 3), f["mosaic_atom_output_order"])


def expand_tokens(master, f):
    return gather_nodes(master, f["mosaic_token_copy_slots"])
