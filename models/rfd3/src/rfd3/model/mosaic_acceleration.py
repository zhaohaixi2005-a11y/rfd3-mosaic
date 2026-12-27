"""Opt-in network acceleration inside Mosaic's existing FP32 sampler.

Only the neural network enters autocast. Orbit projection, fixed targets, drag,
noise and Euler updates continue to use the original single-example sampler.
The padded adapter reuses the upstream tensor denoiser at B=1 and exact sizes;
it does not call the upstream sampler or introduce a second RNG stream.
"""

from contextlib import nullcontext

import torch
from rfd3.inference.batching import collate_examples, prepare_attention
from rfd3.inference.feature_schema import FEATURE_AXES
from rfd3.model.batched_representative import prepare_representative


def network_autocast(precision, device):
    if precision is None:
        return nullcontext()
    if precision not in {"32-true", "bf16-mixed"}:
        raise ValueError("Mosaic network precision must be 32-true or bf16-mixed")
    if precision == "bf16-mixed" and device.type not in {"cpu", "cuda"}:
        raise ValueError("Mosaic BF16 network execution requires CPU or CUDA")
    if (
        precision == "bf16-mixed"
        and device.type == "cuda"
        and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("This CUDA device does not support BF16")
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=precision == "bf16-mixed",
    )


class MosaicDenoiser:
    """Per-rollout adapter; never keeps features from a previous design."""

    def __init__(self, module, features, coordinates, *, backend, precision):
        self.module = module
        self.backend = backend
        self.mosaic_network_precision = precision
        self.sequence_head = module.sequence_head
        self.features = None
        self.representative_context = None
        self.padded_pruning_diagnostics = None
        if backend == "padded":
            if features.get("partial_t") is not None:
                raise ValueError(
                    "Mosaic padded denoiser currently requires full-noise inputs"
                )
            if len(features["asym_id"].unique()) > 3:
                raise ValueError(
                    "Mosaic padded denoiser currently supports at most three chains"
                )
            # Mosaic-only constraint metadata stays in the Python sampler. The
            # tensor denoiser sees only the declared upstream network features.
            batch = collate_examples(
                [
                    {
                        "feats": {
                            k: v for k, v in features.items() if k in FEATURE_AXES
                        },
                        "coord_atom_lvl_to_be_noised": coordinates,
                    }
                ]
            )
            self.features = prepare_attention(
                batch["f"],
                atom_keys=module.n_attn_keys,
                atom_neighbors=module.n_attn_seq_neighbours,
                token_keys=module.diffusion_transformer.n_keys,
                token_neighbors=module.diffusion_transformer.n_local_tokens,
            )
        elif backend != "legacy":
            raise ValueError("Mosaic denoiser backend must be legacy or padded")

    def __call__(self, *, X_noisy_L, t, f, n_recycle, **kwargs):
        with network_autocast(self.mosaic_network_precision, X_noisy_L.device):
            if self.backend == "legacy":
                result = self.module(
                    X_noisy_L=X_noisy_L, t=t, f=f, n_recycle=n_recycle, **kwargs
                )
            else:
                context = kwargs.get("representative_context")
                if context is not self.representative_context:
                    if self.representative_context is not None:
                        raise ValueError(
                            "Representative topology changed within a rollout"
                        )
                    self.features.update(
                        prepare_representative(
                            context,
                            decoder_blocks=len(self.module.decoder.atom_transformer),
                        )
                    )
                    self.representative_context = context
                    self.padded_pruning_diagnostics = {
                        "policy": "static_decoder_dependency_superset",
                        "decoder_query_atoms_per_block": [context.atom_count]
                        * (len(self.module.decoder.atom_transformer) - 1)
                        + [len(context.atoms)],
                        "decoder_key_value_atoms_per_block": [context.atom_count]
                        * len(self.module.decoder.atom_transformer),
                        "output_atoms": len(context.atoms),
                        "output_tokens": len(context.tokens),
                        "orbit_expansion_precision": "32-true",
                    }
                if kwargs.get("chunked_pairwise_embedder") is not None:
                    raise ValueError("Mosaic padded denoiser requires standard memory")
                if kwargs.get("atom_pair_bias_cache") is not None:
                    raise ValueError(
                        "Disable the legacy pair-bias cache for Mosaic padded execution"
                    )
                # Views, not cached copies: drag refreshes P_LL in place and
                # replaces Z_II. Every call consumes the latest initializer.
                init = {
                    k: kwargs[k][None, None]
                    for k in ("Q_L_init", "C_L", "P_LL", "S_I", "Z_II")
                }
                result = self.module.forward_batched(
                    X_noisy_L[None],
                    t[None],
                    self.features,
                    **init,
                    n_recycle=n_recycle,
                )
                # CUDA graphs may reuse their output storage on the next call.
                result = {
                    k: v[0].clone() if v is not None else None
                    for k, v in result.items()
                }
        # The FP32 sampler/trainer also consumes sequence logits for entropy and
        # NumPy structure export. Preserve its floating-output contract for all
        # predictions, not only coordinates. Integer sequence IDs stay integer.
        # This does not undo network rounding; subsequent arithmetic is FP32.
        return {
            k: v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
            for k, v in result.items()
        }
