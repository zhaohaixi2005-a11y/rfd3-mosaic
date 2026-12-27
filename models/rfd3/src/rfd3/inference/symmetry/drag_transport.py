"""Optional sequence-local transport accompanying a rigid interface move."""

import torch


class SequenceDragTransport:
    """Translate complete generated residues with their two flanking anchors.

    The first and last generated residues follow the adjacent fixed fragment
    exactly. Intermediate translations are interpolated by sequence position.
    This preserves both boundary bond vectors (up to coordinate roundoff) and
    intra-residue geometry. It does not preserve every interior peptide bond
    or guarantee clash removal; subsequent denoising still owns those changes.
    """

    def __init__(self, features, groups, fixed_mask):
        token = features["atom_to_token_map"].detach().cpu().long()
        chains = features["asym_id"].detach().cpu().long()
        fixed = fixed_mask.detach().cpu().bool()
        owners = [-1] * len(chains)
        for group_index, indices in enumerate(groups):
            for index in torch.unique(token[indices.detach().cpu()]).tolist():
                if owners[index] not in (-1, group_index):
                    raise ValueError("Transport requires one interface owner per token")
                owners[index] = group_index
        weights = torch.zeros(len(chains), len(groups), dtype=torch.float32)
        for chain in torch.unique(chains).tolist():
            tokens = torch.where(chains == chain)[0].tolist()
            anchors = [i for i, tok in enumerate(tokens) if owners[tok] >= 0]
            if not anchors:
                raise ValueError(
                    "Transport requires an interface anchor on every chain"
                )
            for i in anchors:
                weights[tokens[i], owners[tokens[i]]] = 1
            for i in range(anchors[0]):
                weights[tokens[i], owners[tokens[anchors[0]]]] = 1
            for i in range(anchors[-1] + 1, len(tokens)):
                weights[tokens[i], owners[tokens[anchors[-1]]]] = 1
            for left, right in zip(anchors, anchors[1:]):
                count = right - left - 1
                a, b = owners[tokens[left]], owners[tokens[right]]
                if count == 1 and a != b:
                    raise ValueError(
                        "One generated residue cannot follow two different rigid anchors"
                    )
                for offset in range(count):
                    alpha = offset / (count - 1) if count > 1 else 0.0
                    weights[tokens[left + 1 + offset], a] += 1 - alpha
                    weights[tokens[left + 1 + offset], b] += alpha
        if not torch.allclose(weights.sum(-1), torch.ones(len(chains))):
            raise ValueError("Transport weights must partition every residue")
        self.movable = torch.where(~fixed_mask)[0]
        self.weights = weights[token[~fixed]].to(fixed_mask.device)

    def apply(self, coordinates, candidate, group_shifts):
        with torch.autocast(device_type=coordinates.device.type, enabled=False):
            displacement = self.weights @ group_shifts.float()
            candidate[:, self.movable] = (
                coordinates[:, self.movable] + displacement[None]
            )
        return displacement
