"""Bounded observation only. No forces, RNG draws or per-stage GPU synchronization."""

import time
from collections import Counter

import numpy as np
import torch
from scipy.spatial import cKDTree


def topology_metrics(xyz, *, chains, positions, ca_mask, generated, axis, center):
    xyz = np.asarray(xyz, dtype=float)
    if not np.isfinite(xyz).all():
        return {"finite": False}
    ca = xyz[ca_mask]
    cc = chains[ca_mask]
    pp = positions[ca_mask]
    delta = ca - center
    radial = delta - (delta @ axis)[:, None] * axis
    radii = np.linalg.norm(radial, axis=1)
    u = np.eye(3)[np.argmin(abs(axis))]
    u = np.cross(axis, u)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    winding = []
    for chain in dict.fromkeys(cc):
        ids = np.flatnonzero(cc == chain)
        ids = ids[np.argsort(pp[ids], kind="stable")]
        for segment in np.split(ids, np.flatnonzero(np.diff(pp[ids]) != 1) + 1):
            if len(segment) < 2:
                continue
            if np.any(radii[segment] < 1e-6):
                winding.append({"chain": int(chain), "defined": False})
                continue
            angle = np.unwrap(np.arctan2(radial[segment] @ v, radial[segment] @ u))
            winding.append(
                {
                    "chain": int(chain),
                    "defined": True,
                    "net_turns": float((angle[-1] - angle[0]) / (2 * np.pi)),
                    "absolute_turns": float(np.abs(np.diff(angle)).sum() / (2 * np.pi)),
                }
            )
    pairs = cKDTree(xyz).query_pairs(2.0, output_type="ndarray")
    if len(pairs):
        cross_chain = chains[pairs[:, 0]] != chains[pairs[:, 1]]
        distances = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=-1)
        clashes = int(np.sum(cross_chain & (distances < 2.0)))
    else:
        clashes = 0
    gen_ca = generated[ca_mask]
    return {
        "finite": True,
        "minimum_generated_CA_axis_distance_A": float(radii[gen_ca].min())
        if gen_ca.any()
        else None,
        "minimum_CA_axis_distance_A": float(radii.min()) if len(radii) else None,
        "inter_chain_retained_atom_pairs_lt2A": clashes,
        "angular_winding": winding,
    }


class ControlDiagnostics:
    def __init__(self, features, *, max_bytes=64 * 1024 * 1024, max_frames=1024):
        from rfd3.inference.symmetry.output_geometry_guard import native_labels

        tokens = features["atom_to_token_map"].detach().cpu().numpy()
        labels = np.array(native_labels(features))
        fixed = (
            features["is_motif_atom_with_fixed_coord"]
            .detach()
            .cpu()
            .numpy()
            .astype(bool)
        )
        virtual = (
            features.get("is_virtual", torch.zeros(len(tokens), dtype=torch.bool))
            .detach()
            .cpu()
            .numpy()
            .astype(bool)
        )
        hydrogen = (
            features.get("is_hydrogen", torch.zeros(len(tokens), dtype=torch.bool))
            .detach()
            .cpu()
            .numpy()
            .astype(bool)
        )
        protein = features["is_protein"].detach().cpu().numpy().astype(bool)[tokens]
        keep = (
            (fixed | (protein & np.isin(labels, ["N", "CA", "C", "O", "OXT"])))
            & ~virtual
            & ~hydrogen
        )
        self.indices = np.flatnonzero(keep)
        self.chains = features["asym_id"].detach().cpu().numpy()[tokens][keep]
        self.positions = features["residue_index"].detach().cpu().numpy()[tokens][keep]
        self.ca_mask = (labels == "CA")[keep] & protein[keep]
        self.generated = ~fixed[keep]
        self.axis = np.array([0.0, 0.0, 1.0])
        self.center = np.zeros(3)
        operators = features.get("sym_transform", {})
        matrices = []
        translations = []
        for rotation, translation in operators.values():
            r = torch.as_tensor(rotation).detach().cpu().numpy().astype(float)
            t = torch.as_tensor(translation).detach().cpu().numpy().astype(float)
            matrices.append(np.eye(3) - r)
            translations.append(t)
            if not np.allclose(r, np.eye(3)):
                values, vectors = np.linalg.eig(r)
                a = np.real(vectors[:, np.argmin(abs(values - 1))])
                a /= np.linalg.norm(a)
                self.axis = a if a[np.argmax(abs(a))] >= 0 else -a
        if matrices:
            self.center = np.linalg.lstsq(
                np.concatenate(matrices), np.concatenate(translations), rcond=None
            )[0]
        if any(not np.allclose(m @ self.axis, 0, atol=1e-5) for m in matrices):
            raise ValueError(
                "Control winding diagnostics require a shared cyclic symmetry axis"
            )
        self.max_bytes, self.max_frames = max_bytes, max_frames
        self.frames = []
        self.bytes = 0
        self.skipped = 0
        self.calls = Counter()

    def record(self, stage, coordinates, step=-1):
        self.calls[stage] += 1
        n = len(coordinates) * len(self.indices) * 3 * coordinates.element_size()
        if len(self.frames) >= self.max_frames or self.bytes + n > self.max_bytes:
            self.skipped += 1
            return
        event = None
        if coordinates.is_cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(coordinates.device))
        snapshot = coordinates.detach()[:, self.indices, :].clone()
        self.frames.append((stage, int(step), time.perf_counter(), event, snapshot))
        self.bytes += n

    def diagnostics(self):
        start = time.perf_counter()
        rows = []
        previous = None
        previous_host = None
        previous_event = None
        if self.frames and self.frames[-1][3] is not None:
            self.frames[-1][3].synchronize()
        for stage, step, host, event, snapshot in self.frames:
            array = snapshot.cpu().double().numpy()
            for batch, xyz in enumerate(array):
                row = {
                    "stage": stage,
                    "step": step,
                    "batch": batch,
                    "preceding_interval_host_seconds": None
                    if previous_host is None
                    else host - previous_host,
                    "preceding_interval_cuda_seconds": None
                    if event is None or previous_event is None
                    else previous_event.elapsed_time(event) / 1000,
                    **topology_metrics(
                        xyz,
                        chains=self.chains,
                        positions=self.positions,
                        ca_mask=self.ca_mask,
                        generated=self.generated,
                        axis=self.axis,
                        center=self.center,
                    ),
                }
                if previous is not None:
                    displacement = np.linalg.norm(xyz - previous[batch], axis=-1)
                    row.update(
                        displacement_rms_A=float(np.sqrt(np.mean(displacement**2))),
                        displacement_max_A=float(displacement.max())
                        if len(displacement)
                        else 0.0,
                    )
                rows.append(row)
            previous = array
            previous_host = host
            previous_event = event
        return {
            "schema_version": 1,
            "rows": rows,
            "calls": dict(self.calls),
            "captured_bytes": self.bytes,
            "skipped_frames": self.skipped,
            "analysis_seconds": time.perf_counter() - start,
            "axis": self.axis.tolist(),
            "center": self.center.tolist(),
            "scope": "Diagnostics only. CA axis distance is a pore proxy; open-chain angular winding is not a knot certificate. Displacement is between consecutive recorded stages without alignment. Stage intervals include observer overhead; not uninstrumented throughput.",
        }
