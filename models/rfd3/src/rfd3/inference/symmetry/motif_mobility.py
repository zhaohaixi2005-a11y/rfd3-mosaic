"""Bounded rigid motion for complete motif symmetry orbits.

The controller is deliberately separate from atomwise diffusion.  One master
master pose is estimated from all symmetry-related observations, clamped,
and then expanded through the runtime group action.  Individual fragments or
copies never receive independent rigid motions.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Callable

import torch
from rfd3.inference.symmetry.atom_array import FIXED_TRANSFORM_ID
from rfd3.inference.symmetry.constraint_orbit import (
    ConstraintOrbitLayout,
)
from rfd3.inference.symmetry.graph_interface_guidance import (
    GraphInterfaceGuidanceConfig,
    GraphInterfacePatchState,
    GraphInterfaceTopology,
    apply_graph_interface_guidance,
    graph_interface_energy,
    graph_interface_proposal_acceptable,
    resolve_graph_interface_step_context,
)
from rfd3.inference.symmetry.scaffold_guidance import (
    BoundaryTopology,
    CyclicAxis,
    ScaffoldGuidanceConfig,
    SE3Proposal,
    insert_master_orbit,
    propose_bounded_se3_step,
    scaffold_orbit_energy,
)
from rfd3.inference.symmetry.symmetry_utils import normalize_symmetry_transforms


def mobility_window_weight(
    progress: float,
    *,
    start_fraction: float,
    end_fraction: float,
) -> float:
    """Smoothly ramp motion in/out and freeze the final denoising steps."""

    if not math.isfinite(progress):
        raise ValueError("mobility progress must be finite")
    if not 0.0 <= start_fraction < end_fraction <= 1.0:
        raise ValueError(
            "mobility fractions must satisfy " "0 <= start_fraction < end_fraction <= 1"
        )
    if progress <= start_fraction or progress >= end_fraction:
        return 0.0
    unit = (progress - start_fraction) / (end_fraction - start_fraction)
    return math.sin(math.pi * unit) ** 2


@dataclass(frozen=True)
class RigidMobilityPhase:
    """One time-normalized phase of an orbit-rigid mobility window."""

    name: str
    local_fraction: float
    response_scale: float


def rigid_mobility_phase(
    progress: float,
    *,
    start_fraction: float,
    end_fraction: float,
    capture_fraction: float = 0.40,
    settle_fraction: float = 0.40,
    capture_response_scale: float = 5.0,
    settle_response_scale: float = 2.5,
    polish_response_scale: float = 1.0,
) -> RigidMobilityPhase:
    """Return a step-count-independent schedule for movable rigid bodies.

    ``capture_fraction`` and ``settle_fraction`` are proportions of the
    component's declared active window, not absolute diffusion step numbers.
    The remaining fraction is the polish phase.  Outside the active window the
    component is frozen.  A component's hard SE(3) bounds remain authoritative
    in every phase.
    """

    if not math.isfinite(progress):
        raise ValueError("mobility progress must be finite")
    if not 0.0 <= start_fraction < end_fraction <= 1.0:
        raise ValueError(
            "mobility fractions must satisfy 0 <= start_fraction < " "end_fraction <= 1"
        )
    if not (
        0.0 < capture_fraction < 1.0
        and 0.0 < settle_fraction < 1.0
        and capture_fraction + settle_fraction < 1.0
    ):
        raise ValueError(
            "rigid mobility phase fractions must be positive and leave a "
            "nonzero polish phase"
        )
    scales = (
        capture_response_scale,
        settle_response_scale,
        polish_response_scale,
    )
    if any(not math.isfinite(scale) or scale <= 0.0 for scale in scales):
        raise ValueError("rigid mobility phase response scales must be positive")
    if progress <= start_fraction or progress >= end_fraction:
        return RigidMobilityPhase(
            name="frozen",
            local_fraction=0.0 if progress <= start_fraction else 1.0,
            response_scale=0.0,
        )
    local = (progress - start_fraction) / (end_fraction - start_fraction)
    if local < capture_fraction:
        return RigidMobilityPhase("capture", local, capture_response_scale)
    if local < capture_fraction + settle_fraction:
        return RigidMobilityPhase("settle", local, settle_response_scale)
    return RigidMobilityPhase("polish", local, polish_response_scale)


def rigid_mobility_response(
    base_response: float,
    phase: RigidMobilityPhase,
    *,
    capture_response_scale: float,
) -> float:
    """Return one phase response as a fraction of the capture amplitude.

    ``base_response`` remains the user/task sensitivity control.  The capture
    scale first establishes the largest permitted response (capped at one),
    after which settle and polish are fixed proportions of that capture
    amplitude.  This prevents a larger base response from saturating multiple
    phases and accidentally erasing the intended coarse-to-fine schedule.
    """

    if not math.isfinite(base_response) or base_response <= 0.0:
        raise ValueError("rigid mobility base response must be positive")
    if not math.isfinite(capture_response_scale) or capture_response_scale <= 0.0:
        raise ValueError("capture response scale must be positive")
    if phase.name == "frozen":
        return 0.0
    capture_response = min(1.0, base_response * capture_response_scale)
    return capture_response * phase.response_scale / capture_response_scale


def _invert_frame(points, rotation, translation):
    return torch.matmul(points - translation, rotation)


def _proper_rotation_from_cross_covariance(covariance):
    u, _, vh = torch.linalg.svd(covariance, full_matrices=False)
    correction = (
        torch.eye(
            3,
            dtype=covariance.dtype,
            device=covariance.device,
        )
        .expand(covariance.shape[0], 3, 3)
        .clone()
    )
    correction[:, -1, -1] = torch.sign(torch.linalg.det(torch.matmul(u, vh)))
    return torch.matmul(torch.matmul(u, correction), vh)


def fit_centered_rigid_pose(template, proposal):
    """Fit ``proposal = (template-c) @ R.T + c + t`` in batch."""

    if template.ndim != 3 or proposal.ndim != 3:
        raise ValueError("template and proposal must have shape [D, M, 3]")
    if template.shape[-2:] != proposal.shape[-2:]:
        raise ValueError("template and proposal atom dimensions must match")
    if template.shape[0] == 1 and proposal.shape[0] > 1:
        template = template.expand(proposal.shape[0], -1, -1)
    if template.shape[0] != proposal.shape[0]:
        raise ValueError("template and proposal batches must match")
    template_center = template.mean(dim=1)
    proposal_center = proposal.mean(dim=1)
    centered_template = template - template_center[:, None, :]
    centered_proposal = proposal - proposal_center[:, None, :]
    covariance = torch.matmul(
        centered_template.transpose(-1, -2),
        centered_proposal,
    )
    row_rotation = _proper_rotation_from_cross_covariance(covariance)
    rotation = row_rotation.transpose(-1, -2)
    translation = proposal_center - template_center
    fitted = (
        torch.matmul(
            centered_template,
            rotation.transpose(-1, -2),
        )
        + template_center[:, None, :]
        + translation[:, None, :]
    )
    rmsd = torch.sqrt(
        torch.mean(
            torch.sum(torch.square(fitted - proposal), dim=-1),
            dim=-1,
        )
    )
    return rotation, translation, rmsd


def _axis_angle(rotation):
    """Convert one proper 3x3 rotation to a stable axis and angle."""

    cosine = torch.clamp(
        (torch.trace(rotation) - 1.0) / 2.0,
        -1.0,
        1.0,
    )
    # acos(trace) invents ~0.028 degree motion for some float32 R @ R.T
    # matrices. The antisymmetric part remains zero for that no-op.
    antisymmetric = torch.stack(
        (
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        )
    )
    angle = torch.atan2(0.5 * torch.linalg.vector_norm(antisymmetric), cosine)
    angle_value = float(angle.item())
    if angle_value < 1e-7:
        return torch.tensor(
            [1.0, 0.0, 0.0],
            dtype=rotation.dtype,
            device=rotation.device,
        ), angle
    if abs(math.pi - angle_value) > 1e-4:
        axis = torch.stack(
            (
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            )
        )
        axis = axis / torch.linalg.vector_norm(axis).clamp_min(1e-8)
        return axis, angle

    diagonal = torch.clamp(
        (torch.diagonal(rotation) + 1.0) / 2.0,
        min=0.0,
    )
    largest = int(torch.argmax(diagonal).item())
    axis = torch.zeros(
        3,
        dtype=rotation.dtype,
        device=rotation.device,
    )
    axis[largest] = torch.sqrt(diagonal[largest]).clamp_min(1e-8)
    other = [index for index in range(3) if index != largest]
    axis[other[0]] = (rotation[largest, other[0]] + rotation[other[0], largest]) / (
        4.0 * axis[largest]
    )
    axis[other[1]] = (rotation[largest, other[1]] + rotation[other[1], largest]) / (
        4.0 * axis[largest]
    )
    axis = axis / torch.linalg.vector_norm(axis).clamp_min(1e-8)
    return axis, angle


def _rotation_from_axis_angle(axis, angle):
    x, y, z = axis
    zero = torch.zeros((), dtype=axis.dtype, device=axis.device)
    skew = torch.stack(
        (
            torch.stack((zero, -z, y)),
            torch.stack((z, zero, -x)),
            torch.stack((-y, x, zero)),
        )
    )
    identity = torch.eye(3, dtype=axis.dtype, device=axis.device)
    return (
        identity
        + torch.sin(angle) * skew
        + (1.0 - torch.cos(angle)) * torch.matmul(skew, skew)
    )


def _scaled_rotation(rotation, maximum_angle_radians, response):
    axis, angle = _axis_angle(rotation)
    target_angle = torch.minimum(
        angle * response,
        torch.as_tensor(
            maximum_angle_radians,
            dtype=angle.dtype,
            device=angle.device,
        ),
    )
    return _rotation_from_axis_angle(axis, target_angle)


def _clamp_vector(vector, maximum_norm):
    norm = torch.linalg.vector_norm(vector)
    scale = min(
        1.0,
        maximum_norm / max(float(norm.item()), 1e-12),
    )
    return vector * scale


@dataclass
class OrbitRigidPoseState:
    """Pose parameters for one motif orbit and diffusion batch."""

    rotation: torch.Tensor
    translation: torch.Tensor
    last_proposal_rmsd: torch.Tensor


@dataclass
class OrbitRigidMotif:
    constraint_orbit_id: str
    coupling_group_id: str
    group_indices: torch.Tensor
    group_atom_indices: torch.Tensor
    group_transform_ids: torch.Tensor
    master_atom_indices: torch.Tensor
    template_master: torch.Tensor
    maximum_translation: float
    maximum_rotation_degrees: float
    mobility_subspace: str
    proposal_source: str
    objective_ids: tuple[str, ...]
    start_fraction: float
    end_fraction: float
    response: float
    per_step_translation: float
    per_step_rotation_degrees: float
    state: OrbitRigidPoseState


class OrbitRigidMotifController:
    """Maintain bounded master-orbit poses and exact symmetry copies."""

    def __init__(
        self,
        *,
        motifs: list[OrbitRigidMotif],
        sym_transforms: dict[int, tuple[torch.Tensor, torch.Tensor]],
        base_target: torch.Tensor,
        start_fraction: float = 0.10,
        end_fraction: float = 0.85,
        response: float = 0.25,
        per_step_translation: float = 0.25,
        per_step_rotation_degrees: float = 1.0,
        capture_fraction: float = 0.40,
        settle_fraction: float = 0.40,
        capture_response_scale: float = 5.0,
        settle_response_scale: float = 2.5,
        polish_response_scale: float = 1.0,
    ):
        if not 0.0 < response <= 1.0:
            raise ValueError("motif mobility response must be in (0, 1]")
        if not math.isfinite(per_step_translation) or per_step_translation <= 0.0:
            raise ValueError("per-step translation bound must be finite and positive")
        if (
            not math.isfinite(per_step_rotation_degrees)
            or per_step_rotation_degrees <= 0.0
        ):
            raise ValueError("per-step rotation bound must be finite and positive")
        mobility_window_weight(
            0.5,
            start_fraction=start_fraction,
            end_fraction=end_fraction,
        )
        rigid_mobility_phase(
            0.5,
            start_fraction=0.0,
            end_fraction=1.0,
            capture_fraction=capture_fraction,
            settle_fraction=settle_fraction,
            capture_response_scale=capture_response_scale,
            settle_response_scale=settle_response_scale,
            polish_response_scale=polish_response_scale,
        )
        self.motifs = motifs
        self.sym_transforms = sym_transforms
        self.base_target = base_target
        self.start_fraction = start_fraction
        self.end_fraction = end_fraction
        self.response = response
        self.per_step_translation = per_step_translation
        self.per_step_rotation_degrees = per_step_rotation_degrees
        self.capture_fraction = capture_fraction
        self.settle_fraction = settle_fraction
        self.capture_response_scale = capture_response_scale
        self.settle_response_scale = settle_response_scale
        self.polish_response_scale = polish_response_scale
        self.update_calls = 0
        self.active_window_calls = 0
        self.last_update_applied = False
        self.last_joint_transaction_applied = False
        self.last_joint_packing_diagnostics: dict[str, Any] | None = None
        self._diagnostic_trajectory: list[dict[str, Any]] = []
        self._effective_pose_prior_scales: dict[str, tuple[float, float]] = {}

    def _temporal_phase(
        self,
        motif: OrbitRigidMotif,
        progress: float,
    ) -> RigidMobilityPhase:
        return rigid_mobility_phase(
            progress,
            start_fraction=motif.start_fraction,
            end_fraction=motif.end_fraction,
            capture_fraction=self.capture_fraction,
            settle_fraction=self.settle_fraction,
            capture_response_scale=self.capture_response_scale,
            settle_response_scale=self.settle_response_scale,
            polish_response_scale=self.polish_response_scale,
        )

    def _pose_guidance_config(
        self,
        config: ScaffoldGuidanceConfig,
        motif: OrbitRigidMotif,
    ) -> ScaffoldGuidanceConfig:
        """Scale a soft pose prior to the orbit's declared search range.

        The hard translation/rotation caps remain authoritative.  The prior
        only discourages gratuitous motion inside those caps, so a component
        allowed to search 15 A / 45 degrees must not receive the same narrow
        1 A / 5 degree basin as a nearly locked component.
        """

        translation_scale = max(
            float(config.translation_prior_scale),
            float(motif.maximum_translation) / 3.0,
        )
        rotation_scale = max(
            float(config.rotation_prior_scale_degrees),
            float(motif.maximum_rotation_degrees) / 3.0,
        )
        self._effective_pose_prior_scales[motif.constraint_orbit_id] = (
            translation_scale,
            rotation_scale,
        )
        return replace(
            config,
            translation_prior_scale=translation_scale,
            rotation_prior_scale_degrees=rotation_scale,
        )

    @classmethod
    def from_features(
        cls,
        f: dict[str, Any],
        fixed_target: torch.Tensor,
        *,
        normalized_symmetry_transforms=None,
        **kwargs,
    ) -> "OrbitRigidMotifController | None":
        layout = ConstraintOrbitLayout.from_features(
            f,
            atom_count=fixed_target.shape[1],
            device=fixed_target.device,
        )
        if layout is None or not layout.mobile_orbits:
            return None
        sym_transforms = normalize_symmetry_transforms(
            f["sym_transform"]
            if normalized_symmetry_transforms is None
            else normalized_symmetry_transforms,
            like=fixed_target,
            already_normalized=normalized_symmetry_transforms is not None,
        )
        if normalized_symmetry_transforms is not None:
            # The supplied registry is the existing exact-projector result,
            # not an independently fitted or re-enumerated group action.
            raw_ids = [
                int(key) for key in f["sym_transform"] if int(key) != FIXED_TRANSFORM_ID
            ]
            expected = set(raw_ids)
            if len(expected) != len(raw_ids):
                raise ValueError("Duplicate runtime symmetry transform IDs")
            if set(sym_transforms) != expected:
                raise ValueError(
                    "Normalized mobility frames do not match runtime transform IDs"
                )

        motifs = []
        default_schedule = (
            float(kwargs.get("start_fraction", 0.10)),
            float(kwargs.get("end_fraction", 0.85)),
            float(kwargs.get("response", 0.25)),
            float(kwargs.get("per_step_translation", 0.25)),
            float(kwargs.get("per_step_rotation_degrees", 1.0)),
        )
        for orbit in layout.mobile_orbits:
            if orbit.mobility_subspace not in {
                "bounded_se3",
                "radial",
                "radial_axial",
                "tilt_only",
                "radial_rotation",
                "radial_axial_rotation",
            }:
                raise ValueError(
                    "Dynamic motif conditioning does not yet execute "
                    f"mobility_subspace={orbit.mobility_subspace!r}"
                )
            if orbit.proposal_source == "hoyeung_drag_compat":
                raise ValueError(
                    "hoyeung_drag_compat is an explicit migration marker, "
                    "not a native RFD3 runtime proposal; use "
                    "denoiser_fit or scaffold_objectives"
                )
            if orbit.proposal_source not in {
                "denoiser_fit",
                "scaffold_objectives",
            }:
                raise ValueError(
                    "A mobile constraint orbit has no executable proposal " "source"
                )
            if (
                orbit.mobility_subspace
                in {
                    "radial",
                    "radial_axial",
                    "tilt_only",
                    "radial_rotation",
                    "radial_axial_rotation",
                }
                and orbit.proposal_source != "scaffold_objectives"
            ):
                raise ValueError(
                    f"{orbit.mobility_subspace} mobility requires the "
                    "topology-defined axis provided by scaffold_objectives"
                )
            schedule = orbit.schedule or default_schedule
            orbit_group_indices = torch.tensor(
                orbit.group_indices,
                dtype=torch.long,
                device=fixed_target.device,
            )
            master_indices = layout.groups[orbit.master_group_index].atom_indices
            atom_count = len(master_indices)
            compact_indices = []
            for group_index in orbit.group_indices:
                indices = layout.groups[group_index].atom_indices
                if len(indices) != atom_count:
                    raise ValueError(
                        "All mobile motif groups must have equal atom counts"
                    )
                compact_indices.append(indices)
            compact_indices_tensor = torch.stack(
                compact_indices,
                dim=0,
            )
            template_master = fixed_target[:, master_indices, :].clone()
            batch_size = fixed_target.shape[0]
            motifs.append(
                OrbitRigidMotif(
                    constraint_orbit_id=orbit.constraint_orbit_id,
                    coupling_group_id=orbit.coupling_group_id,
                    group_indices=orbit_group_indices,
                    group_atom_indices=compact_indices_tensor,
                    group_transform_ids=torch.tensor(
                        orbit.transform_ids,
                        dtype=torch.long,
                        device=fixed_target.device,
                    ),
                    master_atom_indices=master_indices,
                    template_master=template_master,
                    maximum_translation=orbit.maximum_translation,
                    maximum_rotation_degrees=(orbit.maximum_rotation_degrees),
                    mobility_subspace=orbit.mobility_subspace,
                    proposal_source=orbit.proposal_source,
                    objective_ids=orbit.objective_ids,
                    start_fraction=schedule[0],
                    end_fraction=schedule[1],
                    response=schedule[2],
                    per_step_translation=schedule[3],
                    per_step_rotation_degrees=schedule[4],
                    state=OrbitRigidPoseState(
                        rotation=torch.eye(
                            3,
                            dtype=fixed_target.dtype,
                            device=fixed_target.device,
                        )
                        .expand(batch_size, 3, 3)
                        .clone(),
                        translation=torch.zeros(
                            (batch_size, 3),
                            dtype=fixed_target.dtype,
                            device=fixed_target.device,
                        ),
                        last_proposal_rmsd=torch.zeros(
                            batch_size,
                            dtype=fixed_target.dtype,
                            device=fixed_target.device,
                        ),
                    ),
                )
            )
        return cls(
            motifs=motifs,
            sym_transforms=sym_transforms,
            base_target=fixed_target.clone(),
            **kwargs,
        )

    @staticmethod
    def _master_coordinates(motif: OrbitRigidMotif):
        center = motif.template_master.mean(dim=1)
        centered = motif.template_master - center[:, None, :]
        return (
            torch.matmul(
                centered,
                motif.state.rotation.transpose(-1, -2),
            )
            + center[:, None, :]
            + motif.state.translation[:, None, :]
        )

    @staticmethod
    def _master_coordinates_for_pose(
        motif: OrbitRigidMotif,
        rotation: torch.Tensor,
        translation: torch.Tensor,
    ) -> torch.Tensor:
        if motif.template_master.shape[0] != 1:
            raise ValueError("Scaffold-derived motif guidance supports one pose batch")
        center = motif.template_master[0].mean(dim=0)
        centered = motif.template_master[0] - center[None, :]
        return centered @ rotation.T + center[None, :] + translation[None, :]

    def materialize_target(self) -> torch.Tensor:
        """Return the dense fixed target for the current master poses."""

        target = self.base_target.clone()
        for motif in self.motifs:
            master_coordinates = self._master_coordinates(motif)
            target = insert_master_orbit(
                target,
                master_coordinates,
                motif.group_atom_indices,
                motif.group_transform_ids,
                self.sym_transforms,
            )
        return target

    def _mobile_pose_snapshot(
        self,
    ) -> tuple[OrbitRigidPoseState, ...]:
        """Clone every mobile pose for an atomic multi-controller rollback."""

        return tuple(
            OrbitRigidPoseState(
                rotation=motif.state.rotation.clone(),
                translation=motif.state.translation.clone(),
                last_proposal_rmsd=motif.state.last_proposal_rmsd.clone(),
            )
            for motif in self.motifs
        )

    def _restore_mobile_pose_snapshot(
        self,
        snapshot: tuple[OrbitRigidPoseState, ...],
    ) -> None:
        if len(snapshot) != len(self.motifs):
            raise ValueError("Mobility rollback snapshot has the wrong size")
        for motif, state in zip(self.motifs, snapshot, strict=True):
            motif.state = OrbitRigidPoseState(
                rotation=state.rotation.clone(),
                translation=state.translation.clone(),
                last_proposal_rmsd=state.last_proposal_rmsd.clone(),
            )

    def _insert_mobile_target(
        self,
        coordinates: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Restore only mobile-orbit atoms into one scaffold snapshot."""

        if coordinates.shape != target.shape:
            raise ValueError(
                "Joint packing coordinates and target must have equal shape"
            )
        updated = coordinates.clone()
        for motif in self.motifs:
            indices = torch.unique(motif.group_atom_indices.flatten())
            updated[:, indices, :] = target[:, indices, :]
        return updated

    def _inverse_average_proposal(self, motif, raw_coordinates):
        canonical_copies = []
        for group_row, transform_id_tensor in enumerate(motif.group_transform_ids):
            transform_id = int(transform_id_tensor.item())
            rotation, translation = self.sym_transforms[transform_id]
            observed = raw_coordinates[
                :,
                motif.group_atom_indices[group_row],
                :,
            ]
            canonical_copies.append(_invert_frame(observed, rotation, translation))
        return torch.stack(canonical_copies, dim=0).mean(dim=0)

    def update(
        self,
        raw_coordinates: torch.Tensor,
        *,
        progress: float,
    ) -> torch.Tensor:
        """Update mobile poses and return one dense fixed-target tensor."""

        raw_coordinates = raw_coordinates.to(
            dtype=self.base_target.dtype,
            device=self.base_target.device,
        )
        if raw_coordinates.shape != self.base_target.shape:
            raise ValueError(
                "Mobility proposal coordinates must match the fixed target " "shape"
            )
        if not torch.isfinite(raw_coordinates).all():
            raise ValueError("Mobility proposal coordinates contain NaN or Inf")
        self.update_calls += 1
        self.last_update_applied = False
        phases = [self._temporal_phase(motif, progress) for motif in self.motifs]
        windows = [0.0 if phase.name == "frozen" else 1.0 for phase in phases]
        window = max(windows, default=0.0)
        if window > 0.0:
            self.active_window_calls += 1
            # Fit every orbit before publishing any pose. A later fitting
            # error must not leave an earlier orbit tentatively committed.
            pending_states = []
            for motif, motif_window, phase in zip(self.motifs, windows, phases):
                if motif_window <= 0.0:
                    continue
                effective_response = rigid_mobility_response(
                    motif.response,
                    phase,
                    capture_response_scale=self.capture_response_scale,
                )
                proposal = self._inverse_average_proposal(
                    motif,
                    raw_coordinates,
                )
                desired_rotation, desired_translation, proposal_rmsd = (
                    fit_centered_rigid_pose(
                        motif.template_master,
                        proposal,
                    )
                )
                if not (
                    torch.isfinite(desired_rotation).all()
                    and torch.isfinite(desired_translation).all()
                    and torch.isfinite(proposal_rmsd).all()
                ):
                    raise ValueError("Rigid motif pose fitting produced NaN or Inf")
                updated_rotations = []
                updated_translations = []
                for batch_index in range(raw_coordinates.shape[0]):
                    current_rotation = motif.state.rotation[batch_index]
                    current_translation = motif.state.translation[batch_index]
                    if (
                        float(current_translation.norm())
                        > motif.maximum_translation + 1e-6
                        or math.degrees(float(_axis_angle(current_rotation)[1]))
                        > motif.maximum_rotation_degrees + 1e-5
                    ):
                        raise ValueError(
                            "current pose is outside its declared cumulative bound"
                        )
                    relative_rotation = (
                        desired_rotation[batch_index] @ current_rotation.T
                    )
                    increment = _scaled_rotation(
                        relative_rotation,
                        math.radians(motif.per_step_rotation_degrees * motif_window),
                        effective_response,
                    )
                    rotation = current_rotation
                    for scale in (2.0**-i for i in range(9)):
                        candidate_rotation = _scaled_rotation(
                            _scaled_rotation(increment, math.pi, scale)
                            @ current_rotation,
                            math.radians(motif.maximum_rotation_degrees),
                            1.0,
                        )
                        actual_angle = math.degrees(
                            float(
                                _axis_angle(candidate_rotation @ current_rotation.T)[1]
                            )
                        )
                        if (
                            actual_angle
                            <= motif.per_step_rotation_degrees * motif_window + 1e-5
                        ):
                            rotation = candidate_rotation
                            break
                    delta_translation = (
                        desired_translation[batch_index]
                        - motif.state.translation[batch_index]
                    ) * effective_response
                    delta_translation = _clamp_vector(
                        delta_translation,
                        motif.per_step_translation * motif_window,
                    )
                    translation = (
                        motif.state.translation[batch_index] + delta_translation
                    )
                    translation = _clamp_vector(
                        translation,
                        motif.maximum_translation,
                    )
                    updated_rotations.append(rotation)
                    updated_translations.append(translation)
                pending_state = OrbitRigidPoseState(
                    rotation=torch.stack(updated_rotations),
                    translation=torch.stack(updated_translations),
                    last_proposal_rmsd=proposal_rmsd,
                )
                # An exact input pose may acquire roundoff from Kabsch and
                # inverse orbit averaging; it is not an applied motion.
                tolerance = max(1e-10, 8.0 * torch.finfo(raw_coordinates.dtype).eps)
                changed = not (
                    torch.allclose(
                        pending_state.rotation,
                        motif.state.rotation,
                        atol=tolerance,
                        rtol=0.0,
                    )
                    and torch.allclose(
                        pending_state.translation,
                        motif.state.translation,
                        atol=tolerance,
                        rtol=0.0,
                    )
                )
                if not changed:
                    pending_state = replace(
                        pending_state,
                        rotation=motif.state.rotation,
                        translation=motif.state.translation,
                    )
                pending_states.append((motif, pending_state, changed))
            for motif, pending_state, changed in pending_states:
                motif.state = pending_state
                self.last_update_applied |= changed
        target = self.materialize_target()
        self._diagnostic_trajectory.append(
            self._diagnostic_snapshot(
                progress=progress,
                window_weight=window,
                extra={
                    "proposal_source": "denoiser",
                    "applied": self.last_update_applied,
                    "temporal_phases": [
                        {
                            "constraint_orbit_id": motif.constraint_orbit_id,
                            "phase": phase.name,
                            "active_window_fraction": phase.local_fraction,
                            "response_scale": phase.response_scale,
                            "effective_response": (
                                0.0
                                if phase.name == "frozen"
                                else rigid_mobility_response(
                                    motif.response,
                                    phase,
                                    capture_response_scale=(
                                        self.capture_response_scale
                                    ),
                                )
                            ),
                        }
                        for motif, phase in zip(self.motifs, phases)
                    ],
                },
            )
        )
        return target

    def update_from_scaffold(
        self,
        scaffold_coordinates: torch.Tensor,
        *,
        progress: float,
        topology: BoundaryTopology,
        axis: CyclicAxis,
        principal_axis: torch.Tensor,
        config: ScaffoldGuidanceConfig,
        apply_update: bool,
    ) -> torch.Tensor:
        """Compatibility wrapper for one scaffold-driven motif orbit."""

        if len(self.motifs) != 1:
            raise ValueError(
                "update_from_scaffold is the single-orbit compatibility "
                "entry point; use update_orbits_from_scaffold for multiple "
                "mobile motif orbits"
            )
        return self.update_orbits_from_scaffold(
            scaffold_coordinates,
            progress=progress,
            topology=topology,
            axis=axis,
            principal_axes=(principal_axis,),
            config=config,
            apply_update=apply_update,
        )

    def _joint_scaffold_energy(
        self,
        target: torch.Tensor,
        scaffold: torch.Tensor,
        *,
        topology: BoundaryTopology,
        axis: CyclicAxis | None,
        principal_axes: tuple[torch.Tensor | None, ...],
        rotations: tuple[torch.Tensor, ...],
        translations: tuple[torch.Tensor, ...],
        config: ScaffoldGuidanceConfig,
        candidate_state_resolver: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Evaluate assembly geometry once and one pose prior per orbit."""

        if not (
            len(self.motifs)
            == len(principal_axes)
            == len(rotations)
            == len(translations)
        ):
            raise ValueError(
                "Joint scaffold energy inputs must match the mobile orbit " "count"
            )
        if candidate_state_resolver is not None:
            scaffold = candidate_state_resolver(target, scaffold)
        geometry_config = replace(
            config,
            tilt_weight=0.0,
            prior_weight=0.0,
        )
        geometry = scaffold_orbit_energy(
            target,
            scaffold,
            topology,
            axis,
            config=geometry_config,
        )
        inter_orbit_clash, minimum_inter_orbit_distance = (
            self._inter_orbit_clash_energy(
                target,
                topology=topology,
                clash_distance=config.clash_distance,
            )
        )
        combined_clash = geometry.clash + inter_orbit_clash
        total = geometry.total + config.clash_weight * inter_orbit_clash
        orbit_terms = []
        for motif, principal_axis, rotation, translation in zip(
            self.motifs,
            principal_axes,
            rotations,
            translations,
        ):
            pose_config = replace(
                self._pose_guidance_config(config, motif),
                junction_weight=0.0,
                clash_weight=0.0,
            )
            pose = scaffold_orbit_energy(
                target,
                scaffold,
                topology,
                axis,
                principal_axis=principal_axis,
                pose_rotation=rotation,
                pose_translation=translation,
                config=pose_config,
            )
            total = total + pose.total
            orbit_terms.append(
                {
                    "tilt": float(pose.tilt.detach().cpu().item()),
                    "weighted_tilt": float(
                        (config.tilt_weight * pose.tilt).detach().cpu().item()
                    ),
                    "prior": float(pose.prior.detach().cpu().item()),
                    "weighted_prior": float(
                        (config.prior_weight * pose.prior).detach().cpu().item()
                    ),
                    "tilt_degrees": float(pose.tilt_degrees.detach().cpu().item()),
                }
            )
        minimum_clash_distance = torch.minimum(
            geometry.minimum_clash_distance,
            minimum_inter_orbit_distance,
        )
        return total, {
            "total": float(total.detach().cpu().item()),
            "junction": float(geometry.junction.detach().cpu().item()),
            "weighted_junction": float(
                (config.junction_weight * geometry.junction).detach().cpu().item()
            ),
            "clash": float(combined_clash.detach().cpu().item()),
            "scaffold_clash": float(geometry.clash.detach().cpu().item()),
            "inter_orbit_clash": float(inter_orbit_clash.detach().cpu().item()),
            "weighted_clash": float(
                (config.clash_weight * combined_clash).detach().cpu().item()
            ),
            "maximum_junction_error": float(
                geometry.maximum_junction_error.detach().cpu().item()
            ),
            "minimum_clash_distance": float(
                minimum_clash_distance.detach().cpu().item()
            ),
            "minimum_inter_orbit_distance": float(
                minimum_inter_orbit_distance.detach().cpu().item()
            ),
            "orbits": orbit_terms,
        }

    def _inter_orbit_clash_energy(
        self,
        target: torch.Tensor,
        *,
        topology: BoundaryTopology,
        clash_distance: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Penalize CA overlap between independently mobile motif orbits.

        The ordinary scaffold objective compares fixed motif atoms with the
        generated scaffold.  With several independently mobile orbits that is
        insufficient. The same penalty participates in local proposals and
        the final joint decision. Local gradients see the immutable other
        orbit poses; the joint decision re-evaluates all moved orbits together.
        """

        if target.ndim != 2 or target.shape[-1] != 3:
            raise ValueError("Joint motif target must have shape [L, 3]")
        zero = target.sum() * 0.0
        if len(self.motifs) < 2:
            return zero, torch.full(
                (),
                float("inf"),
                dtype=target.dtype,
                device=target.device,
            )

        fixed_ca = {
            int(value)
            for value in (topology.fixed_ca_atom_indices.detach().cpu().tolist())
        }
        orbit_ca_indices: list[torch.Tensor] = []
        for motif in self.motifs:
            indices = sorted(
                {
                    int(value)
                    for value in motif.group_atom_indices.detach()
                    .cpu()
                    .flatten()
                    .tolist()
                    if int(value) in fixed_ca
                }
            )
            orbit_ca_indices.append(
                torch.tensor(
                    indices,
                    dtype=torch.long,
                    device=target.device,
                )
            )

        penalties = []
        minimum_distances = []
        for left_index in range(len(orbit_ca_indices)):
            left = orbit_ca_indices[left_index]
            if not len(left):
                continue
            for right_index in range(left_index + 1, len(orbit_ca_indices)):
                right = orbit_ca_indices[right_index]
                if not len(right):
                    continue
                distances = torch.cdist(target[left], target[right])
                penalties.append(
                    torch.mean(torch.square(torch.relu(clash_distance - distances)))
                )
                minimum_distances.append(distances.min())
        if not penalties:
            return zero, torch.full(
                (),
                float("inf"),
                dtype=target.dtype,
                device=target.device,
            )
        return (
            torch.stack(penalties).mean(),
            torch.stack(minimum_distances).min(),
        )

    def update_orbits_from_scaffold(
        self,
        scaffold_coordinates: torch.Tensor,
        *,
        progress: float,
        topology: BoundaryTopology,
        axis: CyclicAxis | None,
        principal_axes: tuple[torch.Tensor | None, ...],
        config: ScaffoldGuidanceConfig,
        apply_update: bool,
        pose_energy: Callable[[torch.Tensor], torch.Tensor] | None = None,
        proposal_response_scale: float | None = None,
        proposal_selection_seed: int | None = None,
        candidate_validator: Callable[[torch.Tensor], dict[str, Any]] | None = None,
        candidate_state_resolver: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        | None = None,
    ) -> torch.Tensor:
        """Jointly propose and atomically apply scaffold-driven orbit poses.

        Every orbit proposal is computed from the same immutable pose
        snapshot.  Candidate poses are then materialized together and are
        accepted only when the joint assembly objective improves.  This
        Jacobi-style update makes the result independent of declaration
        order and prevents one orbit from observing another orbit's partially
        committed state.
        """

        if not self.motifs:
            raise ValueError("Scaffold guidance requires a mobile motif orbit")
        if len(principal_axes) != len(self.motifs):
            raise ValueError(
                "principal_axes must contain one axis per mobile motif orbit"
            )
        axis_dependent_subspaces = {
            "radial",
            "radial_axial",
            "tilt_only",
            "radial_rotation",
            "radial_axial_rotation",
        }
        if axis is None:
            requested = sorted(
                {
                    motif.mobility_subspace
                    for motif in self.motifs
                    if motif.mobility_subspace in axis_dependent_subspaces
                }
            )
            if requested:
                raise ValueError(
                    "Axis-dependent motif mobility requires a runtime Cn/Dn "
                    "primary axis; requested subspaces: " + ", ".join(requested)
                )
        if self.base_target.shape[0] != 1:
            raise ValueError("Scaffold-derived motif guidance supports one pose batch")
        scaffold = scaffold_coordinates.to(
            dtype=self.base_target.dtype,
            device=self.base_target.device,
        )
        if scaffold.shape != self.base_target.shape:
            raise ValueError(
                "Scaffold guidance coordinates must match the fixed target " "shape"
            )
        if not torch.isfinite(scaffold).all():
            raise ValueError("Scaffold guidance coordinates contain NaN or Inf")
        if proposal_response_scale is not None and (
            not math.isfinite(proposal_response_scale) or proposal_response_scale <= 0
        ):
            raise ValueError("proposal_response_scale must be finite and positive")
        if proposal_selection_seed is not None and proposal_selection_seed < 0:
            raise ValueError("proposal_selection_seed cannot be negative")

        self.update_calls += 1
        self.last_update_applied = False
        phases = tuple(self._temporal_phase(motif, progress) for motif in self.motifs)
        windows = tuple(0.0 if phase.name == "frozen" else 1.0 for phase in phases)
        window = max(windows, default=0.0)
        extra: dict[str, Any] = {
            "proposal_source": "scaffold_boundary",
            "proposal_only": not apply_update,
            "accepted": False,
            "applied": False,
            "atomic_joint_acceptance": True,
            "orbit_proposals": [],
            "objective_weights": {
                "junction": config.junction_weight,
                "clash": config.clash_weight,
                "tilt": config.tilt_weight,
                "prior": config.prior_weight,
            },
            "external_response_scale": (
                None
                if proposal_response_scale is None
                else float(proposal_response_scale)
            ),
            "temporal_phase_policy": {
                "basis": "fraction_of_component_active_window",
                "capture_fraction": self.capture_fraction,
                "settle_fraction": self.settle_fraction,
                "polish_fraction": (1.0 - self.capture_fraction - self.settle_fraction),
                "capture_response_scale": self.capture_response_scale,
                "settle_response_scale": self.settle_response_scale,
                "polish_response_scale": self.polish_response_scale,
                "capture_pose_search": "deterministic_bounded_se3_multistart",
                "capture_candidate_selection": (
                    "seeded_near_optimal_gain_pool"
                    if proposal_selection_seed is not None
                    else "minimum_energy"
                ),
                "minimum_best_gain_fraction": 0.75,
                "settle_polish_pose_search": "projected_gradient_line_search",
            },
        }
        if window > 0.0:
            self.active_window_calls += 1
            baseline_target = self.materialize_target()[0]
            current_rotations = tuple(
                motif.state.rotation[0].clone() for motif in self.motifs
            )
            current_translations = tuple(
                motif.state.translation[0].clone() for motif in self.motifs
            )
            proposed_rotations = list(current_rotations)
            proposed_translations = list(current_translations)
            proposals: list[SE3Proposal | None] = []

            for orbit_index, (
                motif,
                motif_window,
                temporal_phase,
                principal_axis,
            ) in enumerate(zip(self.motifs, windows, phases, principal_axes)):
                current_rotation = current_rotations[orbit_index]
                current_translation = current_translations[orbit_index]
                if motif_window <= 0.0:
                    proposals.append(None)
                    extra["orbit_proposals"].append(
                        {
                            "orbit_index": orbit_index,
                            "constraint_orbit_id": (motif.constraint_orbit_id),
                            "component_id": motif.coupling_group_id,
                            "temporal_phase": temporal_phase.name,
                            "active": False,
                            "accepted": False,
                            "committed": False,
                        }
                    )
                    continue

                pose_guidance_config = self._pose_guidance_config(
                    config,
                    motif,
                )

                translation_basis = None
                rotation_basis = None
                axis_required = motif.mobility_subspace != "bounded_se3"
                if axis_required and axis is None:
                    raise ValueError(
                        f"Mobility subspace {motif.mobility_subspace!r} "
                        "requires a declared cyclic symmetry axis"
                    )
                maximum_step_rotation = motif.per_step_rotation_degrees * motif_window
                maximum_total_rotation = motif.maximum_rotation_degrees
                temporal_response = rigid_mobility_response(
                    motif.response,
                    temporal_phase,
                    capture_response_scale=self.capture_response_scale,
                )
                response_scale = temporal_response
                if proposal_response_scale is not None:
                    # Interface-quality adaptation may make an early proposal
                    # more conservative, but it may never override the
                    # time-based settle/polish ceiling with a late large jump.
                    response_scale = min(
                        response_scale,
                        proposal_response_scale,
                    )
                effective_response = min(1.0, response_scale)
                rotation_step_size = (
                    motif.per_step_rotation_degrees * effective_response * motif_window
                )
                if motif.mobility_subspace == "bounded_se3" and axis is not None:
                    # Full SE(3) is unchanged mathematically, but expressing
                    # the capture proposals in the local cyclic frame makes
                    # the multi-start set physically interpretable: signed
                    # radial, tangential and axial moves plus rotations about
                    # the same three axes.  The basis spans R^3, so no degree
                    # of freedom is removed.
                    axis_direction = axis.direction.to(
                        dtype=current_translation.dtype,
                        device=current_translation.device,
                    )
                    axis_direction = axis_direction / torch.linalg.vector_norm(
                        axis_direction
                    )
                    axis_point = axis.point.to(
                        dtype=current_translation.dtype,
                        device=current_translation.device,
                    )
                    master_center = (
                        motif.template_master[0].mean(dim=0) + current_translation
                    )
                    offset = master_center - axis_point
                    radial = (
                        offset
                        - torch.dot(
                            offset,
                            axis_direction,
                        )
                        * axis_direction
                    )
                    radial_norm = torch.linalg.vector_norm(radial)
                    if float(radial_norm.item()) <= 1e-8:
                        raise ValueError(
                            "Symmetry-aligned bounded SE(3) capture is undefined "
                            "for a motif centered on the symmetry axis"
                        )
                    radial = radial / radial_norm
                    tangential = torch.linalg.cross(axis_direction, radial)
                    tangential = tangential / torch.linalg.vector_norm(tangential)
                    translation_basis = torch.stack(
                        (radial, tangential, axis_direction),
                        dim=0,
                    )
                    rotation_basis = translation_basis.to(
                        dtype=current_rotation.dtype,
                        device=current_rotation.device,
                    )
                if motif.mobility_subspace == "tilt_only":
                    assert axis is not None
                    axis_direction = axis.direction.to(
                        dtype=current_translation.dtype,
                        device=current_translation.device,
                    )
                    axis_direction = axis_direction / torch.linalg.vector_norm(
                        axis_direction
                    )
                    # Pick the Cartesian direction least parallel to the
                    # symmetry axis, then build an orthonormal basis for the
                    # plane perpendicular to it.  Projecting the infinitesimal
                    # rotation vector into this plane permits tilt while
                    # forbidding axial twist.  Translation is explicitly
                    # projected into the empty subspace.
                    reference_index = int(
                        torch.argmin(torch.abs(axis_direction)).item()
                    )
                    reference = torch.zeros_like(axis_direction)
                    reference[reference_index] = 1.0
                    tilt_axis_1 = torch.linalg.cross(
                        axis_direction,
                        reference,
                    )
                    tilt_axis_1 = tilt_axis_1 / torch.linalg.vector_norm(tilt_axis_1)
                    tilt_axis_2 = torch.linalg.cross(
                        axis_direction,
                        tilt_axis_1,
                    )
                    tilt_axis_2 = tilt_axis_2 / torch.linalg.vector_norm(tilt_axis_2)
                    translation_basis = torch.empty(
                        (0, 3),
                        dtype=current_translation.dtype,
                        device=current_translation.device,
                    )
                    rotation_basis = torch.stack(
                        (tilt_axis_1, tilt_axis_2),
                        dim=0,
                    )
                    maximum_step_translation = 0.0
                    maximum_total_translation = 0.0
                    translation_step_size = 0.0
                if motif.mobility_subspace in {
                    "radial",
                    "radial_axial",
                    "radial_rotation",
                    "radial_axial_rotation",
                }:
                    assert axis is not None
                    axis_direction = axis.direction.to(
                        dtype=current_translation.dtype,
                        device=current_translation.device,
                    )
                    axis_direction = axis_direction / torch.linalg.vector_norm(
                        axis_direction
                    )
                    axis_point = axis.point.to(
                        dtype=current_translation.dtype,
                        device=current_translation.device,
                    )
                    master_center = (
                        motif.template_master[0].mean(dim=0) + current_translation
                    )
                    offset = master_center - axis_point
                    radial = (
                        offset
                        - torch.dot(
                            offset,
                            axis_direction,
                        )
                        * axis_direction
                    )
                    radial_norm = torch.linalg.vector_norm(radial)
                    if float(radial_norm.item()) <= 1e-8:
                        raise ValueError(
                            "Radial mobility is undefined for a motif "
                            "centered on the symmetry axis"
                        )
                    radial = radial / radial_norm
                    translation_basis = radial[None, :]
                    if motif.mobility_subspace in {
                        "radial_axial",
                        "radial_axial_rotation",
                    }:
                        translation_basis = torch.stack(
                            (radial, axis_direction),
                            dim=0,
                        )
                    if motif.mobility_subspace in {
                        "radial",
                        "radial_axial",
                    }:
                        rotation_basis = torch.empty(
                            (0, 3),
                            dtype=current_rotation.dtype,
                            device=current_rotation.device,
                        )
                        maximum_step_rotation = 0.0
                        maximum_total_rotation = 0.0
                        rotation_step_size = 0.0

                def energy_function(
                    rotation,
                    translation,
                    *,
                    active_motif=motif,
                    active_principal_axis=principal_axis,
                    active_config=pose_guidance_config,
                ):
                    master = self._master_coordinates_for_pose(
                        active_motif,
                        rotation,
                        translation,
                    )
                    candidate_target = insert_master_orbit(
                        baseline_target,
                        master,
                        active_motif.group_atom_indices,
                        active_motif.group_transform_ids,
                        self.sym_transforms,
                    )
                    energy = scaffold_orbit_energy(
                        candidate_target,
                        scaffold[0]
                        if candidate_state_resolver is None
                        else candidate_state_resolver(candidate_target, scaffold[0]),
                        topology,
                        axis,
                        principal_axis=active_principal_axis,
                        pose_rotation=rotation,
                        pose_translation=translation,
                        config=active_config,
                    )
                    inter_orbit_clash, _ = self._inter_orbit_clash_energy(
                        candidate_target,
                        topology=topology,
                        clash_distance=active_config.clash_distance,
                    )
                    weighted_inter_orbit = (
                        active_config.clash_weight * inter_orbit_clash
                    )
                    energy = replace(
                        energy,
                        total=energy.total + weighted_inter_orbit,
                        weighted_terms={
                            **energy.weighted_terms,
                            "inter_orbit_clash": weighted_inter_orbit,
                        },
                    )
                    if pose_energy is not None:
                        packing = pose_energy(candidate_target)
                        if packing.ndim != 0 or not torch.isfinite(packing):
                            raise ValueError(
                                "Additional motif pose energy must be one "
                                "finite scalar"
                            )
                        # Keep the established diagnostics schema while making
                        # the actual SE(3) gradient packing-aware.  The outer
                        # atomic transaction records the packing contribution
                        # separately and is still the authoritative acceptor.
                        energy = replace(
                            energy,
                            total=energy.total + packing,
                            weighted_terms={
                                **energy.weighted_terms,
                                "additional_pose": packing,
                            },
                        )
                    return energy

                def validate_pose(rotation, translation, *, active_motif=motif):
                    master = self._master_coordinates_for_pose(
                        active_motif,
                        rotation,
                        translation,
                    )
                    target = insert_master_orbit(
                        baseline_target,
                        master,
                        active_motif.group_atom_indices,
                        active_motif.group_transform_ids,
                        self.sym_transforms,
                    )
                    return candidate_validator(
                        self._insert_mobile_target(
                            scaffold,
                            target[None, ...],
                        )
                    )

                proposal = propose_bounded_se3_step(
                    current_rotation,
                    current_translation,
                    energy_function,
                    candidate_validator=(
                        validate_pose if candidate_validator is not None else None
                    ),
                    maximum_step_translation=(
                        maximum_step_translation
                        if motif.mobility_subspace == "tilt_only"
                        else motif.per_step_translation * motif_window
                    ),
                    maximum_step_rotation_degrees=maximum_step_rotation,
                    maximum_total_translation=(
                        maximum_total_translation
                        if motif.mobility_subspace == "tilt_only"
                        else motif.maximum_translation
                    ),
                    maximum_total_rotation_degrees=maximum_total_rotation,
                    translation_step_size=(
                        translation_step_size
                        if motif.mobility_subspace == "tilt_only"
                        else motif.per_step_translation
                        * effective_response
                        * motif_window
                    ),
                    rotation_step_size_degrees=rotation_step_size,
                    translation_basis=translation_basis,
                    rotation_basis=rotation_basis,
                    deterministic_multistart=(temporal_phase.name == "capture"),
                    selection_seed=(
                        int(proposal_selection_seed)
                        + self.update_calls * 1_000_003
                        + int.from_bytes(
                            hashlib.sha256(
                                motif.constraint_orbit_id.encode("utf-8")
                            ).digest()[:8],
                            "big",
                        )
                        if temporal_phase.name == "capture"
                        and proposal_selection_seed is not None
                        else None
                    ),
                )
                proposals.append(proposal)
                if proposal.accepted:
                    proposed_rotations[orbit_index] = proposal.rotation
                    proposed_translations[orbit_index] = proposal.translation
                with torch.no_grad():
                    local_initial = energy_function(
                        current_rotation,
                        current_translation,
                    ).detached_dict()
                    local_proposed = energy_function(
                        proposal.rotation,
                        proposal.translation,
                    ).detached_dict()
                tracked_terms = (
                    "total",
                    "junction",
                    "clash",
                    "tilt",
                    "prior",
                )
                extra["orbit_proposals"].append(
                    {
                        "orbit_index": orbit_index,
                        "constraint_orbit_id": motif.constraint_orbit_id,
                        "component_id": motif.coupling_group_id,
                        "objective_ids": list(motif.objective_ids),
                        "mobility_subspace": motif.mobility_subspace,
                        "temporal_phase": temporal_phase.name,
                        "active_window_fraction": temporal_phase.local_fraction,
                        "temporal_response_scale": (temporal_phase.response_scale),
                        "effective_response_scale": response_scale,
                        "effective_response": effective_response,
                        "active": True,
                        "accepted": proposal.accepted,
                        "committed": False,
                        "line_search_scale": proposal.line_search_scale,
                        "gradient_norms": {
                            "rotation_unprojected": (proposal.rotation_gradient_norm),
                            "translation_unprojected": (
                                proposal.translation_gradient_norm
                            ),
                            "rotation_projected": (
                                proposal.projected_rotation_gradient_norm
                            ),
                            "translation_projected": (
                                proposal.projected_translation_gradient_norm
                            ),
                        },
                        "line_search_trials": [
                            dict(trial) for trial in proposal.line_search_trials
                        ],
                        "objective": {
                            "initial": local_initial,
                            "proposed": local_proposed,
                            "weighted_term_gradients": proposal.objective_gradients,
                            "delta": {
                                term: local_proposed[term] - local_initial[term]
                                for term in tracked_terms
                            },
                        },
                        "proposed_translation": [
                            float(value)
                            for value in proposal.translation.detach().cpu().tolist()
                        ],
                        "proposed_delta_translation": [
                            float(value)
                            for value in (
                                proposal.delta_translation.detach().cpu().tolist()
                            )
                        ],
                        "proposed_delta_rotation_degrees": math.degrees(
                            float(
                                _axis_angle(proposal.delta_rotation)[1]
                                .detach()
                                .cpu()
                                .item()
                            )
                        ),
                    }
                )

            # A Jacobi proposal can overshoot only when combined. Backtrack
            # the whole transaction, using one scale for every orbit, rather
            # than discarding useful motion or committing an ordered subset.
            def additional_energy(target):
                value = (
                    target.sum() * 0.0 if pose_energy is None else pose_energy(target)
                )
                if value.ndim != 0 or not torch.isfinite(value):
                    raise ValueError(
                        "Additional joint motif pose energy must be one finite scalar"
                    )
                return value

            with torch.no_grad():
                initial_total, initial_terms = self._joint_scaffold_energy(
                    baseline_target,
                    scaffold[0],
                    topology=topology,
                    axis=axis,
                    principal_axes=principal_axes,
                    rotations=current_rotations,
                    translations=current_translations,
                    config=config,
                    candidate_state_resolver=candidate_state_resolver,
                )
                initial_pose_energy = additional_energy(baseline_target)
                initial_total = initial_total + initial_pose_energy
            any_candidate = any(p is not None and p.accepted for p in proposals)
            full_rotations = tuple(proposed_rotations)
            full_translations = tuple(proposed_translations)
            joint_accepted = False
            joint_trials = []
            joint_scale = 0.0
            proposed_total, proposed_terms = initial_total, initial_terms
            proposed_pose_energy = initial_pose_energy
            geometry = {"accepted": False, "reason": "no_evaluated_candidate"}
            # No-op proposals still receive diagnostics, but need no retries.
            scales = tuple(2.0**-i for i in range(9)) if any_candidate else (1.0,)
            for scale in scales:
                rotations = tuple(
                    full
                    if scale == 1.0
                    else _scaled_rotation(full @ old.T, math.pi, scale) @ old
                    for old, full in zip(current_rotations, full_rotations)
                )
                translations = tuple(
                    old + scale * (full - old)
                    for old, full in zip(current_translations, full_translations)
                )
                bounds_ok = all(
                    float(t.norm()) <= m.maximum_translation + 1e-6
                    and float((t - old_t).norm()) <= m.per_step_translation + 1e-6
                    and math.degrees(float(_axis_angle(r)[1]))
                    <= m.maximum_rotation_degrees + 1e-5
                    and math.degrees(float(_axis_angle(r @ old_r.T)[1]))
                    <= m.per_step_rotation_degrees + 1e-5
                    for m, r, t, old_r, old_t in zip(
                        self.motifs,
                        rotations,
                        translations,
                        current_rotations,
                        current_translations,
                    )
                )
                if not bounds_ok:
                    joint_trials.append(
                        {
                            "scale": scale,
                            "accepted": False,
                            "first_rejection_reason": "motion_bounds",
                        }
                    )
                    continue
                candidate_target = baseline_target.clone()
                for motif, rotation, translation in zip(
                    self.motifs, rotations, translations
                ):
                    candidate_target = insert_master_orbit(
                        candidate_target,
                        self._master_coordinates_for_pose(motif, rotation, translation),
                        motif.group_atom_indices,
                        motif.group_transform_ids,
                        self.sym_transforms,
                    )
                geometry = (
                    candidate_validator(
                        self._insert_mobile_target(
                            scaffold, candidate_target[None, ...]
                        )
                    )
                    if candidate_validator is not None
                    else {"accepted": True}
                )
                if not geometry["accepted"]:
                    joint_trials.append(
                        {
                            "scale": scale,
                            "accepted": False,
                            "first_rejection_reason": "geometry_guard",
                            "geometry_guard": geometry,
                            "energy_evaluated": False,
                            "total": None,
                            "objective_terms": {},
                            "additional_pose_energy": None,
                        }
                    )
                    continue
                with torch.no_grad():
                    proposed_total, proposed_terms = self._joint_scaffold_energy(
                        candidate_target,
                        scaffold[0],
                        topology=topology,
                        axis=axis,
                        principal_axes=principal_axes,
                        rotations=rotations,
                        translations=translations,
                        config=config,
                        candidate_state_resolver=candidate_state_resolver,
                    )
                    proposed_pose_energy = additional_energy(candidate_target)
                    proposed_total = proposed_total + proposed_pose_energy
                finite = bool(torch.isfinite(proposed_total))
                improves = (
                    finite and float(proposed_total) < float(initial_total) - 1e-12
                )
                joint_accepted = bool(
                    any_candidate and improves and geometry["accepted"]
                )
                reason = (
                    "no_local_candidate"
                    if not any_candidate
                    else "nonfinite_energy"
                    if not finite
                    else "geometry_guard"
                    if not geometry["accepted"]
                    else "no_energy_decrease"
                    if not improves
                    else None
                )
                joint_trials.append(
                    {
                        "scale": scale,
                        "accepted": joint_accepted,
                        "first_rejection_reason": reason,
                        "geometry_guard": geometry,
                        "total": float(proposed_total),
                        "objective_terms": proposed_terms,
                        "additional_pose_energy": float(proposed_pose_energy),
                    }
                )
                if joint_accepted:
                    proposed_rotations = list(rotations)
                    proposed_translations = list(translations)
                    joint_scale = scale
                    break
            extra.update(
                {
                    "accepted": joint_accepted,
                    "joint_decision": "accepted" if joint_accepted else "rejected",
                    "joint_line_search_scale": joint_scale,
                    "joint_line_search_trials": joint_trials,
                    "initial_energy": initial_terms,
                    "proposed_energy": proposed_terms,
                    "geometry_guard": geometry,
                    "additional_pose_energy": {
                        "initial": float(initial_pose_energy),
                        "proposed": float(proposed_pose_energy),
                        "delta": float(proposed_pose_energy - initial_pose_energy),
                    },
                    "joint_energy_delta": float(proposed_total) - float(initial_total),
                }
            )
            for record, recorded_proposal in zip(
                extra["orbit_proposals"],
                proposals,
            ):
                record["committed"] = bool(
                    apply_update
                    and joint_accepted
                    and recorded_proposal is not None
                    and recorded_proposal.accepted
                )
            for record, old_r, old_t, new_r, new_t in zip(
                extra["orbit_proposals"],
                current_rotations,
                current_translations,
                proposed_rotations,
                proposed_translations,
            ):
                record["committed_translation_step_angstrom"] = (
                    float((new_t - old_t).norm()) if record["committed"] else 0.0
                )
                record["committed_rotation_step_degrees"] = (
                    math.degrees(float(_axis_angle(new_r @ old_r.T)[1]))
                    if record["committed"]
                    else 0.0
                )
            if apply_update and joint_accepted:
                for motif, rotation, translation in zip(
                    self.motifs,
                    proposed_rotations,
                    proposed_translations,
                ):
                    motif.state = OrbitRigidPoseState(
                        rotation=rotation[None, ...],
                        translation=translation[None, ...],
                        last_proposal_rmsd=torch.zeros_like(
                            motif.state.last_proposal_rmsd
                        ),
                    )
                self.last_update_applied = True
                extra["applied"] = True

        target = self.materialize_target()
        self._diagnostic_trajectory.append(
            self._diagnostic_snapshot(
                progress=progress,
                window_weight=window,
                extra=extra,
            )
        )
        return target

    def update_orbits_with_interface_packing(
        self,
        scaffold_coordinates: torch.Tensor,
        features: dict[str, Any],
        *,
        progress: float,
        topology: BoundaryTopology,
        axis: CyclicAxis | None,
        principal_axes: tuple[torch.Tensor | None, ...],
        scaffold_config: ScaffoldGuidanceConfig,
        interface_topology: GraphInterfaceTopology,
        interface_config: GraphInterfaceGuidanceConfig,
        patch_state: GraphInterfacePatchState,
        projector: Callable[[torch.Tensor], torch.Tensor],
        apply_update: bool,
        capture_response_scale: float = 1.0,
        expand_response_scale: float = 1.0,
        polish_response_scale: float = 1.0,
        additional_state_energy: Callable[[torch.Tensor], torch.Tensor] | None = None,
        proposal_selection_seed: int | None = None,
        candidate_validator: Callable[[torch.Tensor], dict[str, Any]] | None = None,
        candidate_state_resolver: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Propose motif poses and generated packing as one transaction.

        The historical runtime updated the motif target before Euler and the
        generated interface after Euler.  Each controller could therefore
        accept a locally improving move that made the other controller's
        geometry worse.  This method snapshots both mutable states, proposes
        a symmetry-projected generated patch and bounded motif poses from the
        same scaffold, then accepts or rolls back the complete transaction.

        An optional additional energy receives the complete [L, 3] state.
        Core, routing and capture terms participate in both the pose gradient
        and the final comparison; topology needed only for final continuity
        does not introduce an energy term.
        """

        if scaffold_coordinates.shape != self.base_target.shape:
            raise ValueError("Joint packing scaffold must match the motif target shape")
        if self.base_target.shape[0] != 1:
            raise ValueError("Joint packing mobility supports one pose batch")
        phase_response_scales = {
            "capture": float(capture_response_scale),
            "expand": float(expand_response_scale),
            "polish": float(polish_response_scale),
        }
        if any(
            not math.isfinite(value) or value <= 0.0
            for value in phase_response_scales.values()
        ):
            raise ValueError(
                "Joint packing phase response scales must be finite and positive"
            )
        self.last_joint_transaction_applied = False
        pose_snapshot = self._mobile_pose_snapshot()
        patch_snapshot = dict(patch_state.assignments)
        patch_locked_snapshot = bool(patch_state.locked)
        patch_lock_reason_snapshot = patch_state.lock_reason

        def rollback_mutable_state() -> None:
            self._restore_mobile_pose_snapshot(pose_snapshot)
            patch_state.assignments.clear()
            patch_state.assignments.update(patch_snapshot)
            patch_state.locked = patch_locked_snapshot
            patch_state.lock_reason = patch_lock_reason_snapshot
            self.last_update_applied = False

        baseline_target = self.materialize_target()
        baseline_coordinates = self._insert_mobile_target(
            scaffold_coordinates,
            baseline_target,
        )
        baseline_rotations = tuple(
            motif.state.rotation[0].clone() for motif in self.motifs
        )
        baseline_translations = tuple(
            motif.state.translation[0].clone() for motif in self.motifs
        )
        baseline_scaffold_total, baseline_scaffold_terms = self._joint_scaffold_energy(
            baseline_target[0],
            baseline_coordinates[0],
            topology=topology,
            axis=axis,
            principal_axes=principal_axes,
            rotations=baseline_rotations,
            translations=baseline_translations,
            config=scaffold_config,
            candidate_state_resolver=candidate_state_resolver,
        )

        def resolve_state(coordinates: torch.Tensor) -> torch.Tensor:
            if candidate_state_resolver is None:
                return coordinates
            return candidate_state_resolver(coordinates[0], coordinates[0])[None]

        def extra_energy(coordinates: torch.Tensor) -> torch.Tensor:
            if additional_state_energy is None:
                return coordinates.new_zeros(())
            value = additional_state_energy(resolve_state(coordinates)[0])
            if value.ndim != 0 or not torch.isfinite(value):
                raise ValueError(
                    "Additional joint state energy must be one finite scalar"
                )
            return value

        baseline_extra = extra_energy(baseline_coordinates)

        try:
            step_context = resolve_graph_interface_step_context(
                baseline_coordinates,
                interface_topology,
                progress=progress,
                config=interface_config,
                patch_state=patch_state,
            )
            patch_state.assignments = dict(step_context.patch_assignments)
            packed_coordinates, packing_step = apply_graph_interface_guidance(
                baseline_coordinates,
                features,
                interface_topology,
                progress=progress,
                config=interface_config,
                projector=projector,
                patch_state=patch_state,
                candidate_validator=candidate_validator,
                step_context=step_context,
            )
        except Exception:
            rollback_mutable_state()
            raise
        adaptive_phase = step_context.adaptive_phase

        def packing_energy(coordinates: torch.Tensor):
            # Both controllers and their outer acceptance must optimize the
            # same discrete patch, phase weights, annealed contact prior and
            # capture radius. Scoring rigid poses with the raw config made
            # them optimize a different objective from the generated patch.
            return graph_interface_energy(
                resolve_state(coordinates),
                interface_topology,
                step_context.effective_config,
                target_ca_distance_override=step_context.target_ca_distance,
                patch_assignments=step_context.patch_assignments,
            )

        try:
            baseline_graph = packing_energy(baseline_coordinates)
        except Exception:
            rollback_mutable_state()
            raise
        if adaptive_phase not in phase_response_scales:
            rollback_mutable_state()
            raise ValueError(f"Unknown joint packing adaptive phase {adaptive_phase!r}")
        proposal_response_scale = phase_response_scales[adaptive_phase]

        def packing_aware_pose_energy(
            candidate_target: torch.Tensor,
        ) -> torch.Tensor:
            candidate_coordinates = self._insert_mobile_target(
                packed_coordinates,
                candidate_target[None, ...],
            )
            return packing_energy(candidate_coordinates).total + extra_energy(
                candidate_coordinates
            )

        try:
            self.update_orbits_from_scaffold(
                packed_coordinates,
                progress=progress,
                topology=topology,
                axis=axis,
                principal_axes=principal_axes,
                config=scaffold_config,
                # Commit provisionally.  The joint decision below is
                # authoritative and restores this snapshot on any failure or
                # proposal-only run.
                apply_update=True,
                pose_energy=packing_aware_pose_energy,
                proposal_response_scale=proposal_response_scale,
                proposal_selection_seed=proposal_selection_seed,
                candidate_validator=candidate_validator,
                candidate_state_resolver=candidate_state_resolver,
            )
        except Exception:
            rollback_mutable_state()
            raise
        motif_pose_changed = bool(self.last_update_applied)
        try:
            candidate_target = self.materialize_target()
            candidate_coordinates = self._insert_mobile_target(
                packed_coordinates,
                candidate_target,
            )
            geometry = (
                candidate_validator(candidate_coordinates)
                if candidate_validator is not None
                else {"accepted": True}
            )
            if geometry["accepted"]:
                candidate_graph = packing_energy(candidate_coordinates)
                candidate_rotations = tuple(
                    motif.state.rotation[0] for motif in self.motifs
                )
                candidate_translations = tuple(
                    motif.state.translation[0] for motif in self.motifs
                )
                candidate_scaffold_total, candidate_scaffold_terms = (
                    self._joint_scaffold_energy(
                        candidate_target[0],
                        candidate_coordinates[0],
                        topology=topology,
                        axis=axis,
                        principal_axes=principal_axes,
                        rotations=candidate_rotations,
                        translations=candidate_translations,
                        config=scaffold_config,
                        candidate_state_resolver=candidate_state_resolver,
                    )
                )
                candidate_extra = extra_energy(candidate_coordinates)
            else:
                candidate_graph = baseline_graph
                candidate_scaffold_total, candidate_scaffold_terms = (
                    baseline_scaffold_total,
                    baseline_scaffold_terms,
                )
                candidate_extra = baseline_extra
        except Exception:
            rollback_mutable_state()
            raise

        baseline_total = baseline_graph.total + baseline_scaffold_total + baseline_extra
        candidate_total = (
            candidate_graph.total + candidate_scaffold_total + candidate_extra
        )
        packing_improved = bool(
            torch.isfinite(candidate_graph.total)
            and float(candidate_graph.total.detach().cpu().item())
            < float(baseline_graph.total.detach().cpu().item()) - 1.0e-10
        )
        packing_decision: dict[str, Any] = {}
        packing_contract_safe = graph_interface_proposal_acceptable(
            baseline_graph,
            candidate_graph,
            step_context.effective_config,
            decision=packing_decision,
        )

        def minimum_not_worse(
            initial: torch.Tensor,
            candidate: torch.Tensor,
        ) -> bool:
            initial_value = float(initial.min().detach().cpu().item())
            candidate_value = float(candidate.min().detach().cpu().item())
            required = (
                interface_config.clash_ca_distance
                if initial_value >= interface_config.clash_ca_distance
                else initial_value
            )
            return candidate_value >= required - 1.0e-6

        edge_safe = minimum_not_worse(
            baseline_graph.minimum_distances,
            candidate_graph.minimum_distances,
        )
        global_safe = minimum_not_worse(
            baseline_graph.minimum_global_safety_distance.reshape(1),
            candidate_graph.minimum_global_safety_distance.reshape(1),
        )
        baseline_junction = float(baseline_graph.junction.detach().cpu().item())
        candidate_junction = float(candidate_graph.junction.detach().cpu().item())
        junction_limit = (
            interface_config.maximum_backbone_loss
            if baseline_junction <= interface_config.maximum_backbone_loss
            else baseline_junction
        )
        junction_safe = candidate_junction <= junction_limit + 1.0e-8
        combined_improved = bool(
            torch.isfinite(candidate_total)
            and float(candidate_total.detach().cpu().item())
            < float(baseline_total.detach().cpu().item()) - 1.0e-10
        )
        transaction_has_change = bool(
            packing_step.get("proposal_accepted", False) or motif_pose_changed
        )
        accepted = bool(
            transaction_has_change
            and packing_improved
            and combined_improved
            and packing_contract_safe
            and edge_safe
            and global_safe
            and junction_safe
        )
        accepted = accepted and bool(geometry["accepted"])
        committed = bool(accepted and apply_update)

        diagnostics: dict[str, Any] = {
            "joint_packing_transaction": True,
            "candidate_energy_evaluated": bool(geometry["accepted"]),
            "accepted": accepted,
            "committed": committed,
            "proposal_only": not apply_update,
            "motif_pose_changed": motif_pose_changed,
            "adaptive_phase": adaptive_phase,
            "packing_objective": {
                "effective_config": vars(step_context.effective_config),
                "target_ca_distance": step_context.target_ca_distance,
                "contact_prior_schedule_scale": step_context.contact_prior_schedule_scale,
                "physical_quality_target_ca_distance": interface_config.target_ca_distance,
            },
            "motif_pose_response_scale": proposal_response_scale,
            "generated_patch_changed": bool(
                packing_step.get("proposal_accepted", False)
            ),
            "packing_improved": packing_improved,
            "packing_contract_safe": packing_contract_safe,
            "packing_decision": packing_decision,
            "geometry_guard": geometry,
            "failed_conditions": [
                name
                for name, passed in (
                    ("transaction_has_change", transaction_has_change),
                    ("packing_improved", packing_improved),
                    ("combined_improved", combined_improved),
                    ("packing_contract_safe", packing_contract_safe),
                    ("edge_safe", edge_safe),
                    ("global_safe", global_safe),
                    ("junction_safe", junction_safe),
                    ("geometry_safe", bool(geometry["accepted"])),
                )
                if not passed
            ],
            "minimum_combined_decrease": 1e-10,
            "junction_limit": junction_limit,
            "combined_improved": combined_improved,
            "edge_safe": edge_safe,
            "global_safe": global_safe,
            "junction_safe": junction_safe,
            "baseline_total": float(baseline_total.detach().cpu().item()),
            "candidate_total": float(candidate_total.detach().cpu().item()),
            "baseline_packing": float(baseline_graph.total.detach().cpu().item()),
            "candidate_packing": float(candidate_graph.total.detach().cpu().item()),
            "baseline_scaffold": baseline_scaffold_terms,
            "candidate_scaffold": candidate_scaffold_terms,
            "baseline_additional_energy": float(baseline_extra.detach().cpu().item()),
            "candidate_additional_energy": float(candidate_extra.detach().cpu().item()),
            "packing_step": packing_step,
        }
        self.last_joint_packing_diagnostics = diagnostics

        if not committed:
            rollback_mutable_state()
            target = baseline_target
            coordinates = baseline_coordinates
        else:
            self.last_joint_transaction_applied = True
            target = candidate_target
            coordinates = candidate_coordinates

        # Keep attempted state as evidence, but publish only COMMITTED state
        # in the trajectory consumed by the identity audit. A rolled-back
        # tentative lock is not a lock/unlock event in the sampler.
        packing_step["proposal_patch_state"] = {
            key: packing_step.get(key)
            for key in ("patch_locked", "patch_lock_reason", "patch_assignments")
        }
        packing_step["patch_locked"] = patch_state.locked
        packing_step["patch_lock_reason"] = patch_state.lock_reason
        packing_step["patch_assignments"] = {
            edge_id: {
                "left_token_ids": list(assignment.left_token_ids),
                "right_token_ids": list(assignment.right_token_ids),
            }
            for edge_id, assignment in sorted(patch_state.assignments.items())
        }
        packing_step["applied"] = bool(committed and packing_step.get("applied"))

        if self._diagnostic_trajectory:
            trajectory = self._diagnostic_trajectory[-1]
            # The inner pose transaction was provisional. Its old snapshot
            # must not report committed movement after outer rollback.
            trajectory["pose_proposal_accepted"] = trajectory.get("accepted", False)
            trajectory["accepted"] = bool(accepted and motif_pose_changed)
            trajectory["applied"] = bool(committed and motif_pose_changed)
            trajectory["orbits"] = [
                {"orbit_index": i, **self._pose_diagnostics(motif)}
                for i, motif in enumerate(self.motifs)
            ]
            for record in trajectory.get("orbit_proposals", []):
                record["committed"] = bool(committed and record.get("committed"))
                if not record["committed"]:
                    record["committed_translation_step_angstrom"] = 0.0
                    record["committed_rotation_step_degrees"] = 0.0
            trajectory.update(
                {
                    "joint_packing_transaction": True,
                    "joint_packing_accepted": accepted,
                    "joint_packing_committed": committed,
                    "joint_packing_energy_delta": diagnostics["candidate_total"]
                    - diagnostics["baseline_total"],
                    "packing_energy_delta": diagnostics["candidate_packing"]
                    - diagnostics["baseline_packing"],
                }
            )
        return target, coordinates, diagnostics

    def _pose_diagnostics(self, motif: OrbitRigidMotif) -> dict[str, Any]:
        rotation_degrees = []
        for rotation in motif.state.rotation:
            _, angle = _axis_angle(rotation)
            rotation_degrees.append(math.degrees(float(angle.item())))
        translation_norms = torch.linalg.vector_norm(
            motif.state.translation,
            dim=-1,
        )
        template_master_centers = motif.template_master.mean(dim=1)
        prior_scales = self._effective_pose_prior_scales.get(motif.constraint_orbit_id)
        diagnostics = {
            "constraint_orbit_id": motif.constraint_orbit_id,
            "component_id": motif.coupling_group_id,
            "group_action_count": int(motif.group_transform_ids.numel()),
            "group_transform_ids": [
                int(value)
                for value in motif.group_transform_ids.detach().cpu().tolist()
            ],
            "translation_norms": [
                float(value) for value in translation_norms.detach().cpu().tolist()
            ],
            "translation_vectors": [
                [float(component) for component in vector]
                for vector in motif.state.translation.detach().cpu().tolist()
            ],
            "template_master_centers": [
                [float(component) for component in center]
                for center in template_master_centers.detach().cpu().tolist()
            ],
            "rotation_degrees": rotation_degrees,
            "proposal_rmsd": [
                float(value)
                for value in (motif.state.last_proposal_rmsd.detach().cpu().tolist())
            ],
            "maximum_translation": motif.maximum_translation,
            "maximum_rotation_degrees": motif.maximum_rotation_degrees,
            "mobility_subspace": motif.mobility_subspace,
            "proposal_source": motif.proposal_source,
            "objective_ids": list(motif.objective_ids),
            "schedule": {
                "start_fraction": motif.start_fraction,
                "end_fraction": motif.end_fraction,
                "response": motif.response,
                "max_step_translation": motif.per_step_translation,
                "max_step_rotation_degrees": (motif.per_step_rotation_degrees),
                "phase_basis": "fraction_of_component_active_window",
                "capture_fraction": self.capture_fraction,
                "settle_fraction": self.settle_fraction,
                "polish_fraction": (1.0 - self.capture_fraction - self.settle_fraction),
                "capture_response_scale": self.capture_response_scale,
                "settle_response_scale": self.settle_response_scale,
                "polish_response_scale": self.polish_response_scale,
            },
        }
        if prior_scales is not None:
            diagnostics["effective_pose_prior"] = {
                "translation_scale": prior_scales[0],
                "rotation_scale_degrees": prior_scales[1],
                "normalization": "at_least_one_third_of_hard_bound",
            }
        return diagnostics

    def _diagnostic_snapshot(
        self,
        *,
        progress: float,
        window_weight: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        snapshot = {
            "progress": float(progress),
            "window_weight": float(window_weight),
            "orbits": [
                {
                    "orbit_index": orbit_index,
                    **self._pose_diagnostics(motif),
                }
                for orbit_index, motif in enumerate(self.motifs)
            ],
        }
        if extra:
            snapshot.update(extra)
        return snapshot

    def diagnostics(self) -> dict[str, Any]:
        """Return JSON-serializable pose and proposal diagnostics."""

        proposals = [
            p
            for step in self._diagnostic_trajectory
            for p in step.get("orbit_proposals", [])
        ]
        trials = [trial for p in proposals for trial in p.get("line_search_trials", [])]
        rejection_counts = Counter(
            trial["first_rejection_reason"]
            for trial in trials
            if trial.get("first_rejection_reason")
        )
        geometry_counts = Counter(
            check["rule"]
            for trial in trials
            for check in trial.get("geometry_guard", {}).get("checks", [])
            if not check["passed"]
        )
        return {
            "update_calls": self.update_calls,
            "active_window_calls": self.active_window_calls,
            "orbits": [
                {
                    "orbit_index": orbit_index,
                    **self._pose_diagnostics(motif),
                }
                for orbit_index, motif in enumerate(self.motifs)
            ],
            "trajectory": list(self._diagnostic_trajectory),
            "scaffold_pose_search_summary": {
                "local_trial_count": len(trials),
                "local_feasible_improving_trials": sum(
                    bool(t.get("accepted")) for t in trials
                ),
                "first_rejection_counts": dict(rejection_counts),
                "geometry_failed_checks_nonexclusive": dict(geometry_counts),
                "committed_orbit_updates": sum(
                    bool(p.get("committed")) for p in proposals
                ),
                "translation_path_length_angstrom": sum(
                    p.get("committed_translation_step_angstrom", 0.0) for p in proposals
                ),
                "rotation_path_length_degrees": sum(
                    p.get("committed_rotation_step_degrees", 0.0) for p in proposals
                ),
                "path_length_definition": "sum of committed increments across orbits; not final net displacement",
            },
        }
