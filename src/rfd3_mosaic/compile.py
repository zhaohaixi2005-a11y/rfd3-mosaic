import hashlib
import re
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import yaml

from rfd3_mosaic.geometry.frames import (
    anchor_interface_frame,
    principal_axis_anchor_frame,
    reference_interface_pca_frame,
)
from rfd3_mosaic.geometry.se3 import (
    axis_angle_rotation,
    compose_transforms,
    make_transform,
    validate_transform,
)
from rfd3_mosaic.geometry.symmetry_registry import (
    SymmetryTransformRegistry,
    build_transform_registry,
)
from rfd3_mosaic.schema import (
    AssemblySpecification,
    CompiledInstanceSet,
    ConstraintOrbitInstance,
    FragmentInstance,
    InterfaceEdgeInstance,
    InterfacePortInstance,
    MotionGroupInstance,
    ScaffoldLinkInstance,
    TerminalExtensionInstance,
)
from rfd3_mosaic.schema.instances import TransformMatrix
from rfd3_mosaic.schema.specs import (
    CenterMethod,
    FrameMethod,
    OrbitMobilityMode,
    OrbitMobilitySpec,
    ScaffoldLinkSpec,
)
from rfd3_mosaic.structure import (
    AtomRecord,
    load_selected_atoms,
    select_atom_subset,
)

ExpansionRecord: TypeAlias = tuple[
    str | None,
    str | None,
    int,
    str,
    TransformMatrix,
]


def _matrix_to_tuple(matrix: np.ndarray) -> TransformMatrix:
    return tuple(tuple(float(value) for value in row) for row in matrix)  # type: ignore[return-value]


def _instance_id(
    source_id: str,
    orbit_id: str | None,
    copy_index: int,
) -> str:
    scope = orbit_id if orbit_id is not None else "identity"
    return f"{source_id}@{scope}[{copy_index}]"


def _atom_coordinates(atoms: tuple[AtomRecord, ...]) -> np.ndarray:
    return np.asarray(
        [atom.coordinate for atom in atoms],
        dtype=np.float64,
    )


def _frame_atom_coordinate(
    reference: str,
    fragment_atoms: dict[str, tuple[AtomRecord, ...]],
) -> np.ndarray:
    """Resolve ``fragment:chainResidue:atom`` frame-anchor syntax."""

    fields = reference.split(":")
    if len(fields) == 3:
        fragment_id, compact_residue, atom_name = fields
        match = re.fullmatch(r"(.+?)(-?[0-9]+)([A-Za-z]?)", compact_residue)
        if match is None:
            raise ValueError(
                f"Invalid frame atom reference {reference!r}; expected "
                "fragment:chainResidue:atom"
            )
        chain_id, residue_text, insertion_code = match.groups()
    elif len(fields) == 4:
        fragment_id, chain_id, residue_token, atom_name = fields
        match = re.fullmatch(r"(-?[0-9]+)([A-Za-z]?)", residue_token)
        if match is None:
            raise ValueError(
                f"Invalid frame atom reference {reference!r}; expected "
                "fragment:chain:residue:atom"
            )
        residue_text, insertion_code = match.groups()
    else:
        raise ValueError(
            f"Invalid frame atom reference {reference!r}; expected "
            "fragment:chainResidue:atom"
        )
    atoms = fragment_atoms.get(fragment_id)
    if atoms is None:
        raise ValueError(
            f"Frame atom reference {reference!r} names unknown fragment "
            f"{fragment_id!r}"
        )
    residue_number = int(residue_text)
    matches = tuple(
        atom
        for atom in atoms
        if atom.chain_id == chain_id
        and atom.residue_number == residue_number
        and atom.insertion_code == insertion_code
        and atom.atom_name == atom_name
    )
    if len(matches) != 1:
        raise ValueError(
            f"Frame atom reference {reference!r} matched {len(matches)} "
            "selected atoms; expected exactly one"
        )
    return np.asarray(matches[0].coordinate, dtype=np.float64)


def load_assembly_config(
    config_path: str | Path,
) -> AssemblySpecification:
    """Load and validate a generator-independent assembly specification.

    New configurations may use an ``assembly`` top-level key.  The historical
    ``interface_seed`` key and an unwrapped specification remain accepted so
    that existing campaigns are reproducible.
    """

    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(f"Assembly config does not exist: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle)

    if not isinstance(raw_config, dict):
        raise ValueError("Assembly config must contain a YAML mapping")

    wrapped_keys = [key for key in ("assembly", "interface_seed") if key in raw_config]
    if len(wrapped_keys) > 1:
        raise ValueError(
            "Assembly config cannot define both 'assembly' and " "'interface_seed'"
        )
    payload = raw_config[wrapped_keys[0]] if wrapped_keys else raw_config

    if not isinstance(payload, dict):
        raise ValueError(
            "The assembly/interface_seed field must contain a YAML mapping"
        )

    return AssemblySpecification.model_validate(payload)


def load_interface_seed_config(
    config_path: str | Path,
) -> AssemblySpecification:
    """Compatibility wrapper for the original public loader."""

    return load_assembly_config(config_path)


def expand_symmetry_instances(
    spec: AssemblySpecification,
    *,
    master_transforms: dict[str, np.ndarray] | None = None,
) -> CompiledInstanceSet:
    """Expand specs into deterministic motion-group, fragment, and port copies."""

    registries: dict[str, SymmetryTransformRegistry] = {
        transform_set_id: build_transform_registry(transform_set_spec)
        for transform_set_id, transform_set_spec in spec.symmetry.transform_sets.items()
    }
    orbit_registries = {
        orbit_id: registries[orbit.transform_set]
        for orbit_id, orbit in spec.symmetry.orbits.items()
    }
    orbit_transform_ids: dict[str, tuple[str, ...]] = {}
    orbit_transform_to_representative: dict[str, dict[str, str]] = {}
    for orbit_id, orbit in spec.symmetry.orbits.items():
        registry = orbit_registries[orbit_id]
        action = orbit.finite_action
        if action is None:
            orbit_transform_ids[orbit_id] = registry.transform_ids
            orbit_transform_to_representative[orbit_id] = {
                transform_id: transform_id for transform_id in registry.transform_ids
            }
            continue
        representatives = action.coset_representative_ids
        stabilizer = action.stabilizer_transform_ids
        mapping = dict(action.transform_to_coset_representative)
        registry_ids = set(registry.transform_ids)
        referenced = set(representatives) | set(stabilizer) | set(mapping)
        if referenced - registry_ids:
            raise ValueError(
                f"Orbit {orbit_id!r} finite action references transforms "
                f"outside {registry.group_name}: "
                f"{sorted(referenced - registry_ids)}"
            )
        if set(mapping) != registry_ids:
            raise ValueError(
                f"Orbit {orbit_id!r} finite action must map every group "
                "transform exactly once"
            )
        if registry.identity_id not in stabilizer:
            raise ValueError(f"Orbit {orbit_id!r} stabilizer omits group identity")
        for left_id in stabilizer:
            for right_id in stabilizer:
                if registry.compose_ids(left_id, right_id) not in stabilizer:
                    raise ValueError(f"Orbit {orbit_id!r} stabilizer is not closed")
        assigned: set[str] = set()
        for representative in representatives:
            coset = {
                registry.compose_ids(representative, stabilizer_id)
                for stabilizer_id in stabilizer
            }
            if assigned.intersection(coset):
                raise ValueError(f"Orbit {orbit_id!r} finite-action cosets overlap")
            if any(mapping[item] != representative for item in coset):
                raise ValueError(
                    f"Orbit {orbit_id!r} transform map disagrees with "
                    "its declared left cosets"
                )
            assigned.update(coset)
        if assigned != registry_ids:
            raise ValueError(
                f"Orbit {orbit_id!r} finite-action cosets do not partition "
                "the complete transform registry"
            )
        orbit_transform_ids[orbit_id] = representatives
        orbit_transform_to_representative[orbit_id] = mapping

    def resolve_copy_relation(
        orbit_id: str | None,
        source_copy_index: int,
        *,
        orbit_offset: int | None,
        transform: str | None,
        covalent_relation: bool = False,
    ) -> int:
        if orbit_id is None:
            if orbit_offset != 0 or transform is not None:
                raise ValueError("An unsymmetrized object only supports orbit_offset 0")
            return 0
        registry = orbit_registries[orbit_id]
        selected_transform_ids = orbit_transform_ids[orbit_id]
        if orbit_offset is not None:
            if spec.symmetry.orbits[orbit_id].finite_action is None:
                target_transform_id = registry.transform_id_for_offset(
                    orbit_offset,
                    source_copy_index=source_copy_index,
                )
                return registry.transform_ids.index(target_transform_id)
            target_copy_index = (source_copy_index + orbit_offset) % len(
                selected_transform_ids
            )
            return target_copy_index
        else:
            assert transform is not None
            source_transform_id = selected_transform_ids[source_copy_index]
            # Replicate an ASU covalent edge e -> h by the left group
            # action: g -> g h.  h g agrees only for commuting actions.
            # Quotient relations retain their declared action semantics.
            if covalent_relation and spec.symmetry.orbits[orbit_id].finite_action is None:
                target_transform_id = registry.compose_ids(
                    source_transform_id, transform,
                )
            else:
                target_transform_id = registry.compose_ids(
                    transform, source_transform_id,
                )
            representative = orbit_transform_to_representative[orbit_id][
                target_transform_id
            ]
        return selected_transform_ids.index(representative)

    group_to_orbit: dict[str, str] = {}
    for orbit_id, orbit in spec.symmetry.orbits.items():
        for group_id in orbit.master_groups:
            group_to_orbit[group_id] = orbit_id

    def resolved_orbit_mobility(orbit_id: str) -> OrbitMobilitySpec:
        """Migrate legacy edge mobility into the common orbit contract."""

        native = spec.symmetry.orbits[orbit_id].mobility
        legacy: list[tuple[str, OrbitMobilitySpec]] = []
        for edge_id, edge in spec.interfaces.items():
            left_group = spec.ports[edge.left_port].group
            right_group = spec.ports[edge.right_port].group
            edge_orbits = {
                group_to_orbit.get(left_group),
                group_to_orbit.get(right_group),
            }
            if orbit_id not in edge_orbits:
                continue
            if edge.mobility.mode != OrbitMobilityMode.FIXED:
                legacy.append((edge_id, edge.mobility))

        if native.mode != OrbitMobilityMode.FIXED and legacy:
            raise ValueError(
                f"Symmetry orbit {orbit_id!r} defines native mobility and "
                "also receives legacy interface mobility"
            )
        if not legacy:
            return native
        reference = legacy[0][1]
        conflicting = [
            edge_id for edge_id, mobility in legacy[1:] if mobility != reference
        ]
        if conflicting:
            raise ValueError(
                f"Symmetry orbit {orbit_id!r} receives conflicting legacy "
                f"interface mobility from {conflicting}"
            )
        return reference

    identity_matrix = np.eye(4, dtype=np.float64)
    provided_master_transforms = master_transforms or {}
    unknown_groups = set(provided_master_transforms) - set(spec.motion_groups)
    if unknown_groups:
        raise ValueError(
            f"Master transforms reference unknown groups: " f"{sorted(unknown_groups)}"
        )
    expansions: dict[str, list[ExpansionRecord]] = {}
    for group_id in spec.motion_groups:
        master_transform = validate_transform(
            provided_master_transforms.get(group_id, identity_matrix)
        )
        orbit_id = group_to_orbit.get(group_id)
        if orbit_id is None:
            expansions[group_id] = [
                (
                    None,
                    None,
                    0,
                    "E:e",
                    _matrix_to_tuple(master_transform),
                )
            ]
            continue

        orbit = spec.symmetry.orbits[orbit_id]
        registry = registries[orbit.transform_set]
        selected_transform_ids = orbit_transform_ids[orbit_id]
        expansions[group_id] = [
            (
                orbit_id,
                orbit.transform_set,
                copy_index,
                transform_id,
                _matrix_to_tuple(
                    compose_transforms(
                        registry.transform(transform_id),
                        master_transform,
                    )
                ),
            )
            for copy_index, transform_id in enumerate(selected_transform_ids)
        ]

    motion_group_instances: dict[str, MotionGroupInstance] = {}
    fragment_instances: dict[str, FragmentInstance] = {}
    fragment_index: dict[tuple[str, str | None, int], str] = {}

    for group_id, group_spec in spec.motion_groups.items():
        for (
            orbit_id,
            transform_set_id,
            copy_index,
            transform_id,
            transform,
        ) in expansions[group_id]:
            group_instance_id = _instance_id(
                group_id,
                orbit_id,
                copy_index,
            )
            group_fragment_ids: list[str] = []
            for fragment_id in group_spec.members:
                fragment_instance_id = _instance_id(
                    fragment_id,
                    orbit_id,
                    copy_index,
                )
                group_fragment_ids.append(fragment_instance_id)
                fragment_index[(fragment_id, orbit_id, copy_index)] = (
                    fragment_instance_id
                )
                fragment_instances[fragment_instance_id] = FragmentInstance(
                    id=fragment_instance_id,
                    source_id=fragment_id,
                    motion_group_instance_id=group_instance_id,
                    orbit_id=orbit_id,
                    transform_set_id=transform_set_id,
                    copy_index=copy_index,
                    transform_id=transform_id,
                    transform=transform,
                )

            motion_group_instances[group_instance_id] = MotionGroupInstance(
                id=group_instance_id,
                source_id=group_id,
                fragment_instance_ids=tuple(group_fragment_ids),
                orbit_id=orbit_id,
                transform_set_id=transform_set_id,
                copy_index=copy_index,
                transform_id=transform_id,
                transform=transform,
            )

    constraint_orbit_instances: dict[str, ConstraintOrbitInstance] = {}
    for orbit_id, orbit_spec in spec.symmetry.orbits.items():
        registry = orbit_registries[orbit_id]
        selected_transform_ids = orbit_transform_ids[orbit_id]
        group_instance_ids = tuple(
            _instance_id(group_id, orbit_id, copy_index)
            for group_id in orbit_spec.master_groups
            for copy_index in range(len(selected_transform_ids))
        )
        constraint_orbit_instances[orbit_id] = ConstraintOrbitInstance(
            id=orbit_id,
            transform_set_id=orbit_spec.transform_set,
            master_group_ids=tuple(orbit_spec.master_groups),
            group_instance_ids=group_instance_ids,
            transform_ids=selected_transform_ids,
            mobility=resolved_orbit_mobility(orbit_id),
            component_mobility=orbit_spec.component_mobility,
        )

    port_instances: dict[str, InterfacePortInstance] = {}
    port_index: dict[tuple[str, str | None, int], str] = {}
    for port_id, port_spec in spec.ports.items():
        for (
            orbit_id,
            transform_set_id,
            copy_index,
            transform_id,
            transform,
        ) in expansions[port_spec.group]:
            port_instance_id = _instance_id(
                port_id,
                orbit_id,
                copy_index,
            )
            group_instance_id = _instance_id(
                port_spec.group,
                orbit_id,
                copy_index,
            )
            port_fragment_ids = tuple(
                fragment_index[(fragment_id, orbit_id, copy_index)]
                for fragment_id in port_spec.fragments
            )
            port_instances[port_instance_id] = InterfacePortInstance(
                id=port_instance_id,
                source_id=port_id,
                motion_group_instance_id=group_instance_id,
                fragment_instance_ids=port_fragment_ids,
                orbit_id=orbit_id,
                transform_set_id=transform_set_id,
                copy_index=copy_index,
                transform_id=transform_id,
                transform=transform,
            )
            port_index[(port_id, orbit_id, copy_index)] = port_instance_id

    interface_instances: dict[str, InterfaceEdgeInstance] = {}
    for edge_id, edge_spec in spec.interfaces.items():
        left_group_id = spec.ports[edge_spec.left_port].group
        right_group_id = spec.ports[edge_spec.right_port].group
        left_orbit_id = group_to_orbit.get(left_group_id)
        right_orbit_id = group_to_orbit.get(right_group_id)
        if left_orbit_id != right_orbit_id:
            if left_orbit_id is None or right_orbit_id is None:
                raise ValueError(
                    f"Interface {edge_id!r} cannot mix a symmetric orbit "
                    "with an unsymmetrized component"
                )
            left_orbit = spec.symmetry.orbits[left_orbit_id]
            right_orbit = spec.symmetry.orbits[right_orbit_id]
            if left_orbit.transform_set != right_orbit.transform_set:
                raise ValueError(
                    f"Interface {edge_id!r} connects component orbits with "
                    "different transform sets"
                )
            if edge_spec.copy_relation.orbit_offset not in (None, 0):
                raise ValueError(
                    f"Cross-orbit interface {edge_id!r} requires a named "
                    "group transform or identity relation, not orbit_offset"
                )
            transform_set_id = left_orbit.transform_set
            registry = registries[transform_set_id]
            relation_id = edge_spec.copy_relation.transform or registry.identity_id
            left_mapping = orbit_transform_to_representative[left_orbit_id]
            right_mapping = orbit_transform_to_representative[right_orbit_id]
            left_selected = orbit_transform_ids[left_orbit_id]
            right_selected = orbit_transform_ids[right_orbit_id]
            pair_actions: dict[
                tuple[int, int],
                list[tuple[int, str, str, str]],
            ] = {}
            for action_copy_index, action_id in enumerate(registry.transform_ids):
                left_representative = left_mapping[action_id]
                target_action_id = registry.compose_ids(
                    relation_id,
                    action_id,
                )
                right_representative = right_mapping[target_action_id]
                left_copy_index = left_selected.index(left_representative)
                right_copy_index = right_selected.index(right_representative)
                physical_pair = (left_copy_index, right_copy_index)
                pair_actions.setdefault(physical_pair, []).append(
                    (
                        action_copy_index,
                        action_id,
                        left_representative,
                        right_representative,
                    )
                )

            edge_orbit_id = f"interface_orbit__{edge_id}"
            for physical_edge_index, (
                physical_pair,
                equivalent_actions,
            ) in enumerate(pair_actions.items()):
                left_copy_index, right_copy_index = physical_pair
                (
                    action_copy_index,
                    action_id,
                    left_representative,
                    right_representative,
                ) = equivalent_actions[0]
                edge_instance_id = _instance_id(
                    edge_id,
                    edge_orbit_id,
                    action_copy_index,
                )
                interface_instances[edge_instance_id] = InterfaceEdgeInstance(
                    id=edge_instance_id,
                    source_id=edge_id,
                    hyperedge_id=edge_spec.hyperedge_id,
                    left_port_instance_id=port_index[
                        (
                            edge_spec.left_port,
                            left_orbit_id,
                            left_copy_index,
                        )
                    ],
                    right_port_instance_id=port_index[
                        (
                            edge_spec.right_port,
                            right_orbit_id,
                            right_copy_index,
                        )
                    ],
                    required=edge_spec.required,
                    satisfaction_stage=edge_spec.satisfaction_stage,
                    target_geometry=edge_spec.target_geometry,
                    orbit_id=edge_orbit_id,
                    transform_set_id=transform_set_id,
                    action_transform_id=action_id,
                    action_copy_index=action_copy_index,
                    physical_edge_index=physical_edge_index,
                    equivalent_action_transform_ids=tuple(
                        item[1] for item in equivalent_actions
                    ),
                    edge_stabilizer_order=len(equivalent_actions),
                    left_orbit_id=left_orbit_id,
                    right_orbit_id=right_orbit_id,
                    left_transform_index=registry.transform_ids.index(
                        left_representative
                    ),
                    right_transform_index=registry.transform_ids.index(
                        right_representative
                    ),
                    source_copy_index=left_copy_index,
                    target_copy_index=right_copy_index,
                )
            continue
        left_copy_keys = [
            (record[0], record[2]) for record in expansions[left_group_id]
        ]
        right_copy_keys = {
            (record[0], record[2]) for record in expansions[right_group_id]
        }
        for orbit_id, source_copy_index in left_copy_keys:
            target_copy_index = resolve_copy_relation(
                orbit_id,
                source_copy_index,
                orbit_offset=edge_spec.copy_relation.orbit_offset,
                transform=edge_spec.copy_relation.transform,
            )
            if (orbit_id, target_copy_index) not in right_copy_keys:
                raise ValueError(
                    f"Interface {edge_id!r} connects incompatible symmetry " "orbits"
                )
            edge_instance_id = _instance_id(
                edge_id,
                orbit_id,
                source_copy_index,
            )
            interface_instances[edge_instance_id] = InterfaceEdgeInstance(
                id=edge_instance_id,
                source_id=edge_id,
                hyperedge_id=edge_spec.hyperedge_id,
                left_port_instance_id=port_index[
                    (edge_spec.left_port, orbit_id, source_copy_index)
                ],
                right_port_instance_id=port_index[
                    (edge_spec.right_port, orbit_id, target_copy_index)
                ],
                required=edge_spec.required,
                satisfaction_stage=edge_spec.satisfaction_stage,
                target_geometry=edge_spec.target_geometry,
                orbit_id=orbit_id,
                transform_set_id=(
                    spec.symmetry.orbits[orbit_id].transform_set
                    if orbit_id is not None
                    else None
                ),
                action_transform_id=(
                    orbit_transform_ids[orbit_id][source_copy_index]
                    if orbit_id is not None
                    else None
                ),
                action_copy_index=(source_copy_index if orbit_id is not None else None),
                left_orbit_id=orbit_id,
                right_orbit_id=orbit_id,
                left_transform_index=(
                    orbit_registries[orbit_id].transform_ids.index(
                        orbit_transform_ids[orbit_id][source_copy_index]
                    )
                    if orbit_id is not None
                    else None
                ),
                right_transform_index=(
                    orbit_registries[orbit_id].transform_ids.index(
                        orbit_transform_ids[orbit_id][target_copy_index]
                    )
                    if orbit_id is not None
                    else None
                ),
                source_copy_index=source_copy_index,
                target_copy_index=target_copy_index,
            )

    fragment_to_group: dict[str, str] = {}
    for group_id, group_spec in spec.motion_groups.items():
        for fragment_id in group_spec.members:
            fragment_to_group[fragment_id] = group_id

    scaffold_link_instances: dict[str, ScaffoldLinkInstance] = {}
    for link_id, link_spec in spec.scaffold_links.items():
        from_fragment_id = link_spec.from_endpoint.fragment
        to_fragment_id = link_spec.to_endpoint.fragment
        from_group_id = fragment_to_group[from_fragment_id]
        to_group_id = fragment_to_group[to_fragment_id]
        from_expansions = expansions[from_group_id]
        to_expansions = expansions[to_group_id]
        from_copy_keys = [(record[0], record[2]) for record in from_expansions]
        to_copy_keys = {(record[0], record[2]) for record in to_expansions}
        for orbit_id, copy_index in from_copy_keys:
            target_copy_index = resolve_copy_relation(
                orbit_id,
                copy_index,
                orbit_offset=link_spec.copy_relation.orbit_offset,
                transform=link_spec.copy_relation.transform,
                covalent_relation=True,
            )
            if (orbit_id, target_copy_index) not in to_copy_keys:
                raise ValueError(
                    f"Scaffold link {link_id!r} connects fragments with "
                    "incompatible symmetry expansions"
                )
            link_instance_id = _instance_id(
                link_id,
                orbit_id,
                copy_index,
            )
            scaffold_link_instances[link_instance_id] = ScaffoldLinkInstance(
                id=link_instance_id,
                source_id=link_id,
                from_fragment_instance_id=fragment_index[
                    (from_fragment_id, orbit_id, copy_index)
                ],
                from_terminus=link_spec.from_endpoint.terminus,
                to_fragment_instance_id=fragment_index[
                    (to_fragment_id, orbit_id, target_copy_index)
                ],
                to_terminus=link_spec.to_endpoint.terminus,
                minimum_length=link_spec.length.minimum,
                maximum_length=link_spec.length.maximum,
                tie_group=link_spec.tie_group,
                chain_break=link_spec.chain_break,
                orbit_id=orbit_id,
                copy_index=copy_index,
                target_copy_index=target_copy_index,
            )

    generated_segment_instances: dict[
        str,
        ScaffoldLinkInstance | TerminalExtensionInstance,
    ] = {}
    for segment_id, segment_spec in spec.generated_segments.items():
        if isinstance(segment_spec, ScaffoldLinkSpec):
            from_fragment_id = segment_spec.from_endpoint.fragment
            to_fragment_id = segment_spec.to_endpoint.fragment
            from_group_id = fragment_to_group[from_fragment_id]
            to_group_id = fragment_to_group[to_fragment_id]
            to_copy_keys = {
                (record[0], record[2]) for record in expansions[to_group_id]
            }
            for orbit_id, copy_index in (
                (record[0], record[2]) for record in expansions[from_group_id]
            ):
                target_copy_index = resolve_copy_relation(
                    orbit_id,
                    copy_index,
                    orbit_offset=(segment_spec.copy_relation.orbit_offset),
                    transform=segment_spec.copy_relation.transform,
                    covalent_relation=True,
                )
                if (orbit_id, target_copy_index) not in to_copy_keys:
                    raise ValueError(
                        f"Generated segment {segment_id!r} connects "
                        "fragments with incompatible symmetry expansions"
                    )
                instance_id = _instance_id(
                    segment_id,
                    orbit_id,
                    copy_index,
                )
                generated_segment_instances[instance_id] = ScaffoldLinkInstance(
                    id=instance_id,
                    source_id=segment_id,
                    from_fragment_instance_id=fragment_index[
                        (from_fragment_id, orbit_id, copy_index)
                    ],
                    from_terminus=(segment_spec.from_endpoint.terminus),
                    to_fragment_instance_id=fragment_index[
                        (
                            to_fragment_id,
                            orbit_id,
                            target_copy_index,
                        )
                    ],
                    to_terminus=segment_spec.to_endpoint.terminus,
                    minimum_length=segment_spec.length.minimum,
                    maximum_length=segment_spec.length.maximum,
                    tie_group=segment_spec.tie_group,
                    chain_break=segment_spec.chain_break,
                    orbit_id=orbit_id,
                    copy_index=copy_index,
                    target_copy_index=target_copy_index,
                )
            continue

        anchor_fragment_id = segment_spec.anchor.fragment
        anchor_group_id = fragment_to_group[anchor_fragment_id]
        for orbit_id, _, copy_index, _, _ in expansions[anchor_group_id]:
            instance_id = _instance_id(
                segment_id,
                orbit_id,
                copy_index,
            )
            generated_segment_instances[instance_id] = TerminalExtensionInstance(
                id=instance_id,
                source_id=segment_id,
                anchor_fragment_instance_id=fragment_index[
                    (anchor_fragment_id, orbit_id, copy_index)
                ],
                anchor_terminus=segment_spec.anchor.terminus,
                minimum_length=segment_spec.length.minimum,
                maximum_length=segment_spec.length.maximum,
                tie_group=segment_spec.tie_group,
                orbit_id=orbit_id,
                copy_index=copy_index,
            )

    return CompiledInstanceSet(
        motion_groups=motion_group_instances,
        constraint_orbits=constraint_orbit_instances,
        fragments=fragment_instances,
        ports=port_instances,
        interfaces=interface_instances,
        scaffold_links=scaffold_link_instances,
        generated_segments=generated_segment_instances,
    )


def _fixed_xyz_rotation(rotation_deg: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = np.deg2rad(rotation_deg)
    rotate_x = axis_angle_rotation((1.0, 0.0, 0.0), float(rx))
    rotate_y = axis_angle_rotation((0.0, 1.0, 0.0), float(ry))
    rotate_z = axis_angle_rotation((0.0, 0.0, 1.0), float(rz))
    return rotate_z @ rotate_y @ rotate_x


def _unit_interval_value(value: float, *, name: str) -> float:
    unit = float(value)
    if not 0.0 <= unit <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {unit}")
    return unit


def _sample_range(
    mean: float,
    variation: float,
    rng: np.random.Generator,
    *,
    unit_value: float | None = None,
) -> float:
    if variation == 0.0:
        return mean
    unit = (
        float(rng.random())
        if unit_value is None
        else _unit_interval_value(unit_value, name="Range unit sample")
    )
    return float(mean - variation + 2.0 * variation * unit)


def _uniform_so3_rotation(
    rng: np.random.Generator,
    *,
    unit_values: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a Haar-uniform SO(3) rotation using a unit quaternion.

    Returns the rotation and the quaternion in ``(x, y, z, w)`` order.
    The Shoemake construction avoids the pole bias of independently sampled
    Euler angles.
    """

    if unit_values is None:
        u1, u2, u3 = (float(value) for value in rng.random(3))
    else:
        u1, u2, u3 = (
            _unit_interval_value(value, name="SO(3) unit sample")
            for value in unit_values
        )
    quaternion = np.asarray(
        (
            np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2),
            np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2),
            np.sqrt(u1) * np.sin(2.0 * np.pi * u3),
            np.sqrt(u1) * np.cos(2.0 * np.pi * u3),
        ),
        dtype=np.float64,
    )
    x, y, z, w = quaternion
    rotation = np.asarray(
        (
            (
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ),
            (
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ),
            (
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ),
        ),
        dtype=np.float64,
    )
    return rotation, quaternion


def _rotation_aligning_vectors(
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Return the shortest proper rotation mapping one unit vector to another."""

    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if cosine >= 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if cosine <= -1.0 + 1e-12:
        reference = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
        if abs(float(np.dot(source, reference))) > 0.9:
            reference = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        perpendicular = np.cross(source, reference)
        perpendicular /= np.linalg.norm(perpendicular)
        return axis_angle_rotation(perpendicular, np.pi)
    cross = np.cross(source, target)
    sine = float(np.linalg.norm(cross))
    skew = np.asarray(
        (
            (0.0, -cross[2], cross[1]),
            (cross[2], 0.0, -cross[0]),
            (-cross[1], cross[0], 0.0),
        ),
        dtype=np.float64,
    )
    return np.eye(3) + skew + skew @ skew * ((1.0 - cosine) / sine**2)


def _rotation_matrix_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    """Convert a proper rotation matrix to one deterministic unit quaternion."""

    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quaternion = np.asarray(
            (
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
                0.25 * scale,
            )
        )
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
            quaternion = np.asarray(
                (
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                )
            )
        elif index == 1:
            scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
            quaternion = np.asarray(
                (
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                )
            )
        else:
            scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
            quaternion = np.asarray(
                (
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                )
            )
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[3] < 0.0:
        quaternion *= -1.0
    return quaternion


def _principal_axis_cone_rotation(
    source_axis: np.ndarray,
    symmetry_axis: np.ndarray,
    maximum_tilt_deg: float,
    rng: np.random.Generator,
    *,
    unit_values: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample uniformly in axial solid angle and uniformly in axial roll.

    The first two variates choose a direction inside the declared cone and
    the third chooses roll about that direction.  A zero-width cone therefore
    still retains the complete one-dimensional roll diversity.
    """

    if unit_values is None:
        u_tilt, u_azimuth, u_roll = (float(value) for value in rng.random(3))
    else:
        u_tilt, u_azimuth, u_roll = (
            _unit_interval_value(value, name="Axis-cone unit sample")
            for value in unit_values
        )
    axis = symmetry_axis / np.linalg.norm(symmetry_axis)
    reference = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    if abs(float(np.dot(axis, reference))) > 0.9:
        reference = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    basis_x = reference - np.dot(reference, axis) * axis
    basis_x /= np.linalg.norm(basis_x)
    basis_y = np.cross(axis, basis_x)
    maximum = np.deg2rad(float(maximum_tilt_deg))
    cosine = 1.0 - u_tilt * (1.0 - np.cos(maximum))
    sine = np.sqrt(max(0.0, 1.0 - cosine**2))
    azimuth = 2.0 * np.pi * u_azimuth
    target_axis = (
        cosine * axis
        + sine * np.cos(azimuth) * basis_x
        + sine * np.sin(azimuth) * basis_y
    )
    alignment = _rotation_aligning_vectors(source_axis, target_axis)
    roll = axis_angle_rotation(target_axis, 2.0 * np.pi * u_roll)
    rotation = roll @ alignment
    return rotation, _rotation_matrix_quaternion_xyzw(rotation)


def _principal_axis(coordinates: np.ndarray) -> np.ndarray | None:
    """Return a deterministic longest PCA axis, or None when degenerate."""

    centered = coordinates - coordinates.mean(axis=0)
    covariance = centered.T @ centered / float(coordinates.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    leading = float(eigenvalues[order[0]])
    second = float(eigenvalues[order[1]])
    if leading <= 1e-12 or leading - second <= 1e-8 * max(leading, 1.0):
        return None
    axis = eigenvectors[:, order[0]]
    pivot = int(np.argmax(np.abs(axis)))
    if axis[pivot] < 0.0:
        axis *= -1.0
    return axis / np.linalg.norm(axis)


def build_master_group_transforms(
    spec: AssemblySpecification,
    *,
    base_directory: str | Path = ".",
    random_seed: int | None = None,
    sample_metadata: dict[str, Any] | None = None,
    sample_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, np.ndarray]:
    """Resolve explicit SE(3) master placement before symmetry expansion."""

    fragment_atoms = {
        fragment_id: load_selected_atoms(
            fragment_spec,
            base_directory=base_directory,
        )
        for fragment_id, fragment_spec in spec.fragments.items()
    }
    group_to_transform_set: dict[str, str] = {}
    for orbit in spec.symmetry.orbits.values():
        for group_id in orbit.master_groups:
            group_to_transform_set[group_id] = orbit.transform_set

    effective_seed = spec.random_seed if random_seed is None else random_seed
    shared_rng = np.random.default_rng(effective_seed)
    transforms: dict[str, np.ndarray] = {}
    for group_id, initialization in spec.initialization.items():
        group_seed = initialization.random_seed
        if random_seed is not None:
            # A run-level pose override means "instantiate this complete
            # assembly design again", including component-specific pose
            # streams.  Preserve the intuitive one-group identity
            # (pose_seed 103 really is seed 103), while deriving stable,
            # order-independent substreams for multi-component designs.
            if len(spec.initialization) == 1:
                group_seed = random_seed
            else:
                group_digest = hashlib.sha256(
                    f"{random_seed}:{group_id}".encode("utf-8")
                ).digest()
                group_seed = int.from_bytes(group_digest[:8], "big") % (2**32)
        rng = (
            np.random.default_rng(group_seed) if group_seed is not None else shared_rng
        )
        group_override = (sample_overrides or {}).get(group_id, {})
        group = spec.motion_groups[group_id]
        atoms = tuple(
            atom
            for fragment_id in group.members
            for atom in fragment_atoms[fragment_id]
        )
        if not atoms:
            raise ValueError(
                f"Motion group {group_id!r} has no atoms for initialization"
            )
        coordinates = _atom_coordinates(atoms)
        principal_axis_source = _principal_axis(coordinates)
        if initialization.center_method == CenterMethod.NONE:
            source_center = np.zeros(3, dtype=np.float64)
        else:
            heavy_atoms = select_atom_subset(atoms, "heavy")
            source_center = _atom_coordinates(heavy_atoms).mean(axis=0)

        transform_set_id = group_to_transform_set.get(group_id)
        if transform_set_id is None:
            axis = np.array((0.0, 0.0, 1.0), dtype=np.float64)
            symmetry_center = np.zeros(3, dtype=np.float64)
        else:
            transform_set = spec.symmetry.transform_sets[transform_set_id]
            axis = np.asarray(transform_set.axis, dtype=np.float64)
            symmetry_center = np.asarray(
                transform_set.center,
                dtype=np.float64,
            )
        axis /= np.linalg.norm(axis)
        requested_radial = np.asarray(
            initialization.placement.radial_direction,
            dtype=np.float64,
        )
        radial = requested_radial - np.dot(requested_radial, axis) * axis
        radial_norm = np.linalg.norm(radial)
        if radial_norm <= 1e-8:
            raise ValueError(
                f"Initialization radial direction for {group_id!r} is "
                "parallel to the symmetry axis"
            )
        radial /= radial_norm
        radius = _sample_range(
            initialization.placement.radius.mean,
            initialization.placement.radius.range,
            rng,
            unit_value=group_override.get("radius_unit"),
        )
        axial_offset = _sample_range(
            initialization.placement.axial_offset.mean,
            initialization.placement.axial_offset.range,
            rng,
            unit_value=group_override.get("axial_offset_unit"),
        )
        target_center = symmetry_center + radial * radius + axis * axial_offset
        quaternion: np.ndarray | None = None
        if initialization.orientation.method == "fixed":
            rotation = _fixed_xyz_rotation(initialization.orientation.rotation_deg)
        elif initialization.orientation.method == "principal_axis_cone":
            if principal_axis_source is None:
                raise ValueError(
                    "principal_axis_cone orientation requires one unique "
                    f"longest PCA axis for motion group {group_id!r}"
                )
            so3_unit = group_override.get("so3_unit")
            rotation, quaternion = _principal_axis_cone_rotation(
                principal_axis_source,
                axis,
                initialization.orientation.maximum_tilt_deg,
                rng,
                unit_values=(
                    tuple(float(value) for value in so3_unit)
                    if so3_unit is not None
                    else None
                ),
            )
        else:
            so3_unit = group_override.get("so3_unit")
            rotation, quaternion = _uniform_so3_rotation(
                rng,
                unit_values=(
                    tuple(float(value) for value in so3_unit)
                    if so3_unit is not None
                    else None
                ),
            )
        translation = target_center - rotation @ source_center
        transforms[group_id] = make_transform(rotation, translation)
        if sample_metadata is not None:
            principal_axis_world = (
                rotation @ principal_axis_source
                if principal_axis_source is not None
                else None
            )
            principal_axis_tilt = (
                float(
                    np.degrees(
                        np.arccos(
                            np.clip(
                                abs(np.dot(principal_axis_world, axis)),
                                0.0,
                                1.0,
                            )
                        )
                    )
                )
                if principal_axis_world is not None
                else None
            )
            sample_metadata[group_id] = {
                "random_seed": (
                    group_seed if group_seed is not None else effective_seed
                ),
                "orientation_method": initialization.orientation.method,
                "maximum_principal_axis_tilt_deg": getattr(
                    initialization.orientation,
                    "maximum_tilt_deg",
                    None,
                ),
                "quaternion_xyzw": (
                    quaternion.tolist() if quaternion is not None else None
                ),
                "rotation_matrix": rotation.tolist(),
                "unit_samples": {
                    "radius": group_override.get("radius_unit"),
                    "axial_offset": group_override.get("axial_offset_unit"),
                    "so3": group_override.get("so3_unit"),
                },
                "sampled_radius": radius,
                "sampled_axial_offset": axial_offset,
                "radial_direction": radial.tolist(),
                "source_center": source_center.tolist(),
                "target_center": target_center.tolist(),
                "principal_axis_source": (
                    principal_axis_source.tolist()
                    if principal_axis_source is not None
                    else None
                ),
                "principal_axis_world": (
                    principal_axis_world.tolist()
                    if principal_axis_world is not None
                    else None
                ),
                "principal_axis_tilt_deg": principal_axis_tilt,
            }

    return transforms


def resolve_reference_port_frames(
    spec: AssemblySpecification,
    *,
    base_directory: str | Path = ".",
) -> dict[str, TransformMatrix]:
    """Resolve master-copy port frames directly from reference structures."""

    fragment_atoms = {
        fragment_id: load_selected_atoms(
            fragment_spec,
            base_directory=base_directory,
        )
        for fragment_id, fragment_spec in spec.fragments.items()
    }
    port_atoms: dict[str, tuple[AtomRecord, ...]] = {}
    for port_id, port_spec in spec.ports.items():
        contributed = tuple(
            atom
            for fragment_id in port_spec.fragments
            for atom in fragment_atoms[fragment_id]
        )
        port_atoms[port_id] = select_atom_subset(
            contributed,
            port_spec.atoms,
        )

    partners: dict[str, set[str]] = {port_id: set() for port_id in spec.ports}
    for edge in spec.interfaces.values():
        partners[edge.left_port].add(edge.right_port)
        partners[edge.right_port].add(edge.left_port)

    resolved: dict[str, TransformMatrix] = {}
    for port_id, port_spec in spec.ports.items():
        frame_spec = port_spec.frame
        if frame_spec.method == FrameMethod.PRECOMPUTED:
            transform = validate_transform(frame_spec.transform)
        elif frame_spec.method == FrameMethod.ANCHORS:
            assert frame_spec.origin_atoms is not None
            assert frame_spec.x_axis_atoms is not None
            assert frame_spec.xy_plane_atoms is not None
            transform = anchor_interface_frame(
                origin_coordinates=np.stack(
                    [
                        _frame_atom_coordinate(reference, fragment_atoms)
                        for reference in frame_spec.origin_atoms
                    ]
                ),
                x_axis_coordinates=np.stack(
                    [
                        _frame_atom_coordinate(reference, fragment_atoms)
                        for reference in frame_spec.x_axis_atoms
                    ]
                ),
                xy_plane_coordinates=np.stack(
                    [
                        _frame_atom_coordinate(reference, fragment_atoms)
                        for reference in frame_spec.xy_plane_atoms
                    ]
                ),
            )
        elif frame_spec.method == FrameMethod.PRINCIPAL_AXIS_WITH_ANCHOR:
            assert frame_spec.anchor_atom is not None
            transform = principal_axis_anchor_frame(
                _atom_coordinates(port_atoms[port_id]),
                anchor_coordinate=_frame_atom_coordinate(
                    frame_spec.anchor_atom,
                    fragment_atoms,
                ),
            )
        elif frame_spec.method == FrameMethod.REFERENCE_INTERFACE_PCA:
            partner_ids = partners[port_id]
            if len(partner_ids) > 1:
                raise ValueError(
                    f"Port {port_id!r} has multiple reference partners; "
                    "define a separate port for each interface"
                )
            partner_coordinates = None
            if partner_ids:
                partner_id = next(iter(partner_ids))
                partner_coordinates = _atom_coordinates(port_atoms[partner_id])
            transform = reference_interface_pca_frame(
                _atom_coordinates(port_atoms[port_id]),
                partner_coordinates=partner_coordinates,
            )
        else:
            raise NotImplementedError(
                f"Port frame method {frame_spec.method.value!r} is not "
                "implemented by the reference resolver yet"
            )
        resolved[port_id] = _matrix_to_tuple(transform)

    return resolved
