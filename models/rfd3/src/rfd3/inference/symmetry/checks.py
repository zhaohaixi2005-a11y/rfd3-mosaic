import numpy as np
from rfd3.inference.symmetry.contigs import (
    expand_contig_unsym_motif,
    get_unsym_motif_mask,
)
from rfd3.transforms.conditioning_base import get_motif_features

from foundry.utils.ddp import RankedLogger

MIN_ATOMS_ALIGN = 30
RMSD_CUT = 1.0  # Angstroms

ranked_logger = RankedLogger(__name__, rank_zero_only=True)


def validate_compiler_fixed_input(atom_array, sym_conf, extra, input_path):
    """Reject conflicting source coordinates before any ASU reconstruction.

    Use the existing compiler atom mapping, not geometric nearest neighbours
    or per-copy fitting. All comparisons share the input's declared frame.
    """
    import hashlib
    import json
    from pathlib import Path
    from rfd3.inference.symmetry.symmetry_utils import _resolve_symmetry_frames

    order = extra.get("registry_transform_order")
    registry = extra.get("registry_transform_matrices")
    if not sym_conf or not sym_conf.use_declared_frames:
        raise ValueError("Compiler fixed input requires declared symmetry frames")
    if not order or not registry or order != sym_conf.declared_transform_order:
        raise ValueError("Declared symmetry order conflicts with compiler registry")
    frames = _resolve_symmetry_frames(sym_conf, atom_array)
    registry_frames = _resolve_symmetry_frames(
        sym_conf.model_copy(update={"declared_transform_matrices": registry}),
        atom_array,
    )
    fixed = atom_array.is_motif_atom_with_fixed_coord.astype(bool)
    points = np.asarray(atom_array.coord[fixed], dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("Compiler fixed input contains nonfinite coordinates")
    # A matrix may be a perfectly closed proper group and still represent a
    # different user pose. Compare its action in the actual input frame.
    for name, (r, t), (reference_r, reference_t) in zip(
        order, frames, registry_frames, strict=True
    ):
        # This is registry identity at float64 roundoff, not a relaxed
        # coordinate tolerance. Degenerate fixed points cannot identify R.
        roundoff = 8 * np.finfo(np.float64).eps
        same_registry = np.allclose(r, reference_r, atol=roundoff, rtol=roundoff) and np.allclose(
            t, reference_t, atol=roundoff, rtol=roundoff
        )
        delta = np.linalg.norm(
            points @ r.T + t - (points @ reference_r.T + reference_t), axis=1
        )
        maximum = float(delta.max()) if len(delta) else 0.0
        if not same_registry or maximum > 1e-3:
            raise ValueError(
                "Declared symmetry conflicts with compiler registry on fixed input: "
                f"{name}, maximum={maximum:.9f} A (limit 0.001 A)"
            )
    if not len(points):
        return
    # Complete preexpanded partial scaffolds retain all physical coordinates;
    # their source bindings live in the existing scaffold contract, not the
    # ASU mapping. They never enter the ASU reconstruction protected below.
    if extra.get("generated_coordinate_initialization") == "complete_scaffold_partial_diffusion":
        return
    link = extra.get("fixed_input_mapping") or {}
    if not input_path:
        raise ValueError("Compiler fixed input requires its atom identity mapping")
    # v1 compiler artifacts already include this sidecar; retain compatibility.
    default = "compact_mapping.json" if sym_conf.declared_compact_chain_layout else "mapping.json"
    path = Path(input_path).parent / link.get("file", default)
    payload = path.read_bytes()
    if link.get("sha256") and hashlib.sha256(payload).hexdigest() != link["sha256"]:
        raise ValueError("Compiler fixed input atom mapping hash mismatch")
    mapping = json.loads(payload)
    records = mapping["atom_mappings"]
    from rfd3_mosaic.provenance.mapping_registry import MappingRegistry, InstanceKind
    from rfd3_mosaic.structure.selection import parse_atom_selection

    objects = MappingRegistry.model_validate(mapping["object_registry"]).records
    ranges = mapping["fragment_ranges"]
    matrices = {}
    for name, (r, t) in zip(order, frames, strict=True):
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = r, t
        matrices[name] = matrix
    actual = {}
    for i, atom in enumerate(atom_array):
        key = (str(atom.chain_id), int(atom.res_id), str(atom.ins_code),
               str(atom.res_name), str(atom.atom_name))
        if key in actual:
            raise ValueError(f"Compiler fixed input has duplicate atom identity: {key}")
        actual[key] = i
    copies = {}
    mapped = set()
    source_bindings = {}
    selections = {}
    for record in records:
        compiled, source, instance = record["compiled"], record["source"], record["instance"]
        fragment_id = instance["fragment_instance_id"]
        fragment = objects.get(fragment_id)
        if fragment is None or fragment.kind != InstanceKind.FRAGMENT:
            raise ValueError(f"Fixed atom refers to unknown fragment instance: {fragment_id}")
        if source["fragment_id"] != fragment.source_id:
            raise ValueError(f"Fixed atom source conflicts with object registry: {fragment_id}")
        for field in ("motion_group_instance_id", "copy_index", "orbit_id", "transform_id"):
            if instance[field] != getattr(fragment, field):
                raise ValueError(f"Fixed atom {field} conflicts with object registry: {fragment_id}")
        owner = objects[fragment.motion_group_instance_id]
        for obj in (fragment, owner):
            expected_id = f"{obj.source_id}@{obj.orbit_id or 'identity'}[{obj.copy_index}]"
            if obj.instance_id != expected_id:
                raise ValueError(f"Fixed source/instance identity conflicts with compiler registry: {obj.instance_id}")
        if fragment_id not in owner.member_instance_ids or any(
            getattr(owner, field) != getattr(fragment, field)
            for field in ("copy_index", "orbit_id", "transform_id", "transform_set_id")
        ):
            raise ValueError(f"Fixed fragment/copy conflicts with motion-group registry: {fragment_id}")
        if fragment_id not in selections:
            selections[fragment_id] = parse_atom_selection(fragment.source_selection)
        selection = selections[fragment_id]
        if source["chain_id"] != selection.chain_id or not selection.residue_start <= source["residue_number"] <= selection.residue_end or (
            selection.atom_names is not None and source["atom_name"].upper() not in selection.atom_names
        ):
            raise ValueError(f"Fixed source atom conflicts with registry selection: {fragment_id}")
        layout = ranges[fragment_id]
        if compiled["atom_index"] not in layout["compiled_atom_indices"] or compiled["chain_id"] != layout["chain_id"]:
            raise ValueError(f"Fixed atom compiled ownership conflicts with fragment range: {fragment_id}")
        if compiled["atom_name"] != source["atom_name"]:
            raise ValueError(f"Fixed atom name conflicts with compiled identity: {fragment_id}")
        key = (compiled["chain_id"], compiled["label_seq_id"], source["insertion_code"],
               source["residue_name"], source["atom_name"])
        if key not in actual:
            raise ValueError(f"Compiler fixed input is missing mapped atom: {key}")
        i = actual[key]
        if i in mapped:
            raise ValueError(f"Compiler fixed input mapping repeats atom: {key}")
        mapped.add(i)
        identity = tuple(source[k] for k in (
            "fragment_id", "chain_id", "residue_number", "insertion_code", "residue_name", "atom_name"
        ))
        source_bindings.setdefault(fragment_id, []).append((compiled["atom_index"], identity))
        name = instance["transform_id"]
        if name not in matrices:
            raise ValueError(f"Mapped fixed atom transform is outside declared registry: {name}")
        copies.setdefault(identity, []).append((i, name))
    # Every represented copy of a source fragment must retain the same ordered
    # source-atom identities. A forged singleton source must not evade geometry.
    source_templates = {}
    for fragment_id, bindings in source_bindings.items():
        source_id = objects[fragment_id].source_id
        signature = tuple(identity for _, identity in sorted(bindings))
        if source_templates.setdefault(source_id, signature) != signature:
            raise ValueError(f"Fixed source atom correspondence differs across copies: {source_id}")
    if any(i not in mapped for i in np.flatnonzero(fixed)):
        raise ValueError("Compiler fixed input contains unmapped fixed atoms")
    for identity, members in copies.items():
        if not any(fixed[i] for i, _ in members):
            continue
        i, name = members[0]
        canonical = np.linalg.solve(matrices[name], np.r_[atom_array.coord[i], 1.0])
        for j, name in members:
            expected = (matrices[name] @ canonical)[:3]
            delta = float(np.linalg.norm(expected - atom_array.coord[j]))
            if delta > 1e-3:
                raise ValueError(
                    "Fixed input coordinates conflict with declared symmetry before ASU reconstruction: "
                    f"{identity}, {name}, maximum={delta:.9f} A (limit 0.001 A)"
                )


def check_symmetry_config(
    atom_array, sym_conf, sm, has_dist_cond, src_atom_array=None, partial=False
):
    """
    Check if the symmetry configuration is valid. Add all basic checks here.
    """

    assert sym_conf.id, "symmetry_id is required. e.g. {'id': 'C2'}"
    # if unsym motif is provided, check that each motif name is in the atom array

    is_motif_atom = get_motif_features(atom_array)["is_motif_atom"]
    is_unsym_motif = np.zeros(atom_array.shape[0], dtype=bool)

    if not is_motif_atom.any():
        sym_conf.is_symmetric_motif = None
        ranked_logger.warning(
            "No motifs found in atom array. Setting is_symmetric_motif to None."
        )
        return sym_conf

    if sym_conf.is_unsym_motif:
        assert (
            src_atom_array is not None
        ), "Source atom array must be provided for symmetric motifs"
        unsym_motif_names = sym_conf.is_unsym_motif.split(",")
        unsym_motif_names = expand_contig_unsym_motif(unsym_motif_names)
        is_unsym_motif = get_unsym_motif_mask(atom_array, unsym_motif_names)
        for n in unsym_motif_names:
            if (sm and n not in sm.split(",")) and (n not in atom_array.src_component):
                raise ValueError(f"Unsym motif {n} not found in atom_array")

    if (
        is_motif_atom[~is_unsym_motif].any()
        and not sym_conf.is_symmetric_motif
        and not has_dist_cond
    ):
        raise ValueError(
            "Asymmetric motif inputs are not supported yet. Please provide a symmetric motif."
        )

    if partial and not sym_conf.is_symmetric_motif:
        raise ValueError(
            "Partial diffusion with symmetry is only supported for symmetric inputs."
        )
    return sym_conf


def check_atom_array_is_symmetric(atom_array):
    """
    Check if the atom array is symmetric. This is NOT to check that the atom array symmetry matches that of the symmetry_id.
    Arguments:
        atom_array: atom arrays to check
    Returns:
        bool: True if the atom array is symmetric, False otherwise
    """
    import biotite.structure as struc
    from rfd3.inference.symmetry.atom_array import (
        apply_symmetry_to_atomarray_coord,
    )
    from rfd3.inference.symmetry.frames import (
        get_symmetry_frames_from_symmetry_id,
    )

    # remove hetero atoms
    atom_array = atom_array[~atom_array.hetero]
    if len(atom_array) == 0:
        ranked_logger.warning(
            "Atom array has no protein chains. Please check your input."
        )
        return True

    chains = np.unique(atom_array.chain_id)
    asu_mask = atom_array.chain_id == chains[0]
    asu_atoms = atom_array[asu_mask].copy()

    # Check that all atom arrays have the same number of atoms
    for chain in chains[1:]:
        chain_mask = atom_array.chain_id == chain
        if len(asu_atoms) != len(atom_array[chain_mask]):
            ranked_logger.info(
                f"Atom array has different number of atoms in chain {chain}. {len(asu_atoms)} != {len(atom_array[chain_mask])}"
            )
            return False

    # Check that all atom arrays have the same atoms
    for chain in chains[1:]:
        chain_mask = atom_array.chain_id == chain
        for i in range(len(asu_atoms)):
            if asu_atoms.atom_name[i] != atom_array[chain_mask].atom_name[i]:
                ranked_logger.info(
                    f"Atom array has different atoms in chain {chain}. {asu_atoms.atom_name[i]} != {atom_array[chain_mask].atom_name[i]}"
                )
                return False

    # Check that the atom array aligns with the standard symmetry frames
    standard_frames = get_symmetry_frames_from_symmetry_id(atom_array.symmetry_id[0])
    standard_atom_array = []
    for frame in standard_frames:
        symmed_atoms = apply_symmetry_to_atomarray_coord(asu_atoms, frame)
        standard_atom_array.append(symmed_atoms)
    standard_atom_array = struc.concatenate(standard_atom_array)

    R_standard_obtained = find_optimal_rotation(
        standard_atom_array.coord, atom_array.coord
    )

    if R_standard_obtained is None:
        ranked_logger.info(
            "Atom array does not align with the standard symmetry frames."
        )
        return False

    return True


def find_optimal_rotation(coords1, coords2, max_points=1000):
    """
    Find optimal rotation matrix between two sets of coordinates using Kabsch algorithm.

    Args:
        coords1: reference coordinates (N, 3)
        coords2: target coordinates (N, 3)
        max_points: maximum number of points to use for efficiency

    Returns:
        rotation_matrix: 3x3 rotation matrix or None if failed
    """
    if len(coords1) > max_points:
        indices = np.random.choice(len(coords1), max_points, replace=False)
        coords1 = coords1[indices]
        coords2 = coords2[indices]

    # Ensure same number of points
    min_len = min(len(coords1), len(coords2))
    coords1 = coords1[:min_len]
    coords2 = coords2[:min_len]
    if min_len < 3:
        return None

    # Kabsch algorithm
    try:
        centroid1 = np.mean(coords1, axis=0)
        centroid2 = np.mean(coords2, axis=0)
        coords1_centered = coords1 - centroid1
        coords2_centered = coords2 - centroid2

        # Compute covariance matrix
        H = coords1_centered.T @ coords2_centered

        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        # Ensure proper rotation matrix
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        return R

    except Exception as e:
        print(f"Error in rotation calculation: {e}")
        return None


def check_input_frames_match_symmetry_frames(
    computed_frames, original_frames, nids_by_entity
) -> None:
    """
    Check if the atom array matches the symmetry_id.
    Arguments:
        computed_frames: list of computed frames
        original_frames: list of original frames
    """
    assert len(computed_frames) == len(original_frames), (
        "Number of computed frames does not match number of original frames.\n"
        f"Computed Frames: {len(computed_frames)}. Original Frames: {len(original_frames)}.\n"
        "If the computed frames are not as expected, please check if you have one-to-one mapping "
        "(size, sequence, folding) of an entity across all chains.\n"
        f"Computed Entity Mapping: {nids_by_entity}."
    )


def check_valid_multiplicity(nids_by_entity) -> None:
    """
    Check if the multiplicity is valid.
    Arguments:
        nids_by_entity: dict mapping entity to ids
    """
    # get multiplicities of subunits
    multiplicity = min([len(i) for i in nids_by_entity.values()])
    if multiplicity == 1:  # no possible symmetry
        raise ValueError(
            "Input has no possible symmetry. If asymmetric motif, please use 2D conditioning inference instead.\n"
            "Multiplicity: 1"
        )

    # Check that the input is not asymmetric
    multiplicity_good = [len(i) % multiplicity == 0 for i in nids_by_entity.values()]
    if not all(multiplicity_good):
        raise ValueError(
            "Expected multiplicity does not match for some entities.\n"
            "Please modify your input to have one-to-one mapping (size, sequence, folding) of an entity across all chains.\n"
            f"Expected Multiplicity: {multiplicity}.\n"
            f"Computed Entity Mapping: {nids_by_entity}."
        )


def check_valid_subunit_size(nids_by_entity, pn_unit_id) -> None:
    """
    Check that the subunits in the input are of the same size.
    Arguments:
        nids_by_entity: dict mapping entity to ids. e.g. {0: (['A_1', 'B_1', 'C_1']), 1: (['A_2', 'B_2', 'C_2'])}
        pn_unit_id: array of ids. e.g. ['A_1', 'B_1', 'C_1', 'A_2', 'B_2', 'C_2']
    """
    for js in nids_by_entity.values():
        for js_i in js[1:]:
            if (pn_unit_id == js[0]).sum() != (pn_unit_id == js_i).sum():
                raise ValueError(
                    f"Size mismatch between chain {js[0]} ({(pn_unit_id == js[0]).sum()} atoms) "
                    f"and chain {js_i} ({(pn_unit_id == js_i).sum()} atoms). Please check your input file."
                )


def check_min_atoms_to_align(natm_per_unique, reference_entity) -> None:
    """
    Check that we have enough atoms to align.
    Arguments:
        nids_by_entity: dict mapping entity to ids
    """
    if natm_per_unique[reference_entity] < MIN_ATOMS_ALIGN:
        raise ValueError(
            f"Not enough atoms to align < {MIN_ATOMS_ALIGN} atoms."
            f"Please provide a input with at least {MIN_ATOMS_ALIGN} atoms."
        )


def check_max_rmsds(rmsds) -> None:
    """
    Check that the RMSD between the reference molecule and the other molecules is not too big.
    Arguments:
        rmsds: dict mapping chain to RMSD
    """
    if max(rmsds.values()) > RMSD_CUT:
        ranked_logger.warning(
            f"RMSD between the reference molecule and the other molecules is too big ({max(rmsds.values())} > {RMSD_CUT}). Please provide a symmetric input PDB file."
        )
        # raise ValueError(f"RMSD between the reference molecule and the other molecules is too big ({max(rmsds.values())} > {RMSD_CUT}). Please provide a symmetric input PDB file.")
