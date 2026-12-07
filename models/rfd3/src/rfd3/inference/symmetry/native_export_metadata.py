"""Native nonprotein identities and fixed coordinates for BB export certificates.

These tensors are export metadata, not sequence or model conditioning. CCD
names and component instance labels come from the native atom array; they are
never reconstructed from the protein sequence encoder.
"""
import numpy as np

FIXED_NONPROTEIN_TOLERANCE_A = 1e-3


def _encode(values):
    import torch
    strings = [str(value).encode('ascii') for value in values]
    codes = np.zeros((len(strings), max([len(s) for s in strings] + [1])), dtype=np.int16)
    for i, value in enumerate(strings):
        codes[i, :len(value)] = list(value)
    return torch.from_numpy(codes)


def _decode(value):
    return np.asarray([bytes(int(c) for c in row if c).decode('ascii')
                       for row in value.detach().cpu().tolist()])


def capture_native_export_metadata(array):
    """Capture metadata after the pipeline's last atom-count-changing transform."""
    categories = array.get_annotation_categories()
    source = array.src_component if 'src_component' in categories else np.full(len(array), '')
    instance = [f'{c}:{int(r)}:{str(i).strip()}:{s}' for c, r, i, s in
                zip(array.chain_id, array.res_id, array.ins_code, source, strict=True)]
    return {f'native_export_{key}_codes': _encode(values) for key, values in
            {'res_name': array.res_name, 'element': array.element,
             'src_component': source, 'instance': instance}.items()}


def native_export_metadata(features, atom_count):
    result = {}
    for key in ('res_name', 'element', 'src_component', 'instance'):
        name = f'native_export_{key}_codes'
        if name not in features:
            raise ValueError(f'Missing native nonprotein export identity: {name}')
        values = _decode(features[name])
        if len(values) != atom_count:
            raise ValueError('Native nonprotein export metadata atom count mismatch')
        result[key] = values
    return result


def canonical_atom_keys(array):
    """Stable chain/residue/atom keys, allowing the existing numbering gauges."""
    chains, origins, residues, keys = {}, {}, {}, []
    for atom in array:
        chain = str(atom.chain_id); number = int(atom.res_id); insertion = str(atom.ins_code).strip()
        ordinal = chains.setdefault(chain, len(chains)); origin = origins.setdefault(chain, number)
        residue = (number, insertion); known = residues.setdefault(chain, {})
        res_ordinal = known.setdefault(residue, len(known))
        keys.append((ordinal, res_ordinal, number-origin, insertion, str(atom.atom_name)))
    return keys


def nonprotein_atom_mask(array):
    """Observed chemistry cannot be made protein-only by dropping a contract."""
    from rfd3_mosaic.validation.generated_backbone import STANDARD_AMINO_ACIDS
    standard = np.isin(np.asarray(array.res_name), list(STANDARD_AMINO_ACIDS))
    categories = array.get_annotation_categories()
    if 'is_protein' in categories:
        mask = ~np.asarray(array.is_protein, dtype=bool)
    else:
        mask = np.asarray(array.hetero, dtype=bool)
    if 'is_ligand' in categories:
        mask = mask | np.asarray(array.is_ligand, dtype=bool)
    return mask | ~standard


def build_nonprotein_contract(array, features, bound):
    """Bind fixed native ligand atoms to actual export keys and original targets."""
    tokens = features['atom_to_token_map'].detach().cpu().numpy()
    protein = features['is_protein'].detach().cpu().numpy().astype(bool)
    physical = np.flatnonzero(~bound['is_virtual'].detach().cpu().numpy().astype(bool))
    indices = physical[~protein[tokens[physical]]]
    if not len(indices):
        return {'passed': True, 'atom_count': 0, 'instance_count': 0, 'atoms': [],
                'coordinate_tolerance_A': FIXED_NONPROTEIN_TOLERANCE_A}
    metadata = native_export_metadata(features, len(tokens))
    if len(array) != len(physical):
        return {'passed': False, 'reason': 'nonprotein_export_atom_count_mismatch'}
    coord_fixed = features['is_motif_atom_with_fixed_coord'].detach().cpu().numpy().astype(bool)
    seq_fixed = features.get('is_motif_atom_with_fixed_seq', features['is_motif_atom_with_fixed_coord']).detach().cpu().numpy().astype(bool)
    if not np.all(coord_fixed[indices] & seq_fixed[indices]):
        return {'passed': False, 'reason': 'unsupported_nonfixed_nonprotein_export'}
    target = features['motif_pos'].detach().cpu().numpy()
    if target.shape != (len(tokens), 3) or not np.isfinite(target[indices]).all():
        return {'passed': False, 'reason': 'invalid_native_nonprotein_fixed_target'}
    keys = canonical_atom_keys(array); rows = []
    for output_index, native_index in enumerate(physical):
        if protein[tokens[native_index]]:
            continue
        rows.append({'key': list(keys[output_index]),
                     'res_name': str(metadata['res_name'][native_index]),
                     'atom_name': str(array.atom_name[output_index]),
                     'element': str(metadata['element'][native_index]),
                     'src_component': str(metadata['src_component'][native_index]),
                     'instance': str(metadata['instance'][native_index]),
                     'target_coordinate_A': target[native_index].astype(float).tolist()})
    contract = {'passed': True, 'atom_count': len(rows),
                'instance_count': len({r['instance'] for r in rows}), 'atoms': rows,
                'coordinate_tolerance_A': FIXED_NONPROTEIN_TOLERANCE_A,
                'scope': 'Native nonprotein CCD/element/instance identity and fixed coordinates; not ligand chemistry or function'}
    check = audit_nonprotein_contract(array, contract)
    contract['passed'] = check['passed']; contract['prepared_export_check'] = check
    return contract


def audit_nonprotein_contract(array, contract):
    if not isinstance(contract, dict):
        return {'passed': False, 'reason': 'missing_nonprotein_contract'}
    if contract.get('passed') is not True:
        return {'passed': False, 'reason': contract.get('reason', 'unverified_nonprotein_contract')}
    keys = canonical_atom_keys(array)
    if len(keys) != len(set(keys)):
        return {'passed': False, 'reason': 'duplicate_export_atom_identity'}
    lookup = {key: index for index, key in enumerate(keys)}; errors = []; failures = []
    instances = {}
    categories = array.get_annotation_categories()
    observed_nonprotein = nonprotein_atom_mask(array)
    rows = contract.get('atoms')
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        return {'passed': False, 'reason': 'invalid_nonprotein_contract_rows'}
    try:
        row_keys = [tuple(row['key']) for row in rows]
        row_instances = [row['instance'] for row in rows]
        unique_keys = set(row_keys); unique_instances = set(row_instances)
        tolerance = float(contract['coordinate_tolerance_A'])
        for row in rows:
            if len(row['key']) != 5 or any(not isinstance(row[name], str) for name in
                    ('res_name', 'atom_name', 'element', 'src_component', 'instance')):
                raise ValueError('Invalid nonprotein row identity')
            target = np.asarray(row['target_coordinate_A'], dtype=float)
            if target.shape != (3,) or not np.isfinite(target).all():
                raise ValueError('Invalid nonprotein target coordinate')
    except (KeyError, TypeError, ValueError):
        return {'passed': False, 'reason': 'invalid_nonprotein_contract_identity'}
    if not np.isfinite(tolerance) or not 0 <= tolerance <= FIXED_NONPROTEIN_TOLERANCE_A:
        failures.append('invalid_nonprotein_coordinate_tolerance')
    if type(contract.get('atom_count')) is not int or contract['atom_count'] != len(rows) or int(observed_nonprotein.sum()) != len(rows):
        failures.append('nonprotein_export_atom_count_mismatch')
    if len(unique_keys) != len(rows):
        failures.append('duplicate_nonprotein_contract_atom_identity')
    if unique_keys != {keys[index] for index in np.flatnonzero(observed_nonprotein)}:
        failures.append('nonprotein_contract_key_coverage_mismatch')
    residue_keys = {key[:4] for key in unique_keys}
    if type(contract.get('instance_count')) is not int or contract['instance_count'] != len(unique_instances) or len(unique_instances) != len(residue_keys):
        failures.append('nonprotein_contract_instance_count_mismatch')
    if failures:
        return {'passed': False, 'atom_count': len(rows), 'instance_count': len(unique_instances), 'failures': sorted(set(failures))}
    for row in rows:
        key = tuple(row['key']); index = lookup.get(key)
        if index is None:
            failures.append('missing_nonprotein_atom'); continue
        atom = array[index]
        if (str(atom.res_name) != row['res_name'] or str(atom.atom_name) != row['atom_name']
                or str(atom.element).upper() != row['element'].upper()):
            failures.append('nonprotein_component_or_element_mismatch')
        if 'is_protein' in categories and bool(array.is_protein[index]):
            failures.append('nonprotein_atom_classified_as_protein')
        if not row['instance'] or not row['src_component'] or row['res_name'] in ('', 'UNK', 'MSK') or row['element'] in ('', 'X'):
            failures.append('native_nonprotein_identity_unresolved')
        residue_key = key[:4]
        previous = instances.setdefault(row['instance'], residue_key)
        if previous != residue_key:
            failures.append('nonprotein_instance_aliases_distinct_residues')
        distance = float(np.linalg.norm(np.asarray(atom.coord, dtype=float)-row['target_coordinate_A']))
        errors.append(distance)
        if not np.isfinite(distance) or distance > tolerance:
            failures.append('fixed_nonprotein_coordinate_changed')
    return {'passed': not failures, 'atom_count': len(contract.get('atoms', [])),
            'instance_count': len(instances), 'maximum_fixed_coordinate_error_A': max(errors, default=0.),
            'failures': sorted(set(failures))}


def restore_export_annotations(source, reread):
    """Restore types only after exact component/atom/element key correspondence."""
    keys, other = canonical_atom_keys(source), canonical_atom_keys(reread)
    if keys != other or not np.array_equal(source.res_name, reread.res_name) or not np.array_equal(source.element, reread.element):
        return False
    for name in ('is_protein', 'is_ligand', 'is_motif_atom_with_fixed_seq',
                 'is_motif_atom_with_fixed_coord', 'src_component', 'src_sym_component'):
        if name in source.get_annotation_categories():
            reread.set_annotation(name, source.get_annotation(name).copy())
    return True
