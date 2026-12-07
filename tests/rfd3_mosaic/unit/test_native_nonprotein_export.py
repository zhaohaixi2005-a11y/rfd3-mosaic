"""Fixed metal identity certificates fail closed without protein inference."""
import copy

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray

from rfd3.inference.symmetry.final_candidate_adapter import exported_identity, verify_actual_export
from rfd3.inference.symmetry.native_export_metadata import (
    audit_nonprotein_contract, build_nonprotein_contract, capture_native_export_metadata,
)


@pytest.fixture
def metals():
    array = AtomArray(2)
    array.chain_id = np.asarray(['E', 'F'])
    array.res_id[:] = 1
    array.res_name[:] = 'CU'
    array.atom_name[:] = 'CU'
    array.element[:] = 'Cu'
    array.hetero[:] = True
    array.coord = np.asarray([[12., 2., 3.], [12., 2., -3.]])
    array.set_annotation('is_protein', np.zeros(2, dtype=bool))
    array.set_annotation('is_ligand', np.ones(2, dtype=bool))
    array.set_annotation('src_component', np.asarray(['E1', 'F1']))
    features = {
        **capture_native_export_metadata(array),
        'atom_to_token_map': torch.arange(2),
        'is_protein': torch.zeros(2, dtype=torch.bool),
        'is_motif_atom_with_fixed_coord': torch.ones(2, dtype=torch.bool),
        'is_motif_atom_with_fixed_seq': torch.ones(2, dtype=torch.bool),
        'motif_pos': torch.from_numpy(array.coord.copy()),
    }
    bound = {'is_virtual': torch.zeros(2, dtype=torch.bool)}
    contract = build_nonprotein_contract(array, features, bound)
    record = {'backbone_export_certificate': {
        'accepted': True, 'nonprotein_contract': contract,
        'publication': {'export_identity': exported_identity(array)},
    }}
    assert contract['passed'] and verify_actual_export(array, record)['accepted']
    return array, contract, record


@pytest.mark.parametrize('mutation', ['element', 'ccd', 'move', 'swap', 'drop', 'protein'])
def test_native_metal_export_rejects_changed_physical_identity(metals, mutation):
    array, contract, record = metals
    changed = array.copy()
    if mutation == 'element': changed.element[0] = 'Zn'
    elif mutation == 'ccd': changed.res_name[0] = 'ZN'
    elif mutation == 'move': changed.coord[0, 0] += .01
    elif mutation == 'swap': changed.coord = changed.coord[::-1].copy()
    elif mutation == 'drop': changed = changed[1:]
    elif mutation == 'protein': changed.is_protein[0] = True
    assert not audit_nonprotein_contract(changed, contract)['passed']
    assert not verify_actual_export(changed, record)['accepted']


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'alias', 'malformed', 'tolerance', 'unaccepted'])
def test_native_metal_export_rejects_incomplete_or_unverified_certificate(metals, mutation):
    array, contract, record = metals
    changed = copy.deepcopy(record)
    certificate = changed['backbone_export_certificate']
    rows = certificate['nonprotein_contract']['atoms']
    if mutation == 'missing': certificate.pop('nonprotein_contract')
    elif mutation == 'duplicate': rows[1] = copy.deepcopy(rows[0])
    elif mutation == 'alias': rows[1]['instance'] = rows[0]['instance']
    elif mutation == 'malformed': rows[0].pop('element')
    elif mutation == 'tolerance': certificate['nonprotein_contract']['coordinate_tolerance_A'] = 1.
    elif mutation == 'unaccepted': certificate['accepted'] = False
    assert not verify_actual_export(array, changed)['accepted']


def test_native_metal_export_requires_a_certificate(metals):
    array, _, _ = metals
    result = verify_actual_export(array, {})
    assert not result['accepted'] and result['reason'] == 'missing_nonprotein_export_certificate'

