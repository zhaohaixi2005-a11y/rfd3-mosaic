"""Public compiler/native regressions; no checkpoint, network or GPU."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rfd3_mosaic.assembly_compiler import compile_experiment_assembly
from rfd3_mosaic.compile import expand_symmetry_instances, load_assembly_config
from rfd3_mosaic.geometry import build_transform_registry
from rfd3_mosaic.schema.specs import SymmetryTransformSetSpec
from rfd3_mosaic.structure import read_structure_atoms

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize('kind,order', [('cyclic', 3), ('dihedral', 3), ('tetrahedral', 12), ('octahedral', 24)])
def test_covalent_edges_follow_left_group_orbit(kind, order):
    spec = load_assembly_config(ROOT / 'configs/rfd3_mosaic/single_interface/lhd101_c3.yaml')
    spec.symmetry.transform_sets['ring_c3'] = SymmetryTransformSetSpec(type=kind, order=order)
    registry = build_transform_registry(spec.symmetry.transform_sets['ring_c3'])
    # Rotation generators do not commute with every element of D/T/O.
    h = next(name for name in registry.transform_ids if name != registry.identity_id)
    edge = spec.scaffold_links['protomer']
    spec.scaffold_links['protomer'] = edge.model_copy(update={'copy_relation': edge.copy_relation.model_copy(update={'orbit_offset': None, 'transform': h})})
    instances = expand_symmetry_instances(spec)
    assert len(instances.scaffold_links) == registry.order
    for edge in instances.scaffold_links.values():
        source = registry.transform_ids[edge.copy_index]
        target = registry.transform_ids[edge.target_copy_index]
        assert target == registry.compose_ids(source, h)


@pytest.fixture
def compiled_metal_path(tmp_path):
    # Four source fragments, with a middle link crossing a copy seam.
    # Ligand source numbering deliberately differs from compiled numbering.
    lines = []
    for chain, x in zip('ABCD', (12., 15., 18., 21.)):
        for name, delta, element in [('N', -.5, 'N'), ('CA', 0., 'C'), ('C', .5, 'C'), ('O', .8, 'O'), ('CB', .2, 'C')]:
            lines.append(f'ATOM  {len(lines)+1:5d} {name:>4} ALA {chain}   1    {x+delta:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{20.:6.2f}          {element:>2}\n')
    for chain, z in [('E', 3.), ('F', -3.)]:
        lines.append(f'HETATM{len(lines)+1:5d}   CU  CU {chain} 107    {16.:8.3f}{2.:8.3f}{z:8.3f}{1.:6.2f}{20.:6.2f}          CU\n')
    seed = tmp_path / 'seed.pdb'
    seed.write_text(''.join(lines) + 'END\n')
    design = {
        'schema_version': 1, 'name': 'cross-seam-metals', 'input': str(seed),
        'task': 'preserve_supplied_geometry', 'symmetry': 'C3',
        'preferences': {'component_motion': 'locked'},
        'guidance': {'intra_chain_weight': 0.},
        'generation': [
            {'kind': 'between', 'from_selector': 'A1', 'to_selector': 'B1', 'length': 15, 'orbit_offset': 0},
            {'kind': 'between', 'from_selector': 'B1', 'to_selector': 'C1', 'length': 69, 'orbit_offset': -1},
            {'kind': 'between', 'from_selector': 'C1', 'to_selector': 'D1', 'length': 13, 'orbit_offset': 0},
        ],
        'constraints': [{'kind': 'fixed_xyz', 'selector': c+'1', 'atoms': 'all', 'coupling_group': 'joint'} for c in 'ABCD'],
        'conditioning': {'ligands': [{'selector': c+'107', 'coupling_group': 'joint'} for c in 'EF']},
    }
    path = tmp_path / 'design.json'
    path.write_text(json.dumps(design))
    artifact = compile_experiment_assembly({'kind': 'user_design', 'config': str(path), 'example_id': 'cross-seam-metals'}, tmp_path / 'compiled', project_directory=tmp_path, experiment_name='cross-seam-metals')
    from rfd3.inference.input_parsing import DesignInputSpecification, ensure_input_is_abspath
    item = next(iter(json.loads(artifact.input_path.read_text()).values()))
    resolved = ensure_input_is_abspath(copy.deepcopy(item), artifact.input_path)
    array, metadata = DesignInputSpecification.safe_init(**resolved).build(return_metadata=True)
    return artifact, item, resolved, array, metadata


def test_raw_public_compile_preserves_whole_path_and_distinct_metals(compiled_metal_path):
    artifact, item, resolved, array, metadata = compiled_metal_path
    assert '/0' not in item['contig']
    assert len(item['extra']['asu_scaffold_segments'][0]['path_selectors']) == 4
    label = read_structure_atoms(resolved['input'], mmcif_identifier_namespace='label')
    author = read_structure_atoms(resolved['input'], mmcif_identifier_namespace='author')
    key = lambda atoms: [(a.chain_id, a.residue_number, a.atom_name) for a in atoms if a.element.lower() == 'cu']
    assert len(key(label)) == 6 and key(label) == key(author)
    mapping = json.loads(artifact.input_path.with_name('mapping.json').read_text())
    assert {r['source']['residue_number'] for r in mapping['atom_mappings'] if r['source']['atom_name'] == 'CU'} == {107}
    cu = np.char.upper(array.element.astype(str)) == 'CU'
    assert cu.sum() == 6
    assert len(set(array.src_component[cu])) == 2
    assert len(set(array.sym_transform_id[cu])) == 3
    from rfd3.inference.input_parsing import prepare_pipeline_input_from_atom_array
    from rfd3_mosaic.rfd3_runtime_preflight import resolve_preflight_pipeline, isolated_preflight_random_state
    data = prepare_pipeline_input_from_atom_array(array.copy())
    data.update(example_id='cross-seam-metals', specification=metadata)
    pipeline, _ = resolve_preflight_pipeline()
    with isolated_preflight_random_state():
        data = pipeline(data)
    f = data['feats']
    atom_cu = ~f['is_protein'].bool()[f['atom_to_token_map']]
    assert atom_cu.sum() == 6
    assert torch.unique(f['ref_element'][atom_cu].argmax(-1)).tolist() == [29]
    assert f['is_motif_atom_with_fixed_coord'][atom_cu].all()
    assert 'native_export_instance_codes' in f


def test_declared_nonorigin_frame_preserves_pair_distances(compiled_metal_path, tmp_path):
    _, item, resolved, base, _ = compiled_metal_path
    from atomworks.io.utils.io_utils import to_cif_file
    from rfd3.inference.input_parsing import DesignInputSpecification, inference_load_
    source = inference_load_(resolved['input'])['atom_array']
    shift = np.asarray([5., 2., 3.])
    source.coord += shift
    stem = tmp_path / 'translated'
    to_cif_file(source, stem, file_type='cif', include_entity_poly=False)
    moved = copy.deepcopy(resolved)
    moved['input'] = str(stem.with_suffix('.cif'))
    for matrices in [moved['symmetry']['declared_transform_matrices'], moved['extra']['registry_transform_matrices'], moved['extra']['full_registry_transform_matrices']]:
        for name, raw in matrices.items():
            matrix = np.asarray(raw, dtype=float)
            matrix[:3, 3] += shift - matrix[:3, :3] @ shift
            matrices[name] = matrix.tolist()
    changed = DesignInputSpecification.safe_init(**moved).build()
    fixed = base.is_motif_atom_with_fixed_coord.astype(bool)
    assert np.array_equal(base.atom_name[fixed], changed.atom_name[fixed])
    delta = changed.coord[fixed].astype(float) - base.coord[fixed].astype(float)
    assert np.linalg.norm(delta - delta.mean(0), axis=1).max() < 2e-5

    from rfd3.inference.input_parsing import prepare_pipeline_input_from_atom_array
    from rfd3.model.inference_sampler import ConditionalDiffusionSampler, build_symmetry_orbit_layout
    from rfd3.inference.symmetry.constraint_runtime import MosaicConstraintRuntime
    from rfd3_mosaic.rfd3_runtime_preflight import resolve_preflight_pipeline, isolated_preflight_random_state
    targets = []
    for declaration in [resolved, moved]:
        aa, metadata = DesignInputSpecification.safe_init(**copy.deepcopy(declaration)).build(return_metadata=True)
        data = prepare_pipeline_input_from_atom_array(aa.copy())
        data.update(example_id='nonorigin-runtime', specification=metadata)
        pipeline, _ = resolve_preflight_pipeline()
        with isolated_preflight_random_state(): data = pipeline(data)
        f = data['feats']
        sampler = ConditionalDiffusionSampler(kind='symmetry', gamma_0=.8, symmetry_execution_backend='explicit_all_copy', symmetry_noise_mode='coupled', symmetry_state_mode='orbit_average', preserve_fixed_motif_during_symmetry=True, require_motif_constraint_groups=True, allow_realignment=False).sampler
        xyz = data['coord_atom_lvl_to_be_noised'].clone()
        if xyz.ndim == 2: xyz = xyz.unsqueeze(0)
        mask = f['is_motif_atom_with_fixed_coord'].bool()
        sampler._exact_symmetry_orbit_layout = build_symmetry_orbit_layout(sampler._symmetry_features(f), like=xyz)
        target = sampler._prepare_static_symmetry_target(xyz, mask, f, diffusion_batch_size=1)
        runtime = MosaicConstraintRuntime(projector=sampler._joint_projector(f), fixed_target=target, fixed_mask=mask)
        state = runtime.initialize_state(target.clone())
        final = runtime.finalize(state)
        assert torch.equal(final[:, mask], target[:, mask])
        targets.append(final[0, mask].numpy().astype(float))
    delta = targets[1] - targets[0]
    assert np.linalg.norm(delta - delta.mean(0), axis=1).max() < 2e-5

