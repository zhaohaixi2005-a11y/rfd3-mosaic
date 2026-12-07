"""Do not repair an incompatible compiler reference by redefining its target."""
import tempfile
import unittest
from pathlib import Path
import torch
from rfd3.inference.symmetry.symmetry_utils import (
    apply_symmetry_to_xyz_atomwise, build_symmetry_orbit_layout,
)
from rfd3.model.inference_sampler import SampleDiffusionWithSymmetry
from rfd3_mosaic.output.standalone import _CompiledAtom, _write_cif
from rfd3_mosaic.structure import AtomRecord, read_structure_atoms
import test_symmetry_motif_finalization as legacy_tests


class FixedCoordinatePrecisionTest(unittest.TestCase):
    def fixture(self):
        f = legacy_tests.SymmetryMotifFinalizationTestCase._c3_features()
        f['fixed_coordinate_reference'] = 'compiler_float64_v1'
        canonical = torch.tensor([[[22.1234567, 5.7654321, -1.2345678],
                                   [23.2345678, 4.6543210, -2.3456789]]])
        x = apply_symmetry_to_xyz_atomwise(canonical.repeat(1,3,1),f,partial_diffusion=True)
        sampler=SampleDiffusionWithSymmetry(gamma_0=.6,symmetry_state_mode='orbit_average',symmetry_noise_mode='coupled',
            preserve_fixed_motif_during_symmetry=True)
        sampler._exact_symmetry_orbit_layout=build_symmetry_orbit_layout(f,like=x)
        return f,x,sampler

    def test_compiler_reference_is_bitwise_retained_for_every_batch(self):
        f,x,sampler=self.fixture()
        x[:,2,0]+=0.0002
        prepared=sampler._prepare_static_symmetry_target(x,torch.ones(6,dtype=torch.bool),f,diffusion_batch_size=2)
        self.assertTrue(torch.equal(prepared,x.expand(2,-1,-1)))

    def test_strict_reference_rejects_instead_of_averaging(self):
        f,x,sampler=self.fixture()
        x[:,2,0]+=.004
        sampler.symmetry_orbit_max_error=1.0
        with self.assertRaisesRegex(ValueError,'strict symmetry tolerance'):
            sampler._prepare_static_symmetry_target(x,torch.ones(6,dtype=torch.bool),f,diffusion_batch_size=1)

    def test_old_inputs_keep_original_target_projection(self):
        f,x,sampler=self.fixture()
        del f['fixed_coordinate_reference']
        x[:,2,0]+=.004
        prepared=sampler._prepare_static_symmetry_target(x,torch.ones(6,dtype=torch.bool),f,diffusion_batch_size=1)
        self.assertFalse(torch.equal(prepared,x))

    def test_CIF_preserves_original_double_precision_coordinates(self):
        coords=(12.123456789012345,-2.9876543210123456,1.2345678901234567)
        original=AtomRecord('ATOM',1,'CA','','ALA','A',1,'',coords,'C')
        atom=_CompiledAtom(atom_index=0,chain_id='A',entity_id='1',label_seq_id=1,entity_type='protein',
            coordinate=coords,source_atom=original,fragment_instance_id='f',source_fragment_id='s',
            motion_group_instance_id='g',orbit_id='o',copy_index=0,transform_id='C3:e')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'source.cif'
            _write_cif(path,[atom])
            self.assertEqual(read_structure_atoms(path)[0].coordinate,coords)
