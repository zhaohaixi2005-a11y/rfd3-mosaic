import torch
from rfd3.inference.symmetry.geometry_restoration import restore_generated_geometry
from rfd3.inference.symmetry.final_output_geometry import finalize_generated_output
from rfd3.inference.symmetry.scaffold_core_guidance import ScaffoldCoreGuidanceConfig,build_scaffold_core_topology
from test_interface_backbone_guard import native_fixture


def test_reference_free_restoration_checks_BB_after_the_actual_projector():
    healthy,_,f=native_fixture()
    f['is_ca']=torch.arange(healthy.shape[1])%4==1
    topology=build_scaffold_core_topology(f,f['is_motif_atom_with_fixed_coord'])
    assert topology.scaffold_contract is None
    def projected_candidate(value):
        result=value.clone()
        result[:,3]=result[:,2]+result.new_tensor([3.,0.,0.])
        return result
    result,details=restore_generated_geometry(healthy,topology,
        ScaffoldCoreGuidanceConfig(backbone_distance=2.,backbone_tolerance=.1),
        projector=projected_candidate,backbone_features=f,iterations=2)
    assert torch.equal(result,healthy)
    assert details['backbone_guard_checks']>0
    assert not details['applied']
    assert all(not trial['categories']['interface_backbone_physical']
        for step in details['steps'] for trial in step['line_search_trials'])


def test_whole_terminal_rollback_uses_Euler_when_no_repair_was_applied():
    healthy,bad,f=native_fixture()
    result,details=finalize_generated_output(bad,bad,[(f,{'bound':True})],
        finalizer=lambda value:value,backbone_only=True,terminal_baseline=healthy)
    assert torch.equal(result,healthy)
    assert details[0]['absolute_backbone_passed']
    assert details[0]['rollback_baseline']=='final_euler_state'
    assert details[0]['rollback_reason']=='terminal_backbone_regression'
    assert not details[0]['rejected_repair_check']['absolute_backbone_passed']


def test_whole_terminal_guard_checks_the_final_projected_candidate():
    healthy,_,f=native_fixture()
    shifted=healthy+.1
    def final_projector(value):
        result=value.clone()
        if result[0,0,0]>healthy[0,0,0]+.05:
            result[:,3]=result[:,2]+result.new_tensor([3.,0.,0.])
        return result
    result,details=finalize_generated_output(shifted,shifted,[(f,{'bound':True})],
        finalizer=final_projector,backbone_only=True,terminal_baseline=healthy)
    assert torch.equal(result,healthy)
    assert details[0]['rollback_reason']=='terminal_backbone_regression'
    assert not details[0]['rejected_repair_check']['terminal_backbone_nonregression']['passed']


def test_rollback_does_not_transform_the_validated_Euler_snapshot_again():
    healthy,_,f=native_fixture()
    calls=[]
    def non_idempotent_final_projector(value):
        calls.append(value.clone())
        result=value.clone()
        result[:,3]=result[:,2]+result.new_tensor([3.,0.,0.])
        return result
    result,details=finalize_generated_output(healthy,healthy,[(f,{'bound':True})],
        finalizer=non_idempotent_final_projector,backbone_only=True,
        terminal_baseline=healthy)
    assert len(calls)==1
    assert torch.equal(result,healthy)
    assert details[0]['terminal_backbone_nonregression']['passed']
    assert not details[0]['rejected_repair_check']['terminal_backbone_nonregression']['passed']
