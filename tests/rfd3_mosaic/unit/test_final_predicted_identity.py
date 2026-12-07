import numpy as np
import pytest
import torch
from atomworks.ml.encoding_definitions import AF3SequenceEncoding
from rfd3.inference.symmetry.predicted_output_binding import bind_predicted_output
from rfd3.inference.symmetry.output_geometry_guard import audit_bound_geometry,native_labels,audit_exported_geometry
from rfd3.inference.symmetry.covalent_geometry_repair import repair_native_covalent_geometry
from test_covalent_geometry_repair import lhd_fixture


def unknown_conditioning():
    x,f=lhd_fixture('lhd_mobile');prediction=f['restype'].clone();tokens=f['atom_to_token_map']
    fixed=f['is_motif_atom_with_fixed_coord'];f=dict(f)
    f['is_motif_atom_with_fixed_seq']=fixed.clone()
    names=AF3SequenceEncoding().decode(prediction.numpy()).tolist()
    for t in range(len(names)):
        if not fixed[tokens==t].all():names[t]='UNK'
    f['restype']=torch.tensor(AF3SequenceEncoding().encode(np.array(names)))
    return x,f,prediction


def test_original_unk_to_predicted_proline_cannot_omit_ring_checks():
    x,f,prediction=unknown_conditioning()
    bound,binding=bind_predicted_output(f,prediction,batch=0,association_scheme='dense')
    assert binding['bound']
    tokens=f['atom_to_token_map'];labels=native_labels(bound)
    token=94;ids=torch.nonzero(tokens==token).flatten().tolist()
    n=next(i for i in ids if labels[i]=='N');cd=next(i for i in ids if labels[i]=='CD')
    assert not bound['is_virtual'][cd]
    bad=x.clone();direction=bad[0,cd]-bad[0,n];bad[0,cd]=bad[0,n]+direction/torch.linalg.vector_norm(direction)*1.612
    audit=audit_bound_geometry(bad,bound,x)
    assert not audit['accepted']
    assert any(r['kind']=='proline_ring_closure' and r['token']==token for r in audit['sidechain_regressions'])
    assert any(r['token']==token and abs(r['N_CD_length']-1.612)<1e-5 for r in audit['proline_ring_checks'])


def test_missing_prediction_rejects_unknown_without_alanine_substitution():
    x,f,_=unknown_conditioning()
    y,d=repair_native_covalent_geometry(x,f,projector=lambda value:value)
    assert torch.equal(x,y) and not d['applied']
    assert d['batches'][0]['reason']=='final_output_identity_unresolved'


def test_batch_and_dense_slot_binding_matches_the_actual_exporter():
    x,f,prediction=unknown_conditioning();other=prediction.clone()
    names=AF3SequenceEncoding().decode(other.numpy()).tolist();names[94]='ALA'
    other=torch.tensor(AF3SequenceEncoding().encode(np.array(names)))
    seq=torch.stack([prediction,other]);b0,_=bind_predicted_output(f,seq,batch=0,association_scheme='dense');b1,_=bind_predicted_output(f,seq,batch=1,association_scheme='dense')
    ids=torch.nonzero(f['atom_to_token_map']==94).flatten().tolist()
    assert 'CD' in [native_labels(b0)[i] for i in ids]
    assert all(native_labels(b1)[i]!='CD' or b1['is_virtual'][i] for i in ids)
    # Native virtual role V1 is physical PRO CD under the dense export policy.
    f=dict(f);codes=f['ref_atom_name_chars'].clone();labels=native_labels(b0)
    for i in ids:
        if labels[i]=='CD':codes[i]=torch.tensor([ord(c)-32 for c in 'V1  '])
    f['ref_atom_name_chars']=codes;bound,_=bind_predicted_output(f,prediction,association_scheme='dense')
    assert any(native_labels(bound)[i]=='CD' and not bound['is_virtual'][i] for i in ids)


def test_real_cleanup_export_audits_predicted_pro_ring_not_conditioning():
    from biotite.structure import AtomArray
    aa=AtomArray(7);aa.atom_name=np.array(['N','CA','C','O','CB','CG','CD']);aa.res_name[:]='PRO';aa.chain_id[:]='A';aa.res_id[:]=1
    from biotite.structure.info import residue
    ideal=residue('PRO');lookup={n:p for n,p in zip(ideal.atom_name,ideal.coord)}
    aa.coord=np.array([lookup[n] for n in aa.atom_name]);aa.add_annotation('is_protein',bool);aa.is_protein[:]=True
    direction=aa.coord[6]-aa.coord[0];aa.coord[6]=aa.coord[0]+direction/np.linalg.norm(direction)*1.612
    audit=audit_exported_geometry(aa)
    assert not audit['accepted'] and audit['stage']=='after_virtual_cleanup_export'
    assert audit['proline_ring_checks'] and not audit['absolute_sidechain_geometry_passed']


def test_carboxylate_equivalent_oxygen_and_arg_resonance_are_not_bad_bonds():
    from rfd3.inference.symmetry.output_geometry_guard import bond_targets
    for residue,carbon,oxygen in [('ASP','CG','OD1'),('ASP','CG','OD2'),('GLU','CD','OE1'),('GLU','CD','OE2')]:
        targets=bond_targets(residue,carbon,oxygen,1.343)
        assert min(abs(1.24-t) for t in targets)<.1
        assert min(abs(2.47-t) for t in targets)>.1
    for nitrogen in ['NE','NH1','NH2']:
        assert min(abs(1.289-t) for t in bond_targets('ARG','CZ',nitrogen,1.406))<.1


def test_real_aspartate_severe_oxygen_distortion_is_rejected_after_export():
    from biotite.structure import AtomArray
    from biotite.structure.info import residue
    aa=AtomArray(8);aa.atom_name=np.array(['N','CA','C','O','CB','CG','OD1','OD2']);aa.res_name[:]='ASP';aa.chain_id[:]='A';aa.res_id[:]=1
    ideal=residue('ASP');lookup={n:p for n,p in zip(ideal.atom_name,ideal.coord)};aa.coord=np.array([lookup[n] for n in aa.atom_name]);aa.add_annotation('is_protein',bool);aa.is_protein[:]=True
    for atom in [6,7]:
        vector=aa.coord[atom]-aa.coord[5];aa.coord[atom]=aa.coord[5]+vector/np.linalg.norm(vector)*1.24
    healthy=audit_exported_geometry(aa)
    assert not any(row['kind']=='sidechain_bond' for row in healthy['sidechain_failures_first100'])
    vector=aa.coord[7]-aa.coord[5];aa.coord[7]=aa.coord[5]+vector/np.linalg.norm(vector)*2.47
    bad=audit_exported_geometry(aa)
    assert not bad['accepted']
    assert any(row['kind']=='sidechain_bond' and abs(row['length']-2.47)<1e-5 for row in bad['sidechain_failures_first100'])


def test_nonfixed_known_conditioning_cannot_stand_in_for_missing_final_output_prediction():
    x,f=lhd_fixture('lhd_mobile');f=dict(f)
    f['final_output_uses_sequence_head']=True
    f['is_motif_atom_with_fixed_seq']=f['is_motif_atom_with_fixed_coord'].clone()
    bound,d=bind_predicted_output(f,None,association_scheme='dense')
    assert bound is None and d['reason']=='final_output_identity_unresolved'
    bound,d=bind_predicted_output(f,f['restype'],association_scheme='dense')
    assert bound is not None and d['bound']
