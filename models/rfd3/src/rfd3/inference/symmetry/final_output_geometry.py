"""Absolute final-state checks, rollback, and truthful repair diagnostics."""


def finalize_generated_output(coordinates, baseline, bindings, *, finalizer, isolate_batches=False, peptide_diagnostics=None, covalent_diagnostics=None, backbone_only=False, features=None, terminal_baseline=None):
    """BB rejection returns the earlier snapshot; exceptions stop the caller.

    Do not turn a binding, projector, or audit exception into a successful
    fallback. BB projector callbacks receive a private coordinate copy.
    """
    from rfd3.inference.symmetry.output_geometry_guard import audit_bound_geometry, audit_bound_backbone
    terminal_guards = None
    if terminal_baseline is not None and backbone_only:
        from rfd3.inference.symmetry.interface_backbone_guard import interface_backbone_geometry_guard
        baseline = terminal_baseline
        terminal_guards = [interface_backbone_geometry_guard(baseline[b:b+1], bound)
            if bound is not None else None for b,(bound,_) in enumerate(bindings)]
    def audit(value):
        rows=[]
        for batch,(bound,binding) in enumerate(bindings):
            checker=audit_bound_backbone if backbone_only else audit_bound_geometry
            row=checker(value[batch:batch+1],bound,baseline[batch:batch+1]) if bound is not None else {'identity_bound':False,'accepted':False,'reason':binding['reason']}
            has_nonprotein_metadata = features is not None and 'native_export_res_name_codes' in features
            if (backbone_only or has_nonprotein_metadata) and bound is not None and features is not None:
                from rfd3.inference.symmetry.final_candidate_adapter import prepare_export
                export=prepare_export(value[batch:batch+1],features,bound,binding['association_scheme'],backbone_only=backbone_only)
                certificate_key = 'backbone_export_certificate' if backbone_only else 'refinement_export_certificate'
                row[certificate_key]={'publication':{'export_identity':export['export_identity']},'quality_scope':'backbone_only' if backbone_only else 'native_allatom_guards',
                    'accepted':export['accepted'],'nonprotein_contract':export['nonprotein_contract']}
                row['prepared_export']=export
                row['accepted']=bool(row['accepted'] and export['accepted'])
            row.update(identity_binding=binding,stage='after_final_runtime_projection')
            rows.append(row)
        return rows
    def passed(rows):
        return all(r.get('identity_bound',False) and r.get('accepted',False) and r.get('absolute_backbone_passed',False) and (backbone_only or r.get('absolute_sidechain_geometry_passed',False)) for r in rows)
    result=finalizer(coordinates.clone() if terminal_guards is not None else coordinates)
    checks=audit(result)
    terminal_checks = ([guard(result[b:b+1]) if guard is not None else {'passed': True, 'reason': 'no_full_backbone_binding'}
        for b,guard in enumerate(terminal_guards)] if terminal_guards is not None else None)
    if terminal_checks is not None:
        for row,check in zip(checks,terminal_checks):
            row['terminal_backbone_nonregression'] = check
            row['rollback_baseline'] = 'final_euler_state'
    repaired=any((d or {}).get('applied',False) for d in (peptide_diagnostics,covalent_diagnostics))
    terminal_regression = terminal_checks is not None and any(not c['passed'] for c in terminal_checks)
    rolled_back=(repaired and not passed(checks)) or terminal_regression
    if rolled_back:
        rejected=checks
        # Keep original predictions and original hard constraints, even if the
        # original itself remains infeasible; never turn failure into a pass.
        if isolate_batches:
            import torch
            restored=result.clone()
            bad=[not passed([row]) or (terminal_checks is not None and not terminal_checks[b]['passed']) for b,row in enumerate(checks)]
            for batch,reject in enumerate(bad):
                if reject:restored[batch:batch+1]=baseline[batch:batch+1]
            # BB terminal snapshots already passed the runtime projector at
            # final Euler. Re-projecting this fallback can itself worsen a
            # satisfied BB constraint through floating-point averaging. The
            # native caller commits it with finalize_verified(), which checks
            # symmetry closure, exact fixed XYZ, and cylindrical constraints.
            result=restored if terminal_guards is not None else finalizer(restored)
            for detail in (peptide_diagnostics,covalent_diagnostics):
                if detail is None:continue
                batches=detail.get('batches',[])
                for batch,reject in enumerate(bad):
                    if reject and batch<len(batches):
                        batches[batch].update(applied=False,reason='per_design_final_geometry_rollback')
                if batches:detail['applied']=any(row.get('applied',False) for row in batches)
        else:
            result=baseline.clone() if terminal_guards is not None else finalizer(baseline.clone())
        checks=audit(result)
        if terminal_guards is not None:
            for b,(row,guard) in enumerate(zip(checks,terminal_guards)):
                row['terminal_backbone_nonregression'] = guard(result[b:b+1]) if guard is not None else {'passed': True, 'reason': 'no_full_backbone_binding'}
                row['rollback_baseline'] = 'final_euler_state'
        for batch,(row,failed) in enumerate(zip(checks,rejected)):
            if not isolate_batches or bad[batch]:
                row.update(stage='finalize_rollback_to_original_prediction',rejected_repair_check=failed,
                    rollback_reason='terminal_backbone_regression' if terminal_regression else 'final_absolute_geometry_guard')
    for detail in (peptide_diagnostics,covalent_diagnostics):
        if detail is None:continue
        detail['after_finalize_checks']=checks
        detail['absolute_backbone_passed']=all(r.get('absolute_backbone_passed',False) for r in checks)
        detail['final_absolute_sidechain_geometry_passed']=None if backbone_only else all(r.get('absolute_sidechain_geometry_passed',False) for r in checks)
        if backbone_only:detail.update(quality_scope='backbone_only',generated_sidechain_quality='UNASSESSED')
        detail['final_geometry_passed']=passed(checks)
        if (rolled_back or (detail.get('applied',False) and not passed(checks))) and not isolate_batches:
            detail.update(applied=False,reason='finalize_absolute_geometry_guard_rollback' if rolled_back else 'finalize_absolute_geometry_check_failed')
    return result,checks
