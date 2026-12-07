"""Final, explicit ablation policy; applied after all compiler preferences."""

MINIMAL_SAMPLER = {
    "kind": "symmetry",
    "allow_realignment": False,
    "fixed_motif_finalization_mode": "motif_precedence",
    "preserve_fixed_motif_during_symmetry": True,
    "require_motif_constraint_groups": True,
    "symmetry_state_mode": "orbit_average",
    "symmetry_noise_mode": "coupled",
    "symmetry_execution_backend": "explicit_all_copy",
    "interface_seed_compactness_weight": 0.0,
    "scaffold_core_intra_chain_weight": 0.0,
    "scaffold_core_inter_chain_excess_penalty": 0.0,
    "enable_graph_interface_guidance": False,
    "enable_symmetric_scaffold_packing": False,
    "enable_generated_cross_chain_topology_guidance": False,
    "enable_generated_polymer_continuity_guidance": False,
    "enable_orbit_rigid_motif_mobility": False,
    "motif_mobility_apply_updates": False,
    "motif_mobility_proposal_source": "denoiser",
    "generated_geometry_backbone_only": False,
    "enable_assembly_robust_capture": False,
    "assembly_capture_weight": 0.0,
    "enable_supplied_interface_robust_capture": False,
    "supplied_interface_capture_weight": 0.0,
    "enable_partial_cylindrical_network_conditioning": False,
    "enable_final_covalent_graph_refinement": False,
    "measure_scaffold_core": False,
    "enable_generated_peptide_geometry_repair": False,
    "enable_generated_covalent_geometry_repair": False,
    "minimal_control": True,
}


def resolve_minimal_control(sampling, example, resolved):
    extra = example.get("extra") or {}
    symmetry = example.get("symmetry") or {}
    if (
        symmetry.get("id") != "C3"
        or sampling.get("execution_backend") != "explicit_all_copy"
    ):
        raise ValueError(
            "exact_minimal currently requires explicit locked-interface C3"
        )
    orbits = extra.get("motif_constraint_orbits") or []
    if not orbits or not extra.get("motif_constraint_groups"):
        raise ValueError("exact_minimal requires compiler-bound fixed interface groups")
    if any(o.get("mobility_mode") != "fixed" for o in orbits):
        raise ValueError("exact_minimal rejects mobile motif orbits")
    if (
        any(
            extra.get(k)
            for k in (
                "cylindrical_constraints",
                "mosaic_scaffold_contract",
                "lhd101_motif_drag",
            )
        )
        or example.get("partial_t") is not None
    ):
        raise ValueError(
            "exact_minimal rejects cylindrical, mobile and scaffold/partial tasks"
        )
    if extra.get("public_task") not in (None, "preserve_supplied_geometry"):
        raise ValueError("exact_minimal supports preserving supplied interfaces only")
    if (
        sampling.get("scaffold_packing", "off") != "off"
        or sampling.get("motion_protocol", "mosaic_guided") != "mosaic_guided"
    ):
        raise ValueError("exact_minimal rejects requested packing or motion")
    if any(
        r.get("satisfaction_stage") == "output" and r.get("required", True)
        for r in extra.get("assembly_interface_relations", [])
    ):
        raise ValueError("exact_minimal cannot discard a required generated interface")
    result = {**resolved, **MINIMAL_SAMPLER}
    repair = sampling.get("final_geometry_repair", False)
    result.update(
        enable_generated_peptide_geometry_repair=repair,
        enable_generated_covalent_geometry_repair=repair,
        enable_control_diagnostics=sampling.get("control_diagnostics", False),
        save_pre_repair_coordinates=repair,
    )
    return result
