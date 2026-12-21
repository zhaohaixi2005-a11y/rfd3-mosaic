"""Audit the actual finalized output without repair, rollback, or resampling."""


def finalize_generated_output(
    coordinates,
    baseline,
    bindings,
    *,
    finalizer,
):
    from rfd3.inference.symmetry.output_geometry_guard import audit_bound_geometry

    def audit(value):
        rows = []
        for batch, (bound, binding) in enumerate(bindings):
            row = (
                audit_bound_geometry(
                    value[batch : batch + 1], bound, baseline[batch : batch + 1]
                )
                if bound is not None
                else {
                    "identity_bound": False,
                    "accepted": False,
                    "reason": binding["reason"],
                }
            )
            row.update(identity_binding=binding, stage="after_final_runtime_projection")
            rows.append(row)
        return rows

    result = finalizer(coordinates)
    return result, audit(result)
