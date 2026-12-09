# Cleanup validation

- Full Mosaic suite: **1,557 passed**, **1 skipped** (CUDA unavailable),
  with 363 passing subtests. Command: `TMPDIR=/private/tmp python -m pytest tests/rfd3_mosaic -q`.
  The explicit canonical temporary directory avoids macOS `/var` versus `/private/var`
  path-comparison failures in unrelated existing tests.
- Ruff 0.8.3 check and format: passed for `src models tests` (635 files).
- Mypy: no new errors relative to the frozen base. Both versions report the same
  two local environment/type errors in `rf3/model/layers/mlff.py:54` and
  `foundry/training/schedulers.py:49`; the full mypy gate is therefore not claimed green.
- Both Mosaic backend configurations, rejected legacy repair requests, final
  projection, retained failing geometry, input compilation, and export auditing
  are covered by the CPU suite. This is not a trained-checkpoint GPU quality test.
- `output_geometry_guard.py`, `predicted_output_binding.py`, `constraint_runtime.py`,
  and `joint_projector.py` are byte-for-byte unchanged from `90c0a97`.
- The existing LHD101-C3 paired-1000 benchmark remains on the original frozen commit;
  no jobs, inputs, thresholds, or source snapshots were modified.
