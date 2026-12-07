"""Multi-trajectory workers must retain the compiler's precision sidecar."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rfd3.inference.input_parsing import (
    DesignInputSpecification,
    ensure_input_is_abspath,
)
from rfd3_mosaic.experiment_worker import _merged_rfd3_input
from rfd3_mosaic.pose_tasks import _compile_pose, _freeze_pose
from rfd3_mosaic.sampling_plan import compile_sampling_plan, design_sampling_assignments
from rfd3_mosaic.scaffold_tasks import _compile
from rfd3_mosaic.schema import load_user_design
from test_engine_design_isolation import engine_with_forward, loader, read_ledger
from test_pose_coverage import fixture


def test_sixteen_precision_examples_build_and_dispatch_with_distinct_rng(tmp_path):
    config = fixture(tmp_path, designs=16)
    design = load_user_design(config)
    manifest, *_ = _compile_pose(design, tmp_path / "pose")
    frozen = _freeze_pose(design, manifest["initialization_samples"])
    _, directory = _compile(frozen, tmp_path / "native")
    original = directory / "rfd3_input.json"
    original_bytes = original.read_bytes()
    assignments = design_sampling_assignments(compile_sampling_plan(frozen))
    assert len(assignments) == 16
    merged, by_example = _merged_rfd3_input(
        tmp_path / "merged.json",
        assemblies={0: SimpleNamespace(input_path=original)},
        assignments=assignments,
    )
    payload = json.loads(merged.read_text())
    assert len(payload) == len(by_example) == 16
    assert [v["extra"]["mosaic_diffusion_seed"] for v in payload.values()] == list(
        range(42, 58)
    )
    assert original.read_bytes() == original_bytes
    for body in payload.values():
        reference = body["extra"]["fixed_input_mapping"]
        assert Path(reference["file"]) == directory / "mapping.json"
        assert hashlib.sha256(Path(reference["file"]).read_bytes()).hexdigest() == reference["sha256"]
    # Actual precision guard/native builder for the boundary examples, without
    # loaded weights. The relative sidecar fails here before this repair.
    for body in (next(iter(payload.values())), list(payload.values())[-1]):
        array = DesignInputSpecification.safe_init(
            **ensure_input_is_abspath(copy.deepcopy(body), merged)
        ).build()
        assert array.is_motif_atom_with_fixed_coord.sum() == 30
    # Actual Mosaic engine dispatch; only the loader/model forward are CPU
    # fakes. All16 examples must execute with one already-loaded engine.
    result_dir = tmp_path / "outputs"
    result_dir.mkdir()
    engine, calls = engine_with_forward(result_dir)
    with patch("rfd3.engine.assemble_distributed_inference_loader_from_json", loader):
        engine._run_multi(payload)
    assert len(calls) == len(set(calls)) == 16
    outcomes = read_ledger(result_dir)
    assert outcomes["generated_designs"] == 16
    assert outcomes["failed_designs"] == outcomes["not_run_designs"] == 0
