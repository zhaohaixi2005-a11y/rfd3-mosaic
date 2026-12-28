"""Diagnostics must inspect the checkpoint that execution would resolve."""

from pathlib import Path

import pytest
import yaml

from rfd3_mosaic.doctor import installation_diagnostics


@pytest.mark.parametrize("profile_has_checkpoint", [False, True])
def test_profile_checkpoint_is_relative_to_profile_not_working_directory(
    tmp_path, monkeypatch, profile_has_checkpoint
):
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir()
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    actual = profile_dir if profile_has_checkpoint else work_dir
    (actual / "weights.ckpt").write_bytes(b"path-check placeholder")
    profile = profile_dir / "local.yaml"
    profile.write_text(
        yaml.safe_dump({"executor": "local", "checkpoint": "weights.ckpt"})
    )
    monkeypatch.chdir(work_dir)

    report = installation_diagnostics(profile=str(profile))

    check = next(item for item in report["checks"] if item["id"] == "checkpoint")
    assert check["passed"] is profile_has_checkpoint
    assert Path(check["detail"]) == profile_dir / "weights.ckpt"


def test_explicit_checkpoint_override_is_relative_to_working_directory(
    tmp_path, monkeypatch
):
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir()
    profile = profile_dir / "local.yaml"
    profile.write_text(
        yaml.safe_dump({"executor": "local", "checkpoint": "missing.ckpt"})
    )
    (tmp_path / "override.ckpt").write_bytes(b"path-check placeholder")
    monkeypatch.chdir(tmp_path)

    report = installation_diagnostics(
        profile=str(profile), checkpoint=Path("override.ckpt")
    )

    check = next(item for item in report["checks"] if item["id"] == "checkpoint")
    assert check["passed"]
    assert Path(check["detail"]) == tmp_path / "override.ckpt"
