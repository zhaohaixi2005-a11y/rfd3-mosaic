"""Validated user-facing experiment configuration and Slurm rendering."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shlex
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from rfd3_mosaic.constraint_plan import compile_constraint_plan
from rfd3_mosaic.design_preferences import resolved_preferences_payload
from rfd3_mosaic.installation import (
    bundled_resource_path,
    installation_root,
    source_repository_root,
)
from rfd3_mosaic.provenance.software import (
    collect_repository_provenance,
    file_identity,
    load_compatibility_manifest,
)
from rfd3_mosaic.provenance.source_snapshot import create_source_snapshot
from rfd3_mosaic.run_layout import dated_experiment_root, utc_run_day
from rfd3_mosaic.sampling_defaults import (
    apply_c3_drag_defaults,
    interface_seed_symmetry,
)
from rfd3_mosaic.sampling_plan import (
    compile_sampling_plan,
    design_sampling_assignments,
)
from rfd3_mosaic.schema import load_user_design
from rfd3_mosaic.schema.design import SCAFFOLD_PACKING_MODES

SCHEMA_VERSION = 1
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
TOPOLOGY_KINDS = {"interface_seed", "central_motif", "user_design"}
AUTHORING_SOURCE_ROLES = frozenset(
    {
        "experiment source",
        "execution profile",
        "Foundry compatibility manifest",
    }
)
SAMPLER_PRESETS: dict[str, dict[str, Any]] = {
    "exact_mosaic": {
        "kind": "symmetry",
        "allow_realignment": False,
        "fixed_motif_finalization_mode": "motif_precedence",
        "preserve_fixed_motif_during_symmetry": True,
        "require_motif_constraint_groups": True,
        "symmetry_state_mode": "orbit_average",
        "symmetry_noise_mode": "coupled",
    },
    "official_rfd3": {
        "kind": "symmetry",
        "allow_realignment": False,
        "fixed_motif_finalization_mode": "official_reinsert_then_project",
        "preserve_fixed_motif_during_symmetry": False,
        "require_motif_constraint_groups": False,
        "symmetry_state_mode": "legacy_asu",
        "symmetry_noise_mode": "independent",
    },
}


def _repository_root() -> Path:
    """Return a source checkout when present, otherwise the installation root."""

    return source_repository_root() or installation_root()


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return payload


def _reject_unknown(mapping: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = set(mapping) - allowed
    if unknown:
        raise ValueError(f"Unknown {label} fields: {sorted(unknown)}")


def _safe_name(value: Any, label: str) -> str:
    result = str(value or "")
    if not SAFE_NAME.fullmatch(result) or result in {".", ".."}:
        raise ValueError(f"{label} must be one safe name, observed {result!r}")
    return result


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a positive integer") from error
    if result < 1:
        raise ValueError(f"{label} must be a positive integer")
    return result


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a non-negative integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a non-negative integer") from error
    if result < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return result


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be true or false")
    return value


def _single_line(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\n" in value or "\r" in value:
        raise ValueError(f"{label} must be one non-empty line")
    return value


def _optional_sha256(value: Any, label: str) -> str | None:
    if value is None:
        return None
    result = _single_line(value, label).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", result):
        raise ValueError(f"{label} must be one 64-character SHA256 digest")
    return result


def _resolve_path(value: Any, *, base: Path, label: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError(f"{label} must be a non-empty path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _resolve_existing_file(value: Any, *, base: Path, label: str) -> Path:
    path = _resolve_path(value, base=base, label=label)
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def _resolve_profile_path(
    value: Any,
    *,
    experiment_directory: Path,
    repository_root: Path,
) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("resources.profile must be a profile name or path")
    requested = Path(value).expanduser()
    if requested.suffix in {".yaml", ".yml"} or requested.parent != Path("."):
        if requested.is_absolute():
            return _resolve_existing_file(
                requested,
                base=experiment_directory,
                label="execution profile",
            )
        # A public design is first frozen into a request directory.  CLI path
        # overrides, however, are commonly written relative to the repository
        # from which the command is invoked.  Preserve experiment-relative
        # paths when they exist, then fall back to the repository checkout so
        # freezing does not silently change the meaning of ``--profile``.
        experiment_relative = (experiment_directory / requested).resolve()
        if experiment_relative.is_file():
            return experiment_relative
        repository_relative = (repository_root / requested).resolve()
        if repository_relative.is_file():
            return repository_relative
        raise FileNotFoundError(
            f"execution profile does not exist: {experiment_relative} "
            f"(also checked {repository_relative})"
        )
    profile = (
        repository_root / "configs" / "rfd3_mosaic" / "execution" / f"{value}.yaml"
    )
    if not profile.is_file():
        site_profile = (
            repository_root
            / "configs"
            / "rfd3_mosaic"
            / "sites"
            / "lrz"
            / f"{value}.yaml"
        )
        if site_profile.is_file():
            profile = site_profile
    if not profile.is_file():
        profile = bundled_resource_path(
            Path("configs/rfd3_mosaic/execution") / f"{value}.yaml"
        )
    if not profile.is_file():
        raise FileNotFoundError(
            f"Unknown execution profile {value!r}; expected {profile}"
        )
    return profile.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _runtime_dependency_files(payload: dict[str, Any]) -> list[tuple[str, Path]]:
    """Resolve every input file read again inside the allocated worker."""

    topology = payload["topology"]
    project = Path(payload["project_directory"])
    dependencies: list[tuple[str, Path]] = []
    if topology["kind"] == "central_motif":
        template = Path(topology["template_input"])
        dependencies.append(("central motif template", template))
        template_payload = json.loads(template.read_text(encoding="utf-8"))
        if not isinstance(template_payload, dict) or len(template_payload) != 1:
            raise ValueError(
                "Central motif template must contain exactly one RFD3 example"
            )
        example = next(iter(template_payload.values()))
        if not isinstance(example, dict) or not example.get("input"):
            raise ValueError("Central motif template has no input structure")
        structure = Path(str(example["input"])).expanduser()
        if not structure.is_absolute():
            structure = template.parent / structure
        dependencies.append(("central motif structure", structure.resolve()))
    elif topology["kind"] == "interface_seed":
        config = Path(topology["config"])
        dependencies.append(("assembly specification", config))
        config_payload = _load_yaml(config)
        wrapped = config_payload.get("assembly")
        if wrapped is None:
            wrapped = config_payload.get("interface_seed", config_payload)
        if not isinstance(wrapped, dict):
            raise ValueError("Assembly specification must contain a mapping")
        fragments = wrapped.get("fragments") or {}
        if not isinstance(fragments, dict):
            raise ValueError("Assembly fragments must be a mapping")
        for fragment_id, fragment in fragments.items():
            if not isinstance(fragment, dict) or not fragment.get("source"):
                raise ValueError(f"Assembly fragment {fragment_id!r} has no source")
            source = Path(str(fragment["source"])).expanduser()
            if not source.is_absolute():
                source = project / source
            dependencies.append((f"fragment source {fragment_id}", source.resolve()))
        manifest = topology.get("pose_candidate_manifest")
        if manifest is not None:
            dependencies.append(("pose candidate manifest", Path(manifest)))
    else:
        design_path = Path(topology["config"])
        design = load_user_design(design_path)
        dependencies.extend(
            [
                ("public user design", design_path),
                ("public design structure", design.input),
            ]
        )
        if design.sampling.scaffold_artifact is not None:
            artifact_path = design.sampling.scaffold_artifact
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            structure_path = Path(artifact["structure_path"])
            if not structure_path.is_absolute():
                structure_path = artifact_path.parent / structure_path
            dependencies.extend(
                [
                    ("complete scaffold artifact", artifact_path),
                    ("complete scaffold structure", structure_path.resolve()),
                ]
            )

    provenance = payload["provenance"]
    dependencies.extend(
        [
            ("experiment source", Path(provenance["experiment_source"])),
            ("execution profile", Path(provenance["profile_source"])),
            (
                "Foundry compatibility manifest",
                Path(provenance["foundry_compatibility"]["path"]),
            ),
        ]
    )
    unique: dict[Path, str] = {}
    for role, path in dependencies:
        unique.setdefault(path.expanduser().resolve(), role)
    return [(role, path) for path, role in unique.items()]


def _freeze_render_identity(payload: dict[str, Any]) -> dict[str, Any]:
    """Create the fail-closed identity contract consumed by the worker."""

    resources = payload["resources"]
    checkpoint = Path(resources["checkpoint"]).expanduser().resolve()
    checkpoint_record = file_identity(checkpoint, role="RFD3 checkpoint")
    declared_checkpoint_sha = resources.get("checkpoint_sha256")
    observed_checkpoint_sha = checkpoint_record["sha256"]
    if (
        declared_checkpoint_sha is not None
        and declared_checkpoint_sha != observed_checkpoint_sha
    ):
        raise ValueError(
            "Execution profile checkpoint_sha256 does not match the "
            f"checkpoint: {declared_checkpoint_sha} != {observed_checkpoint_sha}"
        )
    # A profile may omit the digest because the checkpoint exists only on the
    # target cluster.  Rendering there materializes the exact digest into the
    # resolved configuration before the job is submitted.
    resources["checkpoint_sha256"] = observed_checkpoint_sha
    repository = collect_repository_provenance(Path(payload["project_directory"]))
    all_dependency_records = [
        file_identity(path, role=role)
        for role, path in _runtime_dependency_files(payload)
    ]
    by_role = {record["role"]: record for record in all_dependency_records}
    provenance = payload["provenance"]
    expected_source_hashes = {
        "experiment source": provenance["experiment_sha256"],
        "execution profile": provenance["profile_sha256"],
        "Foundry compatibility manifest": provenance["foundry_compatibility"]["sha256"],
    }
    for role, expected_sha256 in expected_source_hashes.items():
        observed_sha256 = by_role[role]["sha256"]
        if observed_sha256 != expected_sha256:
            raise RuntimeError(
                f"{role} changed between resolution and render: "
                f"{expected_sha256} != {observed_sha256}"
            )
    dependency_records = [
        record
        for record in all_dependency_records
        if record["role"] not in AUTHORING_SOURCE_ROLES
    ]
    authoring_source_records = [
        record
        for record in all_dependency_records
        if record["role"] in AUTHORING_SOURCE_ROLES
    ]
    return {
        "schema_version": 1,
        "repository": repository,
        "files": dependency_records,
        "authoring_sources": authoring_source_records,
        "checkpoint": checkpoint_record,
    }


def _freeze_public_user_design(
    payload: dict[str, Any],
    output_directory: Path,
) -> None:
    """Make queued public runs independent of the mutable authoring YAML.

    The resolved experiment used to retain the path to the user's live design
    file.  A queued worker therefore read a different design whenever that
    file was edited after submission, even though the Mosaic source code was
    already executing from an immutable snapshot.  Store a normalized design
    beside the resolved experiment and point the worker at that frozen copy.
    Runtime structures remain separately fingerprinted by render_identity.
    """

    topology = payload["topology"]
    if topology["kind"] != "user_design":
        return
    source = Path(topology["config"]).expanduser().resolve()
    design = load_user_design(source)
    frozen_path = output_directory / "public_user_design.yaml"
    frozen_path.write_text(
        yaml.safe_dump(
            design.model_dump(
                mode="json",
                by_alias=True,
                exclude_none=True,
            ),
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    payload["provenance"]["public_user_design_source"] = {
        "path": str(source),
        "sha256": _sha256(source),
    }
    topology["config"] = str(frozen_path.resolve())


@dataclass(frozen=True)
class ResolvedExperiment:
    """Fully resolved experiment plus its source provenance."""

    source_path: Path
    profile_path: Path
    payload: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.payload["name"])

    @property
    def run_root(self) -> Path:
        output = self.payload["output"]
        run_day = output.get("run_date")
        if run_day is None:
            return Path(output["root"]) / output["campaign"] / self.name
        return dated_experiment_root(
            output["root"],
            run_day=str(run_day),
            experiment=self.name,
        )


def build_execution_plan(experiment: ResolvedExperiment) -> dict[str, Any]:
    """Return a read-only, user-auditable description of one experiment."""

    payload = experiment.payload
    topology = payload["topology"]
    sampling = payload["sampling"]
    resources = payload["resources"]
    sampling_assignments = None
    if topology["kind"] == "central_motif":
        effective_constraints = [
            {
                "operator": "fixed_xyz",
                "selector": topology["fixed_selector"],
                "atom_scope": "all_motif_atoms",
                "orbit_scope": "complete_symmetry_orbit",
                "source": "central_motif compatibility preset",
            }
        ]
        generation = {
            "n_terminal_length": topology["n_terminal_length"],
            "c_terminal_length": topology["c_terminal_length"],
        }
        input_record = {"template_input": topology["template_input"]}
    elif topology["kind"] == "interface_seed":
        effective_constraints = [
            {
                "operator": "fixed_xyz",
                "selector": "compiled interface-seed constraint groups",
                "atom_scope": "all_seed_atoms",
                "orbit_scope": "complete_symmetry_orbits",
                "source": "interface_seed compatibility preset",
            }
        ]
        generation = {"linker_length": topology["linker_length"]}
        input_record = {
            "config": topology["config"],
            "pose_candidate_manifest": topology["pose_candidate_manifest"],
            "pose_seed": topology["pose_seed"],
        }
    else:
        declared = load_user_design(topology["config"])
        sampling_plan = compile_sampling_plan(declared)
        sampling_assignments = design_sampling_assignments(sampling_plan)
        constraint_plan = compile_constraint_plan(declared)
        effective_constraints = [
            {
                "operator": operator.operator,
                "selector": operator.selector,
                "atom_scope": operator.atoms.value,
                "orbit_scope": operator.orbit_scope.value,
                "controlled_dofs": list(operator.controlled_dofs),
                "parameters": operator.parameters,
                **(
                    {"coupling_group": (operator.coupling_group or operator.id)}
                    if operator.operator == "fixed_xyz"
                    else {}
                ),
                "source": "UserDesignSpec",
            }
            for operator in constraint_plan.operators
        ]
        generation = {
            "regions": [item.model_dump(mode="json") for item in declared.generation],
            "connections": [
                item.model_dump(mode="json", by_alias=True)
                for item in declared.connections
            ],
        }
        input_record = {
            "config": topology["config"],
            "structure": str(declared.input),
            "symmetry": (
                declared.symmetry
                if isinstance(declared.symmetry, str)
                else declared.symmetry.id
            ),
            "components": {
                component_id: component.model_dump(mode="json")
                for component_id, component in declared.components.items()
            },
            "interfaces": [
                interface.model_dump(mode="json") for interface in declared.interfaces
            ],
            "resolved_preferences": resolved_preferences_payload(declared),
        }

    compatibility = payload["provenance"]["foundry_compatibility"]
    repository = payload["provenance"]["repository"]
    compiled_pose_count = (
        len({item.pose_index for item in sampling_assignments})
        if sampling_assignments is not None
        else 1
    )
    replicates_per_pose = int(sampling["replicates_per_pose"])
    diffusion_samples_per_pose = sampling["designs"]
    design_semantics = "shared_input_pose_independent_diffusion_samples"
    return {
        "schema_version": 1,
        "name": experiment.name,
        "design": {
            "topology": topology["kind"],
            "input": input_record,
            "generation": generation,
            "effective_constraints": effective_constraints,
        },
        "sampling": {
            "preset": sampling["preset"],
            "timesteps": sampling["timesteps"],
            "designs": sampling["designs"],
            "compiled_pose_count": compiled_pose_count,
            "diffusion_samples_per_compiled_pose": diffusion_samples_per_pose,
            "replicates_per_pose": replicates_per_pose,
            "design_semantics": design_semantics,
            "pose_scope": "task",
            "runtime_mobility_independent_of_input_pose": True,
            "seed": sampling["seed"],
            "seed_role": "rfd3_diffusion_rng",
            "execution_backend": sampling["execution_backend"],
            "mosaic_denoiser_backend": sampling["mosaic_denoiser_backend"],
            "mosaic_network_precision": sampling["mosaic_network_precision"],
            "drag_pair_pooling": sampling["drag_pair_pooling"],
            "drag_schedule": sampling["drag_schedule"],
            "drag_transport": sampling["drag_transport"],
            "representative_hidden_policy": sampling["representative_hidden_policy"],
            "cache_static_atom_pair_bias": sampling["cache_static_atom_pair_bias"],
            "enable_rigid_drag": sampling.get("enable_rigid_drag", False),
            "geometry_postprocess": sampling["geometry_postprocess"],
            "neighbour_radius": sampling["neighbour_radius"],
            "dump_trajectories": sampling["dump_trajectories"],
            "scaffold_packing": sampling["scaffold_packing"],
            "low_memory_mode": sampling["low_memory_mode"],
            "effective_sampler": sampling["sampler"],
        },
        "execution": {
            "profile": resources["profile_name"],
            "executor": resources["executor"],
            "slurm": resources["slurm"],
            "checkpoint": resources["checkpoint"],
            "checkpoint_sha256": resources["checkpoint_sha256"],
        },
        "output": {"run_root": str(experiment.run_root)},
        "software": {
            "commit": repository["commit"],
            "branch": repository["branch"],
            "tracked_dirty": repository["tracked_dirty"],
            "working_tree_diff_sha256": repository["working_tree_diff_sha256"],
            "compatibility_id": compatibility["manifest"]["engine_id"],
            "foundry_base_commit": compatibility["manifest"]["foundry"]["base_commit"],
            "compatibility_manifest_sha256": compatibility["sha256"],
        },
    }


def resolve_experiment(
    path: str | Path,
    *,
    profile_override: str | Path | None = None,
    low_memory_override: bool | None = None,
) -> ResolvedExperiment:
    """Load, validate and resolve an experiment without changing state."""

    source_path = Path(path).expanduser().resolve()
    raw = _load_yaml(source_path)
    _reject_unknown(
        raw,
        {"schema_version", "name", "topology", "sampling", "resources", "output"},
        "experiment",
    )
    if int(raw.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    name = _safe_name(raw.get("name"), "name")
    experiment_directory = source_path.parent
    repository_root = _repository_root()
    source_root = source_repository_root(repository_root)

    topology = raw.get("topology")
    if not isinstance(topology, dict):
        raise ValueError("topology must be a mapping")
    kind = str(topology.get("kind") or "")
    if kind not in TOPOLOGY_KINDS:
        raise ValueError(f"topology.kind must be one of {sorted(TOPOLOGY_KINDS)}")
    resolved_topology: dict[str, Any] = {"kind": kind}
    if kind == "central_motif":
        _reject_unknown(
            topology,
            {
                "kind",
                "template_input",
                "fixed_selector",
                "n_terminal_length",
                "c_terminal_length",
            },
            "central_motif topology",
        )
        resolved_topology.update(
            {
                "template_input": str(
                    _resolve_existing_file(
                        topology.get("template_input"),
                        base=experiment_directory,
                        label="topology.template_input",
                    )
                ),
                "fixed_selector": str(topology.get("fixed_selector") or ""),
                "n_terminal_length": _positive_integer(
                    topology.get("n_terminal_length", 35),
                    "topology.n_terminal_length",
                ),
                "c_terminal_length": _positive_integer(
                    topology.get("c_terminal_length", 35),
                    "topology.c_terminal_length",
                ),
            }
        )
        if not resolved_topology["fixed_selector"]:
            raise ValueError("topology.fixed_selector is required")
    elif kind == "interface_seed":
        _reject_unknown(
            topology,
            {
                "kind",
                "config",
                "pose_candidate_manifest",
                "pose_seed",
                "linker_length",
                "example_id",
            },
            "interface_seed topology",
        )
        resolved_topology["config"] = str(
            _resolve_existing_file(
                topology.get("config"),
                base=experiment_directory,
                label="topology.config",
            )
        )
        manifest = topology.get("pose_candidate_manifest")
        pose_seed = topology.get("pose_seed")
        if manifest is not None and pose_seed is not None:
            raise ValueError(
                "pose_candidate_manifest and pose_seed are mutually exclusive"
            )
        if manifest is None and pose_seed is None:
            raise ValueError(
                "interface_seed requires pose_candidate_manifest or pose_seed "
                "for reproducible geometry"
            )
        resolved_topology["pose_candidate_manifest"] = (
            str(
                _resolve_existing_file(
                    manifest,
                    base=experiment_directory,
                    label="topology.pose_candidate_manifest",
                )
            )
            if manifest is not None
            else None
        )
        resolved_topology["pose_seed"] = (
            _nonnegative_integer(pose_seed, "topology.pose_seed")
            if pose_seed is not None
            else None
        )
        linker_length = topology.get("linker_length")
        resolved_topology["linker_length"] = (
            _nonnegative_integer(linker_length, "topology.linker_length")
            if linker_length is not None
            else None
        )
        resolved_topology["example_id"] = _safe_name(
            topology.get("example_id", name),
            "topology.example_id",
        )
    else:
        _reject_unknown(
            topology,
            {"kind", "config", "example_id"},
            "user_design topology",
        )
        resolved_topology["config"] = str(
            _resolve_existing_file(
                topology.get("config"),
                base=experiment_directory,
                label="topology.config",
            )
        )
        resolved_topology["example_id"] = _safe_name(
            topology.get("example_id", name),
            "topology.example_id",
        )

    sampling = raw.get("sampling") or {}
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be a mapping")
    if "enable_hoyeung_rigid_drag" in sampling:
        if "enable_rigid_drag" in sampling:
            raise ValueError(
                "Specify only sampling.enable_rigid_drag, not both drag keys"
            )
        sampling = sampling.copy()
        sampling["enable_rigid_drag"] = sampling.pop("enable_hoyeung_rigid_drag")
    if low_memory_override is not None:
        sampling = {**sampling, "low_memory_mode": low_memory_override}
    if sampling.get("enable_rigid_drag") is True and kind in {
        "interface_seed",
        "user_design",
    }:
        topology_payload = _load_yaml(Path(resolved_topology["config"]))
        symmetry = (
            interface_seed_symmetry(topology_payload)
            if kind == "interface_seed"
            else topology_payload.get("symmetry")
        )
        sampling = apply_c3_drag_defaults(sampling, symmetry=symmetry)
    _reject_unknown(
        sampling,
        {
            "preset",
            "timesteps",
            "designs",
            "replicates_per_pose",
            "seed",
            "low_memory_mode",
            "mosaic_denoiser_backend",
            "mosaic_network_precision",
            "drag_pair_pooling",
            "drag_schedule",
            "drag_transport",
            "cache_static_atom_pair_bias",
            "enable_rigid_drag",
            "representative_hidden_policy",
            "execution_backend",
            "geometry_postprocess",
            "neighbour_radius",
            "dump_trajectories",
            "scaffold_packing",
            "screening",
        },
        "sampling",
    )
    preset = str(sampling.get("preset", "exact_mosaic"))
    if preset not in SAMPLER_PRESETS:
        raise ValueError("sampling.preset must be one of " f"{sorted(SAMPLER_PRESETS)}")
    denoiser = str(sampling.get("mosaic_denoiser_backend", "legacy"))
    network_precision = str(sampling.get("mosaic_network_precision", "32-true"))
    drag_pair_pooling = str(sampling.get("drag_pair_pooling", "full"))
    drag_schedule = str(sampling.get("drag_schedule", "constant"))
    drag_transport = str(sampling.get("drag_transport", "none"))
    if drag_transport not in {"none", "sequence_linear"}:
        raise ValueError("sampling.drag_transport must be none or sequence_linear")
    if drag_schedule not in {"constant", "early_stop", "linear_decay"}:
        raise ValueError(
            "sampling.drag_schedule must be constant, early_stop or linear_decay"
        )
    if drag_pair_pooling not in {"full", "affected_tokens"}:
        raise ValueError("sampling.drag_pair_pooling must be full or affected_tokens")
    if denoiser not in {"legacy", "padded"}:
        raise ValueError("sampling.mosaic_denoiser_backend must be legacy or padded")
    if network_precision not in {"32-true", "bf16-mixed"}:
        raise ValueError(
            "sampling.mosaic_network_precision must be 32-true or bf16-mixed"
        )
    if preset != "exact_mosaic" and (
        denoiser != "legacy" or network_precision != "32-true"
    ):
        raise ValueError("Mosaic network options require sampling.preset=exact_mosaic")
    if denoiser == "padded" and (
        sampling.get("low_memory_mode", False)
        or not (
            sampling.get("execution_backend", "explicit_all_copy")
            == "explicit_all_copy"
            or (
                sampling.get("execution_backend") == "representative_monomer"
                and sampling.get("representative_hidden_policy")
                == "decoder_dependencies"
            )
        )
        or sampling.get("cache_static_atom_pair_bias", True)
    ):
        raise ValueError(
            "Mosaic padded denoiser requires standard memory, explicit_all_copy "
            "or representative_monomer/decoder_dependencies, "
            "and cache_static_atom_pair_bias=false"
        )
    timesteps = _positive_integer(sampling.get("timesteps", 50), "sampling.timesteps")
    if not 2 <= timesteps <= 200:
        raise ValueError("sampling.timesteps must be between 2 and 200")
    backend = str(sampling.get("execution_backend", "explicit_all_copy"))
    if backend not in {
        "explicit_all_copy",
        "local_neighbourhood",
        "representative_monomer",
    }:
        raise ValueError(
            "sampling.execution_backend must be explicit_all_copy or "
            "local_neighbourhood or representative_monomer"
        )
    if preset == "official_rfd3" and backend != "explicit_all_copy":
        raise ValueError(
            "sampling.preset=official_rfd3 requires "
            "execution_backend=explicit_all_copy"
        )
    geometry_postprocess = str(sampling.get("geometry_postprocess", "check_only"))
    hidden_policy = str(sampling.get("representative_hidden_policy", "independent"))
    if hidden_policy not in {"independent", "decoder_dependencies"}:
        raise ValueError(
            "sampling.representative_hidden_policy must be independent or decoder_dependencies"
        )
    if geometry_postprocess != "check_only":
        raise ValueError(
            "Iterative geometry repair was removed; sampling.geometry_postprocess must be check_only"
        )
    drag = _boolean(
        sampling.get("enable_rigid_drag", False),
        "sampling.enable_rigid_drag",
    )
    if drag_pair_pooling != "full" and not drag:
        raise ValueError("affected_tokens pooling requires enable_rigid_drag=true")
    if drag_schedule != "constant" and not drag:
        raise ValueError("A nonconstant drag_schedule requires enable_rigid_drag=true")
    if drag_transport != "none" and not drag:
        raise ValueError("drag_transport requires enable_rigid_drag=true")
    if drag and (
        preset != "exact_mosaic"
        or sampling.get("low_memory_mode", False)
        or backend == "local_neighbourhood"
    ):
        raise ValueError(
            "Ho-Yeung drag requires exact Mosaic in standard memory with full-copy or decoder inference"
        )
    resolved_sampling = {
        "mosaic_denoiser_backend": denoiser,
        "mosaic_network_precision": network_precision,
        "drag_pair_pooling": drag_pair_pooling,
        "drag_schedule": drag_schedule,
        "drag_transport": drag_transport,
        "enable_rigid_drag": drag,
        "preset": preset,
        "timesteps": timesteps,
        "designs": _positive_integer(sampling.get("designs", 1), "sampling.designs"),
        "replicates_per_pose": _positive_integer(
            sampling.get("designs", 1)
            if sampling.get("replicates_per_pose") is None
            else sampling["replicates_per_pose"],
            "sampling.replicates_per_pose",
        ),
        "seed": _nonnegative_integer(sampling.get("seed", 42), "sampling.seed"),
        "low_memory_mode": _boolean(
            sampling.get("low_memory_mode", False),
            "sampling.low_memory_mode",
        ),
        "execution_backend": backend,
        "representative_hidden_policy": hidden_policy,
        "cache_static_atom_pair_bias": _boolean(
            sampling.get("cache_static_atom_pair_bias", preset != "official_rfd3"),
            "sampling.cache_static_atom_pair_bias",
        ),
        "geometry_postprocess": geometry_postprocess,
        "neighbour_radius": _nonnegative_integer(
            sampling.get("neighbour_radius", 1),
            "sampling.neighbour_radius",
        ),
        "dump_trajectories": _boolean(
            sampling.get("dump_trajectories", False),
            "sampling.dump_trajectories",
        ),
        "scaffold_packing": str(sampling.get("scaffold_packing", "off")),
        "screening": {},
        "sampler": dict(SAMPLER_PRESETS[preset]),
    }
    raw_screening = sampling.get("screening") or {}
    if not isinstance(raw_screening, dict):
        raise ValueError("sampling.screening must be a mapping")
    _reject_unknown(
        raw_screening,
        {"mode", "protocol", "retain_all_outputs"},
        "sampling.screening",
    )
    screening_mode = str(raw_screening.get("mode", "advisory"))
    if screening_mode not in {"off", "advisory"}:
        raise ValueError("sampling.screening.mode must be off or advisory")
    screening_protocol = str(raw_screening.get("protocol", "auto"))
    if screening_protocol not in {
        "auto",
        "generic_backbone",
        "hoyeung_lhd101",
    }:
        raise ValueError(
            "sampling.screening.protocol must be auto, generic_backbone, "
            "or hoyeung_lhd101"
        )
    retain_all_outputs = raw_screening.get("retain_all_outputs", True)
    if retain_all_outputs is not True:
        raise ValueError("sampling.screening.retain_all_outputs must remain true")
    resolved_sampling["screening"] = {
        "mode": screening_mode,
        "protocol": screening_protocol,
        "retain_all_outputs": True,
    }
    if resolved_sampling["replicates_per_pose"] != resolved_sampling["designs"]:
        raise ValueError(
            "One task shares one input pose; remove sampling.replicates_per_pose "
            "and use separate tasks for different poses"
        )
    if resolved_sampling["scaffold_packing"] not in SCAFFOLD_PACKING_MODES:
        raise ValueError("sampling.scaffold_packing must be off or symmetric_generated")

    resources = raw.get("resources")
    if not isinstance(resources, dict):
        raise ValueError("resources must be a mapping")
    _reject_unknown(
        resources,
        {"profile", "walltime", "memory", "cpus", "partition"},
        "resources",
    )
    profile_path = _resolve_profile_path(
        profile_override or resources.get("profile"),
        experiment_directory=experiment_directory,
        repository_root=repository_root,
    )
    profile = _load_yaml(profile_path)
    _reject_unknown(
        profile,
        {
            "schema_version",
            "name",
            "executor",
            "slurm",
            "setup_commands",
            "checkpoint",
            "checkpoint_sha256",
            "foundry_checkpoint_dirs",
        },
        "execution profile",
    )
    if int(profile.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError(f"profile schema_version must be {SCHEMA_VERSION}")
    executor = str(profile.get("executor", "slurm"))
    if executor not in {"slurm", "local"}:
        raise ValueError("profile.executor must be slurm or local")
    resolved_slurm: dict[str, Any] = {}
    slurm = profile.get("slurm")
    if executor == "slurm":
        if not isinstance(slurm, dict):
            raise ValueError("profile.slurm must be a mapping")
        _reject_unknown(
            slurm,
            {"partition", "gres", "cpus", "memory", "walltime", "qos", "account"},
            "profile.slurm",
        )
        resolved_slurm = dict(slurm)
        for key in ("partition", "memory", "walltime"):
            if resources.get(key) is not None:
                resolved_slurm[key] = resources[key]
        if resources.get("cpus") is not None:
            resolved_slurm["cpus"] = _positive_integer(
                resources["cpus"], "resources.cpus"
            )
        required_slurm = {"partition", "gres", "cpus", "memory", "walltime"}
        missing_slurm = required_slurm - set(resolved_slurm)
        if missing_slurm:
            raise ValueError(
                f"Execution profile lacks Slurm fields {sorted(missing_slurm)}"
            )
        resolved_slurm["cpus"] = _positive_integer(resolved_slurm["cpus"], "slurm.cpus")
        for key in ("partition", "gres", "memory", "walltime"):
            resolved_slurm[key] = _single_line(
                resolved_slurm[key],
                f"slurm.{key}",
            )
        for key in ("qos", "account"):
            if resolved_slurm.get(key) is not None:
                resolved_slurm[key] = _single_line(
                    resolved_slurm[key],
                    f"slurm.{key}",
                )
    elif slurm is not None:
        raise ValueError("profile.slurm must be omitted for executor=local")

    setup_commands = profile.get("setup_commands")
    if not isinstance(setup_commands, list):
        raise ValueError("profile.setup_commands must be a list")
    if not all(isinstance(item, str) and item for item in setup_commands):
        raise ValueError("Every setup command must be a non-empty string")
    checkpoint = _resolve_path(
        profile.get("checkpoint"),
        base=profile_path.parent,
        label="profile.checkpoint",
    )
    foundry_dirs = _resolve_path(
        profile.get("foundry_checkpoint_dirs"),
        base=profile_path.parent,
        label="profile.foundry_checkpoint_dirs",
    )
    checkpoint_sha256 = _optional_sha256(
        profile.get("checkpoint_sha256"),
        "profile.checkpoint_sha256",
    )

    output = raw.get("output")
    if not isinstance(output, dict):
        raise ValueError("output must be a mapping")
    _reject_unknown(output, {"root", "campaign"}, "output")
    resolved_output = {
        "root": str(
            _resolve_path(
                output.get("root"),
                base=experiment_directory,
                label="output.root",
            )
        ),
        "campaign": _safe_name(
            output.get("campaign", "rfd3_mosaic"),
            "output.campaign",
        ),
        "run_date": utc_run_day(),
    }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "topology": resolved_topology,
        "sampling": resolved_sampling,
        "resources": {
            "profile_name": _safe_name(profile.get("name"), "profile.name"),
            "executor": executor,
            "slurm": resolved_slurm,
            "setup_commands": list(setup_commands),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "foundry_checkpoint_dirs": str(foundry_dirs),
        },
        "output": resolved_output,
        "project_directory": str(repository_root),
        "installation_mode": (
            "source_checkout" if source_root is not None else "installed_distribution"
        ),
        "provenance": {
            "experiment_source": str(source_path),
            "experiment_sha256": _sha256(source_path),
            "profile_source": str(profile_path),
            "profile_sha256": _sha256(profile_path),
            "repository": collect_repository_provenance(repository_root),
            "foundry_compatibility": load_compatibility_manifest(
                (
                    source_root
                    / "configs"
                    / "rfd3_mosaic"
                    / "compatibility"
                    / "foundry.yaml"
                    if source_root is not None
                    else bundled_resource_path(
                        "configs/rfd3_mosaic/compatibility/foundry.yaml"
                    )
                )
            ),
        },
    }
    return ResolvedExperiment(source_path, profile_path, payload)


def render_submission(
    experiment: ResolvedExperiment,
    *,
    output_directory: str | Path | None = None,
) -> Path:
    """Write a frozen config, provenance and a short auditable sbatch file."""

    if output_directory is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = (
            experiment.run_root.parent / "_submissions" / experiment.name / timestamp
        )
    else:
        output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    resolved_payload = copy.deepcopy(experiment.payload)
    _freeze_public_user_design(resolved_payload, output)
    render_identity = _freeze_render_identity(resolved_payload)
    source_archive = output / "source_snapshot.tar.gz"
    source_checkout = resolved_payload.get("installation_mode") == "source_checkout"
    if source_checkout:
        try:
            render_identity["source_snapshot"] = create_source_snapshot(
                Path(resolved_payload["project_directory"]),
                source_archive,
            )
        except Exception:
            source_archive.unlink(missing_ok=True)
            output.rmdir()
            raise
    resolved_payload["provenance"]["render_identity"] = render_identity

    resolved_path = output / "resolved_config.yaml"
    resolved_path.write_text(
        yaml.safe_dump(resolved_payload, sort_keys=False),
        encoding="utf-8",
    )
    provenance = copy.deepcopy(resolved_payload["provenance"])
    provenance["resolved_config_sha256"] = _sha256(resolved_path)
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    resources = resolved_payload["resources"]
    slurm = resources["slurm"]
    run_root = experiment.run_root
    lines = ["#!/bin/bash -l"]
    if resources["executor"] == "slurm":
        lines.extend(
            [
                f"#SBATCH --job-name={experiment.name}",
                f"#SBATCH --partition={slurm['partition']}",
                f"#SBATCH --gres={slurm['gres']}",
                f"#SBATCH --cpus-per-task={slurm['cpus']}",
                f"#SBATCH --mem={slurm['memory']}",
                f"#SBATCH --time={slurm['walltime']}",
            ]
        )
        if slurm.get("qos"):
            lines.append(f"#SBATCH --qos={slurm['qos']}")
        if slurm.get("account"):
            lines.append(f"#SBATCH --account={slurm['account']}")
        lines.extend(
            [
                f"#SBATCH --output={output}/bootstrap-%j.out",
                f"#SBATCH --error={output}/bootstrap-%j.err",
            ]
        )
    lines.extend(
        [
            "",
            "set -euo pipefail",
            f"RUN_ROOT={shlex.quote(str(run_root))}",
            'RUN_ID="${SLURM_JOB_ID:-${RFD3_MOSAIC_JOB_ID:-}}"',
            'if [[ -n "${SLURM_ARRAY_JOB_ID:-}" && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then',
            '    RUN_ID="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"',
            "fi",
            'if [[ -z "$RUN_ID" ]]; then',
            '    echo "ERROR: no scheduler or local run identity"',
            "    exit 2",
            "fi",
            'RUN_DIR="$RUN_ROOT/$RUN_ID"',
            'if [[ -e "$RUN_DIR" ]]; then',
            '    echo "ERROR: refusing to reuse $RUN_DIR"',
            "    exit 2",
            "fi",
            'mkdir -p "$RUN_DIR"',
            'exec >"$RUN_DIR/run-$RUN_ID.out" ' '2>"$RUN_DIR/run-$RUN_ID.err"',
            *resources["setup_commands"],
        ]
    )
    worker_arguments = (
        "python -m rfd3_mosaic.experiment_worker "
        + "--resolved-config "
        + shlex.quote(str(resolved_path))
        + ' --run-dir "$RUN_DIR"'
    )
    if source_checkout:
        lines.extend(
            [
                f"SOURCE_ARCHIVE={shlex.quote(str(source_archive))}",
                "SOURCE_SNAPSHOT_SHA256="
                + shlex.quote(render_identity["source_snapshot"]["archive"]["sha256"]),
                'OBSERVED_SOURCE_SHA256=$(sha256sum "$SOURCE_ARCHIVE" '
                "| awk '{print $1}')",
                'if [[ "$OBSERVED_SOURCE_SHA256" != '
                '"$SOURCE_SNAPSHOT_SHA256" ]]; then',
                '    echo "ERROR: source snapshot SHA256 mismatch"',
                "    exit 3",
                "fi",
                'SOURCE_ROOT="$RUN_DIR/software"',
                'mkdir -p "$SOURCE_ROOT"',
                'tar -xzf "$SOURCE_ARCHIVE" -C "$SOURCE_ROOT"',
                'cd "$SOURCE_ROOT"',
                'export PYTHONPATH="$SOURCE_ROOT/src:'
                '$SOURCE_ROOT/models/rfd3/src:${PYTHONPATH:-}"',
                "export FOUNDRY_CHECKPOINT_DIRS="
                + shlex.quote(resources["foundry_checkpoint_dirs"]),
                worker_arguments + ' --source-root "$SOURCE_ROOT"',
                "",
            ]
        )
    else:
        lines.extend(
            [
                "export FOUNDRY_CHECKPOINT_DIRS="
                + shlex.quote(resources["foundry_checkpoint_dirs"]),
                worker_arguments,
                "",
            ]
        )
    script_path = output / "generated_job.sbatch"
    script_path.write_text("\n".join(lines), encoding="utf-8")
    return script_path
