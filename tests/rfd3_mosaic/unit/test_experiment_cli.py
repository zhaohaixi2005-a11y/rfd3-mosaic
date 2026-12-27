import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import yaml

from rfd3_mosaic.cli import (
    _parser,
    _write_quick_experiment,
)
from rfd3_mosaic.experiment import (
    _resolve_profile_path,
    build_execution_plan,
    render_submission,
    resolve_experiment,
)
from rfd3_mosaic.experiment_worker import (
    _graph_interface_guidance_runtime,
    _motif_mobility_runtime,
    _symmetric_scaffold_packing_runtime,
    _verify_render_identity,
)


class ExperimentConfigTestCase(unittest.TestCase):
    def test_profile_path_survives_public_request_materialization(self) -> None:
        repository = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as temporary:
            resolved = _resolve_profile_path(
                "configs/rfd3_mosaic/sites/lrz/a100_80g.yaml",
                experiment_directory=Path(temporary) / "frozen-request",
                repository_root=repository,
            )

        self.assertEqual(
            resolved,
            (
                repository
                / "configs"
                / "rfd3_mosaic"
                / "sites"
                / "lrz"
                / "a100_80g.yaml"
            ).resolve(),
        )

    def test_legacy_site_profile_alias_is_source_checkout_only(self) -> None:
        repository = Path(__file__).resolve().parents[3]
        resolved = _resolve_profile_path(
            "v100",
            experiment_directory=repository,
            repository_root=repository,
        )

        self.assertEqual(
            resolved,
            (
                repository / "configs" / "rfd3_mosaic" / "sites" / "lrz" / "v100.yaml"
            ).resolve(),
        )

    def test_worker_enables_only_required_output_geometry_guidance(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rfd3_input.json"
            path.write_text(
                json.dumps(
                    {
                        "example": {
                            "extra": {
                                "assembly_interface_relations": [
                                    {
                                        "required": True,
                                        "satisfaction_stage": "output",
                                        "target_geometry": {
                                            "mode": "geometric_constraints",
                                            "contacts": {
                                                "min_heavy_atom_contacts": 0,
                                                "cutoff": 4.5,
                                            },
                                            "coverage": {"mode": "auto"},
                                        },
                                    }
                                ]
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            enabled = _graph_interface_guidance_runtime(path)

        self.assertTrue(enabled)

    def test_worker_does_not_guide_preserved_input_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rfd3_input.json"
            path.write_text(
                json.dumps(
                    {
                        "example": {
                            "extra": {
                                "motif_constraint_orbits": [{"mobility_mode": "fixed"}],
                                "assembly_interface_relations": [
                                    {
                                        "required": True,
                                        "satisfaction_stage": "input",
                                        "target_geometry": {
                                            "mode": "reference_transform"
                                        },
                                    }
                                ],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            guidance_enabled = _graph_interface_guidance_runtime(path)
            mobility_enabled, source = _motif_mobility_runtime(path)

        self.assertFalse(guidance_enabled)
        self.assertFalse(mobility_enabled)
        self.assertEqual(source, "denoiser")

    def test_worker_enables_explicit_symmetric_scaffold_packing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rfd3_input.json"
            path.write_text(
                json.dumps(
                    {
                        "example": {
                            "extra": {
                                "automatic_symmetric_scaffold_packing": {
                                    "mode": "symmetric_generated",
                                    "neighbour_policy": "cyclic_adjacent",
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            automatic = _symmetric_scaffold_packing_runtime(path)
            declared = _graph_interface_guidance_runtime(path)

        self.assertTrue(automatic)
        self.assertFalse(declared)

    def test_worker_enables_multiple_scaffold_objective_orbits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rfd3_input.json"
            path.write_text(
                json.dumps(
                    {
                        "example": {
                            "extra": {
                                "motif_constraint_orbits": [
                                    {
                                        "mobility_mode": "orbit_rigid",
                                        "mobility_proposal": ("scaffold_objectives"),
                                    },
                                    {
                                        "mobility_mode": "orbit_rigid",
                                        "mobility_proposal": ("scaffold_objectives"),
                                    },
                                ]
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            enabled, source = _motif_mobility_runtime(path)

        self.assertTrue(enabled)
        self.assertEqual(source, "scaffold_boundary")

    def test_worker_enables_compiler_declared_denoiser_mobility(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rfd3_input.json"
            path.write_text(
                json.dumps(
                    {
                        "example": {
                            "extra": {
                                "motif_constraint_orbits": [
                                    {
                                        "mobility_mode": "orbit_rigid",
                                        "mobility_proposal": "denoiser_fit",
                                    },
                                    {
                                        "mobility_mode": "fixed",
                                        "mobility_proposal": None,
                                    },
                                ]
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            enabled, source = _motif_mobility_runtime(path)

        self.assertTrue(enabled)
        self.assertEqual(source, "denoiser")

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.template_structure = self.root / "source.cif"
        self.template_structure.write_text("data_test\n", encoding="utf-8")
        self.template_input = self.root / "template.json"
        self.template_input.write_text(
            '{"source": {"input": "source.cif", "symmetry": {"id": "C3"}}}\n',
            encoding="utf-8",
        )
        self.checkpoint = self.root / "rfd3.ckpt"
        self.checkpoint.write_bytes(b"test checkpoint\n")
        self.profile = self.root / "profile.yaml"
        self.profile.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "name": "test-gpu",
                    "slurm": {
                        "partition": "test-gpu",
                        "gres": "gpu:1",
                        "cpus": 4,
                        "memory": "16G",
                        "walltime": "00:30:00",
                    },
                    "setup_commands": ["source /test/environment.sh"],
                    "checkpoint": str(self.checkpoint),
                    "foundry_checkpoint_dirs": "/checkpoints",
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write_experiment(self, payload) -> Path:
        path = self.root / "experiment.yaml"
        path.write_text(
            yaml.safe_dump(payload, sort_keys=False),
            encoding="utf-8",
        )
        return path

    def test_resolves_and_freezes_default_c3_drag_options(self) -> None:
        from rfd3_mosaic.sampling_defaults import C3_DRAG_DEFAULTS

        repository = Path(__file__).resolve().parents[3]
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "default-c3-drag",
                "topology": {
                    "kind": "interface_seed",
                    "config": str(
                        repository
                        / "configs/rfd3_mosaic/single_interface/lhd101_c3.yaml"
                    ),
                    "pose_seed": 0,
                },
                "sampling": {"enable_rigid_drag": True},
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs", "campaign": "test"},
            }
        )
        payload = yaml.safe_load(config.read_text())
        for backend, policy in (
            ("explicit_all_copy", "independent"),
            ("representative_monomer", "decoder_dependencies"),
        ):
            with self.subTest(backend=backend):
                payload["sampling"].update(
                    execution_backend=backend, representative_hidden_policy=policy
                )
                config = self._write_experiment(payload)
                resolved = resolve_experiment(config)
                plan = build_execution_plan(resolved)["sampling"]
                self.assertEqual(plan["execution_backend"], backend)
                self.assertEqual(plan["representative_hidden_policy"], policy)
                for name, value in C3_DRAG_DEFAULTS.items():
                    self.assertEqual(plan[name], value)
                script = render_submission(
                    resolved, output_directory=self.root / backend
                )
                frozen = yaml.safe_load(
                    (script.parent / "resolved_config.yaml").read_text()
                )
                for name, value in C3_DRAG_DEFAULTS.items():
                    self.assertEqual(frozen["sampling"][name], value)

        payload["sampling"].update(
            **C3_DRAG_DEFAULTS, representative_hidden_policy="independent"
        )
        with self.assertRaisesRegex(ValueError, "decoder_dependencies"):
            resolve_experiment(self._write_experiment(payload))

    def test_resolves_central_motif_exact_preset(self) -> None:
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "central-test",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                    "n_terminal_length": 20,
                    "c_terminal_length": 25,
                },
                "sampling": {"timesteps": 50, "designs": 12, "seed": 7},
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs", "campaign": "test"},
            }
        )

        resolved = resolve_experiment(config)

        accelerated_payload = yaml.safe_load(config.read_text())
        accelerated_payload["sampling"].update(
            mosaic_denoiser_backend="padded",
            mosaic_network_precision="bf16-mixed",
            cache_static_atom_pair_bias=False,
        )
        accelerated = config.with_name("accelerated.yaml")
        accelerated.write_text(yaml.safe_dump(accelerated_payload))
        settings = build_execution_plan(resolve_experiment(accelerated))["sampling"]
        self.assertEqual(settings["mosaic_denoiser_backend"], "padded")
        self.assertEqual(settings["mosaic_network_precision"], "bf16-mixed")
        self.assertFalse(settings["cache_static_atom_pair_bias"])
        with self.assertRaisesRegex(ValueError, "padded denoiser"):
            resolve_experiment(accelerated, low_memory_override=True)

        self.assertEqual(resolved.payload["topology"]["kind"], "central_motif")
        self.assertEqual(resolved.payload["sampling"]["preset"], "exact_mosaic")
        self.assertEqual(resolved.payload["sampling"]["designs"], 12)
        self.assertFalse(resolved.payload["sampling"]["low_memory_mode"])
        low_memory = resolve_experiment(config, low_memory_override=True)
        self.assertTrue(build_execution_plan(low_memory)["sampling"]["low_memory_mode"])
        payload = yaml.safe_load(config.read_text())
        payload["sampling"]["low_memory_mode"] = True
        config.write_text(yaml.safe_dump(payload))
        standard = resolve_experiment(config, low_memory_override=False)
        self.assertFalse(build_execution_plan(standard)["sampling"]["low_memory_mode"])
        self.assertTrue(
            yaml.safe_load(config.read_text())["sampling"]["low_memory_mode"]
        )
        sampler = resolved.payload["sampling"]["sampler"]
        self.assertFalse(sampler["allow_realignment"])
        self.assertTrue(sampler["preserve_fixed_motif_during_symmetry"])
        self.assertEqual(sampler["symmetry_state_mode"], "orbit_average")
        self.assertEqual(resolved.payload["resources"]["slurm"]["cpus"], 4)
        self.assertEqual(resolved.payload["resources"]["executor"], "slurm")
        provenance = resolved.payload["provenance"]
        self.assertIn("repository", provenance)
        self.assertIn("commit", provenance["repository"])
        compatibility = provenance["foundry_compatibility"]
        self.assertEqual(
            compatibility["manifest"]["engine_id"],
            "mosaic-rfd3",
        )
        self.assertEqual(len(compatibility["sha256"]), 64)

    def test_rendered_sbatch_delegates_to_worker(self) -> None:
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "render-test",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                },
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs", "campaign": "test"},
            }
        )
        resolved = resolve_experiment(config)

        run_day = resolved.payload["output"]["run_date"]
        self.assertEqual(
            resolved.run_root,
            Path(resolved.payload["output"]["root"]) / run_day / "render-test",
        )

        script = render_submission(resolved, output_directory=self.root / "rendered")
        text = script.read_text(encoding="utf-8")

        self.assertIn("#SBATCH --partition=test-gpu", text)
        self.assertIn("python -m rfd3_mosaic.experiment_worker", text)
        self.assertNotIn("python -m rfd3.run_inference", text)
        self.assertTrue((script.parent / "resolved_config.yaml").is_file())
        self.assertTrue((script.parent / "provenance.json").is_file())
        self.assertTrue((script.parent / "source_snapshot.tar.gz").is_file())
        self.assertIn('SOURCE_ROOT="$RUN_DIR/software"', text)
        self.assertIn('--source-root "$SOURCE_ROOT"', text)
        self.assertIn(f"RUN_ROOT={resolved.run_root}", text)
        resolved_payload = yaml.safe_load(
            (script.parent / "resolved_config.yaml").read_text(encoding="utf-8")
        )
        identity = resolved_payload["provenance"]["render_identity"]
        self.assertGreater(identity["source_snapshot"]["file_count"], 0)
        roles = {record["role"] for record in identity["files"]}
        self.assertIn("central motif template", roles)
        self.assertIn("central motif structure", roles)
        self.assertEqual(
            resolved_payload["resources"]["checkpoint_sha256"],
            identity["checkpoint"]["sha256"],
        )

    def test_render_rejects_a_declared_checkpoint_digest_mismatch(self) -> None:
        profile = yaml.safe_load(self.profile.read_text(encoding="utf-8"))
        profile["checkpoint_sha256"] = "a" * 64
        self.profile.write_text(
            yaml.safe_dump(profile, sort_keys=False),
            encoding="utf-8",
        )
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "checkpoint-mismatch",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                },
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs", "campaign": "test"},
            }
        )

        with self.assertRaisesRegex(ValueError, "does not match"):
            render_submission(
                resolve_experiment(config),
                output_directory=self.root / "mismatch-render",
            )

    def test_render_fingerprints_interface_fragment_sources(self) -> None:
        assembly = self.root / "assembly.yaml"
        assembly.write_text(
            yaml.safe_dump(
                {
                    "assembly": {
                        "schema_version": 2,
                        "fragments": {
                            "left": {
                                "source": str(self.template_structure),
                            }
                        },
                    }
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "interface-render",
                "topology": {
                    "kind": "interface_seed",
                    "config": str(assembly),
                    "pose_seed": 42,
                },
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs", "campaign": "test"},
            }
        )

        script = render_submission(
            resolve_experiment(config),
            output_directory=self.root / "interface-rendered",
        )
        resolved_payload = yaml.safe_load(
            (script.parent / "resolved_config.yaml").read_text(encoding="utf-8")
        )
        roles = {
            record["role"]
            for record in resolved_payload["provenance"]["render_identity"]["files"]
        }
        self.assertIn("assembly specification", roles)
        self.assertIn("fragment source left", roles)

    def test_worker_rejects_input_changed_after_render(self) -> None:
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "input-mutation",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                },
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs", "campaign": "test"},
            }
        )
        script = render_submission(
            resolve_experiment(config),
            output_directory=self.root / "input-mutation-rendered",
        )
        resolved_payload = yaml.safe_load(
            (script.parent / "resolved_config.yaml").read_text(encoding="utf-8")
        )
        source_root = self.root / "extracted-source"
        source_root.mkdir()
        with tarfile.open(
            script.parent / "source_snapshot.tar.gz",
            mode="r:gz",
        ) as handle:
            handle.extractall(source_root)
        _verify_render_identity(
            resolved_payload,
            source_root=source_root,
        )

        self.template_structure.write_text("data_else\n", encoding="utf-8")

        with self.assertRaisesRegex(RuntimeError, "SHA256 changed"):
            _verify_render_identity(
                resolved_payload,
                source_root=source_root,
            )

    def test_builds_a_read_only_user_auditable_plan(self) -> None:
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "plan-test",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                    "n_terminal_length": 20,
                    "c_terminal_length": 25,
                },
                "sampling": {"timesteps": 50, "seed": 7},
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs", "campaign": "test"},
            }
        )

        plan = build_execution_plan(resolve_experiment(config))

        self.assertEqual(plan["design"]["topology"], "central_motif")
        constraint = plan["design"]["effective_constraints"][0]
        self.assertEqual(constraint["operator"], "fixed_xyz")
        self.assertEqual(constraint["selector"], "B1-31")
        self.assertEqual(
            constraint["orbit_scope"],
            "complete_symmetry_orbit",
        )
        self.assertEqual(plan["sampling"]["timesteps"], 50)
        self.assertEqual(plan["sampling"]["compiled_pose_count"], 1)
        self.assertEqual(
            plan["sampling"]["design_semantics"],
            "shared_input_pose_independent_diffusion_samples",
        )
        self.assertEqual(plan["execution"]["profile"], "test-gpu")
        self.assertEqual(plan["software"]["compatibility_id"], "mosaic-rfd3")

    def test_resolves_internal_envelope_for_public_user_design(self) -> None:
        public = self.root / "public-design.yaml"
        public.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "name": "public-design",
                    "input": str(self.template_structure),
                    "symmetry": "C3",
                    "generation": [
                        {
                            "kind": "terminal",
                            "anchor": "A1",
                            "terminus": "n",
                            "length": 20,
                        }
                    ],
                    "constraints": [
                        {"kind": "fixed_xyz", "selector": "A1"},
                    ],
                    "sampling": {
                        "initial_pose": {
                            "radius": {"minimum": 20.0, "maximum": 30.0},
                            "orientation": {"method": "uniform_so3"},
                            "seed": 100,
                        }
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        envelope = self._write_experiment(
            {
                "schema_version": 1,
                "name": "public-envelope",
                "topology": {
                    "kind": "user_design",
                    "config": str(public),
                },
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs", "campaign": "public"},
            }
        )

        resolved = resolve_experiment(envelope)
        plan = build_execution_plan(resolved)

        self.assertEqual(resolved.payload["topology"]["kind"], "user_design")
        self.assertEqual(plan["design"]["topology"], "user_design")
        self.assertEqual(
            plan["design"]["effective_constraints"][0]["operator"],
            "fixed_xyz",
        )
        self.assertEqual(plan["sampling"]["compiled_pose_count"], 1)
        self.assertEqual(
            plan["sampling"]["design_semantics"],
            "shared_input_pose_independent_diffusion_samples",
        )

    def test_render_freezes_public_design_away_from_mutable_source(self) -> None:
        public = self.root / "mutable-public-design.yaml"
        public.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "name": "frozen-public-design",
                    "input": str(self.template_structure),
                    "symmetry": "C3",
                    "generation": [
                        {
                            "kind": "terminal",
                            "anchor": "A1",
                            "terminus": "n",
                            "length": 20,
                        }
                    ],
                    "constraints": [
                        {"kind": "fixed_xyz", "selector": "A1"},
                    ],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        envelope = self._write_experiment(
            {
                "schema_version": 1,
                "name": "frozen-public-envelope",
                "topology": {"kind": "user_design", "config": str(public)},
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs", "campaign": "public"},
            }
        )
        script = render_submission(
            resolve_experiment(envelope),
            output_directory=self.root / "public-rendered",
        )
        resolved_payload = yaml.safe_load(
            (script.parent / "resolved_config.yaml").read_text(encoding="utf-8")
        )
        frozen_design = script.parent / "public_user_design.yaml"
        self.assertEqual(
            Path(resolved_payload["topology"]["config"]),
            frozen_design,
        )
        self.assertEqual(
            resolved_payload["provenance"]["public_user_design_source"]["path"],
            str(public.resolve()),
        )

        source_root = self.root / "public-extracted-source"
        source_root.mkdir()
        with tarfile.open(
            script.parent / "source_snapshot.tar.gz",
            mode="r:gz",
        ) as handle:
            handle.extractall(source_root)

        public.write_text("changed: after submission\n", encoding="utf-8")
        self.profile.write_text("changed: after submission\n", encoding="utf-8")
        _verify_render_identity(resolved_payload, source_root=source_root)

        frozen_design.write_text("tampered: true\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "public user design"):
            _verify_render_identity(resolved_payload, source_root=source_root)

    def test_plan_command_supports_machine_readable_output(self) -> None:
        arguments = _parser().parse_args(["plan", "design.yaml", "--format", "json"])

        self.assertEqual(arguments.command, "plan")
        self.assertEqual(arguments.format, "json")

    def test_doctor_command_has_downloaded_install_defaults(self) -> None:
        arguments = _parser().parse_args(["doctor"])

        self.assertEqual(arguments.command, "doctor")
        self.assertEqual(arguments.profile, "local")
        self.assertIsNone(arguments.checkpoint)

    def test_quick_commands_default_to_site_independent_direct_execution(
        self,
    ) -> None:
        central = _parser().parse_args(
            [
                "central",
                "--input",
                "input.pdb",
                "--motif",
                "A1",
                "--output",
                "run",
            ]
        )
        interface = _parser().parse_args(
            [
                "interface",
                "--config",
                "input.yaml",
                "--pose-seed",
                "1",
                "--output",
                "run",
            ]
        )

        self.assertEqual(central.profile, "local")
        self.assertEqual(interface.profile, "local")

    def test_product_commands_have_stable_public_arguments(self) -> None:
        run = _parser().parse_args(
            ["run", "design.yaml", "--profile", "p100", "--dry-run"]
        )
        status = _parser().parse_args(
            ["status", "5733788", "--root", "/runs", "--format", "json"]
        )
        report = _parser().parse_args(
            ["report", "/runs/design/5733788", "--output", "report.html"]
        )
        runs = _parser().parse_args(
            ["runs", "--root", "/runs", "--limit", "5", "--rebuild"]
        )

        self.assertEqual(run.command, "run")
        self.assertTrue(run.dry_run)
        self.assertEqual(status.command, "status")
        self.assertEqual(status.format, "json")
        self.assertEqual(report.command, "report")
        self.assertEqual(report.output, Path("report.html"))
        self.assertEqual(runs.command, "runs")
        self.assertEqual(runs.limit, 5)
        self.assertTrue(runs.rebuild)

    def test_resolves_official_rfd3_control_preset(self) -> None:
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "official-control",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                },
                "sampling": {
                    "preset": "official_rfd3",
                    "timesteps": 200,
                    "seed": 102,
                },
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs", "campaign": "official-a"},
            }
        )

        resolved = resolve_experiment(config)
        sampler = resolved.payload["sampling"]["sampler"]

        self.assertEqual(
            sampler["fixed_motif_finalization_mode"],
            "official_reinsert_then_project",
        )
        self.assertFalse(sampler["preserve_fixed_motif_during_symmetry"])
        self.assertFalse(sampler["require_motif_constraint_groups"])
        self.assertEqual(sampler["symmetry_state_mode"], "legacy_asu")
        self.assertEqual(sampler["symmetry_noise_mode"], "independent")

    def test_unknown_fields_fail_closed(self) -> None:
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "bad-test",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                    "mystery": True,
                },
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs"},
            }
        )

        with self.assertRaisesRegex(ValueError, "Unknown central_motif"):
            resolve_experiment(config)

    def test_boolean_strings_are_rejected(self) -> None:
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "bad-boolean",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                },
                "sampling": {"low_memory_mode": "false"},
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs"},
            }
        )

        with self.assertRaisesRegex(ValueError, "must be true or false"):
            resolve_experiment(config)

    def test_dump_trajectories_is_an_explicit_boolean(self) -> None:
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "trajectory-test",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                },
                "sampling": {"dump_trajectories": True},
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs"},
            }
        )

        resolved = resolve_experiment(config)

        self.assertTrue(resolved.payload["sampling"]["dump_trajectories"])

    def test_invalid_declared_checkpoint_digest_is_rejected(self) -> None:
        profile = yaml.safe_load(self.profile.read_text(encoding="utf-8"))
        profile["checkpoint_sha256"] = "not-a-digest"
        self.profile.write_text(
            yaml.safe_dump(profile, sort_keys=False),
            encoding="utf-8",
        )
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "bad-checkpoint-digest",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                },
                "resources": {"profile": self.profile.name},
                "output": {"root": "runs"},
            }
        )

        with self.assertRaisesRegex(ValueError, "64-character SHA256"):
            resolve_experiment(config)

    def test_profile_override_accepts_a_path(self) -> None:
        config = self._write_experiment(
            {
                "schema_version": 1,
                "name": "profile-path",
                "topology": {
                    "kind": "central_motif",
                    "template_input": self.template_input.name,
                    "fixed_selector": "B1-31",
                },
                "resources": {"profile": "unused-profile"},
                "output": {"root": "runs"},
            }
        )

        resolved = resolve_experiment(config, profile_override=self.profile)

        self.assertEqual(resolved.profile_path, self.profile.resolve())

    def test_quick_central_command_writes_internal_experiment(self) -> None:
        arguments = _parser().parse_args(
            [
                "central",
                "--input",
                str(self.template_input),
                "--motif",
                "B1-31",
                "--n-length",
                "20",
                "--c-length",
                "25",
                "--output",
                str(self.root / "runs"),
                "--profile",
                str(self.profile),
                "--preset",
                "official_rfd3",
                "--dry-run",
            ]
        )

        path = _write_quick_experiment(arguments)
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))

        self.assertEqual(payload["topology"]["kind"], "central_motif")
        self.assertEqual(payload["topology"]["fixed_selector"], "B1-31")
        self.assertEqual(payload["topology"]["n_terminal_length"], 20)
        self.assertEqual(payload["topology"]["c_terminal_length"], 25)
        self.assertEqual(payload["sampling"]["preset"], "official_rfd3")


if __name__ == "__main__":
    unittest.main()
