# RFD3-Mosaic documentation

[Installation](INSTALLATION.md) · [First C3 task](WORKED_EXAMPLE.md) · [Batch runs](BATCH_RUNS.md) · [Troubleshooting](TROUBLESHOOTING.md) · [Choose a workflow](PROJECT_STATUS.md)

## Workflow reference

See the [example index](../../examples/rfd3_mosaic/README.md) for the
available YAML files and their command-line identifiers.

| Task | Documentation |
| --- | --- |
| Two-chain interfaces with continuous or discontinuous motifs | [Random Cn starts](HOYEUNG_CONTIG_INPUT.md) |
| Supplied pose or central motif | [Quick start](QUICKSTART.md) |
| Dihedral assemblies (D2 and D3) | [Experimental Dn starts and connectivity limits](EXPERIMENTAL_DIHEDRAL.md) |
| Inference backends | [Padded BF16 and C3 defaults](PADDED_INFERENCE.md) · [Inference options](REPRESENTATIVE_MONOMER.md) · [C₃ diagrams](../../README.md#how-mosaic-works) |
| Components and connections | [Workflow guide](WORKFLOW_GUIDE.md) · [CLI reference](USER_CLI.md) |
| Output interpretation | [Structure metrics](STRUCTURE_METRIC_PROVENANCE.md) · [Evaluation evidence](BACKBONE_EVALUATION_EVIDENCE.md) |

## Method references

- [Task and pose semantics (中文)](TASK_POSES.zh-CN.md)
- [LHD101 initialization and attribution](HO_YEUNG_LHD101_C3.md) · [Backbone comparison](HOYEUNG_BACKBONE_COMPARISON.md)
- [Packing guidance](PACKING_GUIDANCE.md) · [Rigid motion](RIGID_MOBILITY_MATHEMATICAL_CONTRACT.md)
- [Complete-scaffold preparation (中文, experimental)](COMPLETE_SCAFFOLD.zh-CN.md)
- [Decision rules and thresholds (中文)](DECISION_RULES.zh-CN.md) · [Source index (中文)](DECISION_RULES_CODE_INDEX.zh-CN.md)
- [Native RFD3 capabilities](RFD3_NATIVE_CAPABILITIES.md)

## Development and validation

[Contributing](../../CONTRIBUTING.md) · [Development status](../../DEVELOPMENT_STATUS.md) · [Architecture](assets/rfd3_mosaic_architecture.svg) · [Historical records](archive/README.md)
