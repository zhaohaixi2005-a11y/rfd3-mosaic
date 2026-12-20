# RFD3-Mosaic documentation

This directory contains the maintained, user-facing documentation for
RFD3-Mosaic.

## Start here

1. [Install RFD3-Mosaic](INSTALLATION.md).
2. Follow the [quick-start workflow](QUICKSTART.md).
3. Use the [complete workflow guide](WORKFLOW_GUIDE.md) to distinguish
   required fields, optional RFD3 conditioning and the three ordinary-user
   design patterns.
4. Consult the [command-line reference](USER_CLI.md) for complete command and
   configuration details.
5. For a supplied complete backbone prior, use the experimental
   [complete-scaffold preparation guide (中文)](COMPLETE_SCAFFOLD.zh-CN.md).

## Interface sampling

- [Compare the three C₃ sampling diagrams](../../README.md#how-mosaic-works)
- [Prepare random Cn poses from a contig](HOYEUNG_CONTIG_INPUT.md)
- [Prepare experimental Dn poses](EXPERIMENTAL_DIHEDRAL.md)
- [Choose full-copy or decoder-pruned inference](REPRESENTATIVE_MONOMER.md)
- [LHD101 initialization and source attribution](HO_YEUNG_LHD101_C3.md)
- [Compiler and runtime architecture](assets/rfd3_mosaic_architecture.svg)

## Scientific scope

- [Current project status](PROJECT_STATUS.md)
- [Capability boundary](../../DEVELOPMENT_STATUS.md)
- [Native RFdiffusion3 capability mapping](RFD3_NATIVE_CAPABILITIES.md)
- [Packing-guidance semantics](PACKING_GUIDANCE.md)
- [Decision rules, formulas and thresholds (中文)](DECISION_RULES.zh-CN.md)
- [Source coverage relative to upstream (中文)](DECISION_RULES_CODE_INDEX.zh-CN.md)
- [Rigid-mobility mathematical contract](RIGID_MOBILITY_MATHEMATICAL_CONTRACT.md)
- [Structure-metric provenance](STRUCTURE_METRIC_PROVENANCE.md)
- [Evidence for backbone-evaluation formulas](BACKBONE_EVALUATION_EVIDENCE.md)
- [Ho-Yeung backbone-comparison protocol](HOYEUNG_BACKBONE_COMPARISON.md)

The public guides describe portable software behavior and do not assume a
particular institution, filesystem, scheduler or GPU model. Hardware-specific
resource requirements are properties of individual designs and execution
profiles, not restrictions imposed by Mosaic.

Chronological plans, root-cause analyses and site-specific validation records
are maintained outside the public documentation tree. They are not part of
the user manual.

完整流程检查与本轮证据：[WORKFLOW_AUDIT.zh-CN.md](WORKFLOW_AUDIT.zh-CN.md)。
