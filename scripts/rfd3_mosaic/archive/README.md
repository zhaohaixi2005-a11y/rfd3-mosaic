# Historical campaign scripts

These files previously lived one directory higher in `scripts/rfd3_mosaic/`.
They record earlier studies and may require historical environments, external
repositories or a particular scheduler. For current inputs, use the
[example index](../../../examples/rfd3_mosaic/README.md).

| Purpose | Files |
| --- | --- |
| Original RFdiffusion baseline | `submit_hoyeung_lhd101_1000.sh` and `hoyeung_lhd101_1000_array.sbatch` |
| Pose diversity studies | `lhd101_c3_pose_qd.sh` and `lhd101_cn_pose_qd.sh` |
| Screening extracted structures | `screen_extracted_cn_structures.sh` |
| Cross-device and patch studies | `submit_c3_packing_gpu_matrix.sh` and `submit_c3_patch_capture_canaries.sh` |

For exact reproduction, use the revision recorded with the original campaign.
Existing external references to these scripts need the `archive/` path segment.
