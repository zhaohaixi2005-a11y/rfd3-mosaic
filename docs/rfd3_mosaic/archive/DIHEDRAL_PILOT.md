# Dihedral pilot timing notes

These observations cover two historical inputs. For current scope, see
the [dihedral guide](../EXPERIMENTAL_DIHEDRAL.md).

## Multi-chain neighbour-search optimization

The experimental branch batches inter-chain nearest-neighbour selection in
256-query blocks instead of looping over every atom. Candidate masks, key
budgets and padding are retained; ambiguous distance ties use the original
compact candidate selection. This affects the existing more-than-three-chain
branch (including C4+), not the C3 route.

Nine CPU/CUDA tests passed. A D2 trajectory verified exact neighbour indices
on all 147 calls. Same-A40 FP32 trials reduced engine time from 115.9 to 35.5 s
for D2 p0000 and from 157.8 to 52.5 s for D3 p0004. Both old and new Mosaic
outputs passed the basic backbone checks. These are two previously passing
inputs, not a quality-distribution benchmark. Their output coordinates were
not identical (whole-assembly CA RMSD without alignment 2.30 and 1.49 A);
the cause of that variation has not been isolated.

This runtime optimization does not add an inter-component binding interface.
It does not resolve the connectivity limit described above.
