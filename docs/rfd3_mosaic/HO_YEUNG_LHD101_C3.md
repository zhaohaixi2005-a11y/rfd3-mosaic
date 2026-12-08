# Ho-Yeung LHD101 C3 initializer

This branch ports the starting-layout algorithm from the [public Ho-Yeung
interface-seed source](https://github.com/Khmelinskaia-Lab/RFdiffusion_interfaceseed/blob/e429babbd32ba64394eb1039a3ff952c0f0560c9/rfdiffusion/inference/model_runners.py#L311-L445).
The BSD notice is in [HO_YEUNG_INITIALIZER_BSD_NOTICE.txt](HO_YEUNG_INITIALIZER_BSD_NOTICE.txt).
It is scoped to the published LHD101 C3 interface and two exact input-file
encodings. The public source revision is not the historical `1479db7` variant.

```sh
rfd3-mosaic prepare-poses examples/rfd3_mosaic/simple_interface_seed.yaml --output-dir ./lhd101-poses --count 1000 --seed 0
rfd3-mosaic run ./lhd101-poses/trial-0000/mosaic.yaml
```

Run the other emitted YAMLs the same way on this public base. Each design gets
one fresh draw: integer Euler angles, an x translation, one of two C3 neighbors,
and one integer linker length reused across its three copies. No candidate pool,
rank, top-k, deduplication or failed-attempt replacement is used. The ledger
preserves individual draw IDs and failures. Pose RNG is independent of Mosaic's
diffusion RNG. This is an initialization change, not a replacement of the
RFdiffusion3 diffusion process or output gates. It does not promise conformational
quality, successful generation, or parity with the original RFdiffusion model.

The laboratory branch defaults to `--method hoyeung --count 1000`.
Preparation writes 1000 independent pose tasks and a ledger; it does not launch
1000 GPU jobs. Explicit smaller counts are supported for smoke checks. Counts up
to 4096 are supported. This is 1000 unranked draws, not a best-of-1000 shortlist.

For other structures/symmetries, select the retained generic geometry method:

```sh
rfd3-mosaic prepare-poses design.yaml --method geometry --output-dir ./poses --candidates 1000 --count 4
```

The generic method requires an explicitly variable pose distribution. Its default
candidate budget is now 1000. Unsupported Ho-Yeung inputs fail explicitly; there
is no silent fallback to a different initializer. Neither method runs diffusion.

Mosaic defaults and the supplied public examples now use `timesteps: 50`.
An explicit timestep count in an existing design is preserved during pose
preparation; set it to 50 when using a previously saved 200-step configuration.

An opt-in [representative-monomer backend](REPRESENTATIVE_MONOMER.md) now computes
denoising queries and output heads for one monomer while retaining neighbour
context. It is experimental; trained-model quality and GPU speed are unvalidated.
