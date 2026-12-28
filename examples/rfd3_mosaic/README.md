# Mosaic examples

Start with [random Cn placements](hoyeung_contig_cn.yaml) for the bundled
C3 example. Use the commands below from the repository root. With an
installed wheel, the same commands work in a writable directory of your
choice.

```bash
rfd3-mosaic examples --copy random-cn --output start.yaml
rfd3-mosaic prepare-poses start.yaml --count 1 --seed 0 --output-dir ./c3-poses
rfd3-mosaic plan ./c3-poses/trial-0000/mosaic.yaml
```

This prepares and inspects one task on CPU. Keep the copied input and
task together. Use a new directory for each batch. The copy command resolves
the input path and sets an output location next to the copied YAML.

## Random starting poses

Use `prepare-poses` with these templates. The Cn examples use the default
initializer. The two experimental Dn examples require `--method experimental-dihedral`
and an explicit `--dihedral-height`. See the dihedral guide in the repository
before interpreting contacts between the two cyclic components.

| Copy ID | Input | Scope |
| --- | --- | --- |
| `random-cn` | [C3 with a two-fragment contig](hoyeung_contig_cn.yaml) | Cyclic, full-copy |
| `discontinuous-cn` | [C3 with two fixed ranges per side](discontinuous_contig_cn.yaml) | Cyclic, full-copy |
| `experimental-dn` | [D3 with explicit connections](experimental_dihedral_seed.yaml) | Dihedral, full-copy |
| `experimental-dn-decoder` | [D3 with decoder pruning](experimental_dihedral_decoder_drag.yaml) | Dihedral, pruned decoder |

## Direct tasks

Copy an example and inspect its plan before running it. A direct task uses
the placement settings in its YAML. For a batch of independent starts, use
the table above.

```bash
rfd3-mosaic examples --copy supplied-interface --output design.yaml
rfd3-mosaic plan design.yaml
```

| Copy ID | Input | Purpose |
| --- | --- | --- |
| `default-c3-drag` | [Padded BF16 with early-stop drag](default_c3_drag.yaml) | Use the selected C3 drag protocol |
| `supplied-interface` | [Full-copy](simple_interface_seed.yaml) | Preserve a supplied interface |
| `supplied-interface-decoder` | [Decoder pruning](simple_interface_seed_decoder_cached.yaml) | Use the same interface with the pruned decoder |
| `central-motif` | [Central motif](simple_central_motif.yaml) | Preserve a motif with terminal extensions |
| `supplied-interface-oligomer` | [Independent partners](supplied_interface_higher_oligomer.yaml) | Keep two partners separate with fixed backbone coordinates and masked sequence |

## Additional references

The following files illustrate specific options. Open them directly from
the checkout. Relative input and output paths resolve from the YAML directory.

- [Cylindrical constraints](public_c3_cylindrical_design.yaml)
- [Packing preferences](public_packing_preferences.yaml)
- [Three-component graph](public_three_component_graph.yaml)
- [Explicit decoder settings](representative_monomer_c3.yaml)

All examples use the local profile. GPU execution requires a compatible
environment and model checkpoint. The repository README links to installation,
batch processing and troubleshooting.
