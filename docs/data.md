# Data and artifact volumes

## Volume layout

Version 1 of the artifact set uses standard ZIP volumes. The [artifact index](../configs/artifacts/manifest.json) pins each volume's byte size, SHA256 and member-manifest digest. Each ZIP contains a `MANIFEST.csv` and has an external copy of the same manifest. The manifest lists each relative path, unpacked size and SHA256, including the artifact license notice. The volumes include the original observations and weight parameters. JSON records may use anonymized identifiers and hashes of the distributed files. Within each event graph, event times are encoded as ordinal positions. Tied events share an ordinal.

| Group | Contents | Required for |
| --- | --- | --- |
| `records` | E10/E11 unit JSON and phase records, E10X and E11 portable analysis inputs under `analysis/`, and scoring records | E10X/E11 L1, fixed-policy L2 endpoints and L2 repricing |
| `models` | Deployment member 0, fixed gains and related identification records, and the frozen evaluation inputs including initial-state banks and true references | Model inspection and L2 paired repricing |
| `inputs` | Frozen admissions, incumbent policies, banks, recipes, thresholds and E4/E5 inputs used by the runner | L2 and L3 |
| `full` | Original train, validation and logged trajectories and the four additional ensemble members | Direct data verification, P2 fields export, ensemble studies |

| Group | ZIPs | Manifest members | ZIP bytes | Unpacked bytes |
| --- | ---: | ---: | ---: | ---: |
| records | 2 | 24,270 | 528,834,699 | 2,737,034,089 |
| models | 3 | 10,009 | 4,359,933,706 | 4,691,537,444 |
| inputs | 1 | 51 | 1,401,844 | 1,767,051 |
| full | 16 | 7,696 | 27,010,203,087 | 27,008,439,744 |

Member counts include the license notice in each volume. The downloader reuses matching files when the records and models groups share an artifact. The inputs group contains the 50 scientific files required by the one-dimensional loaders. The frozen E4/E5 objects include hashes for the distributed files and their source inputs.

The checkout contains the result tables, a P1 example log cluster and three deployment weights. The registered LR/DPC evaluation uses a fixed bank and saved gains. Repricing also loads the deployed member and its stored correction. The runner reads frozen E4/E5 matrices and numerical inputs.

## Smallest download by entry

| Entry | Artifact groups |
| --- | --- |
| Checkout-only L0, E10/E10 MPC analysis, `theory/verify.py` and quick tour | Checkout files |
| E10X/E11 archived analysis | `records` |
| Fixed-gain LR/DPC endpoints | `records inputs` |
| Fixed-gain paired repricing | `records models inputs` |
| Generate logs and compare with archived SHA256 digests | `records inputs` |
| Compare logged arrays with archived arrays, or export the P2 field data | `records inputs full` |
| Rebuild the raw-log certificate | `full` and the checkout certificates |
| Execute E10/E11 from scratch through L0, with frozen E10X readouts | `inputs records` |

## Local use

```sh
python3 -B reproduce/download.py records models inputs full --from-directory /path/to/volumes --output release_data
```

The downloader checks each volume and member manifest before checking and extracting individual files. It reuses files that already match. Use `--from-directory` to extract local volumes offline.

Each analysis route reads its own inputs under `analysis/`. The scientific loaders read the `runs/` hierarchy. Unit JSONs include the unit and cluster identities, deployed surrogate family, data tier, `sigma`, readout values and validity, gain events, and protected and unprotected endpoints. Treat seeds as exact unsigned 64-bit integers. NPZ files use `q` for states, `a` for actions, `y` for next states and `y_clean` for the clean simulation output. Load the PyTorch state dictionary and architecture metadata with `pde_control.e10.models.load_model`, which uses weights-only loading. Raw phase and endpoint records are JSON files. Aggregate tables are in `results/`.

The project artifacts use [CC BY 4.0](../LICENSE-DATA). The implementation code uses the [MIT license](../LICENSE).
