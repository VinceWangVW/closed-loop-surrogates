# Local E10X measurement and redesign

Extract `inputs`, `records`, `models` and `full` into `release_data`. Put the ZIPs or their `.zip.manifest.csv` sidecars in `../artifacts`. The command checks input sizes, SHA256 hashes and the selected E10 unit's deployment seed and checkpoint bindings. Measurement uses the sealed LR and DPC gains, the D0 readout sealed after them, the training split and the frozen design bank. Identify the unit as, for example, `P1/deeponet/LOG2/00`. Use `--plan` to list and check the required inputs before numerical work.

```sh
.venv-analysis/bin/python -B reproduce/e10x.py measure --assets release_data --volumes ../artifacts \
  --unit P1/deeponet/LOG2/00 --plan
.venv-analysis/bin/python -B reproduce/e10x.py measure --assets release_data --volumes ../artifacts \
  --unit P1/deeponet/LOG2/00 --out build/e10x-p1
```

The second command writes `build/e10x-p1/readout.json` and prints its SHA256. Pass that SHA256 to redesign. LR uses the CPU environment. Eligible DPC uses the GPU environment with one visible A100. A design that the measurement marks ineligible writes the abstention without running an optimizer. The program stores the gain before computing or sealing its predicted cost ratio.

```sh
.venv-analysis/bin/python -B reproduce/e10x.py redesign --assets release_data --volumes ../artifacts \
  --unit P1/deeponet/LOG2/00 --out build/e10x-p1 --method LR \
  --measurement-sha256 MEASUREMENT_SHA256
CUDA_VISIBLE_DEVICES=0 .venv-gpu/bin/python -B reproduce/e10x.py redesign \
  --assets release_data --volumes ../artifacts --unit P1/deeponet/LOG2/00 \
  --out build/e10x-p1 --method DPC --device cuda --measurement-sha256 MEASUREMENT_SHA256
```

These commands measure and redesign one unit. The E10X L1 scoring command reads the sealed cohort-level measurement and evaluation. The schemas identify which inputs each command uses. The original E10X computation used about 21 A100 GPU-hours and 32 CPU-core-hours across measurement, redesign and evaluation.
