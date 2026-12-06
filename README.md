# On the Reliability of Neural Surrogates for Control: From Closed-Loop Data

[![Data](https://img.shields.io/badge/data-Zenodo-1682d4.svg)](https://doi.org/10.5281/zenodo.24892326)
[![CPU reproduction](https://github.com/VinceWangVW/closed-loop-surrogates/actions/workflows/ci.yml/badge.svg)](https://github.com/VinceWangVW/closed-loop-surrogates/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)

This repository holds the code, data, preregistrations and sealed predictions for the paper. On an Apple silicon CPU, the paper's figures and tables can be rebuilt from the bundled results and its quoted numbers checked in under a minute.

<p align="center"><img src="docs/assets/figure-1.png" width="100%" alt="Closed-loop logs, a surrogate trained on them, and the debiased surrogate"></p>

## The problem

Neural surrogates for control are usually trained on solver data generated with richly exciting inputs. Real systems often provide only the closed-loop logs of a conservative incumbent controller. These logs carry little excitation and stay within safety limits.

A surrogate trained on such logs can predict the logged trajectories accurately. It can still misrepresent how the system responds to the different actions a new controller takes (panel b above). A controller that looks better on the surrogate may then bring no improvement once deployed. It may even do worse than the incumbent, up to destabilizing the closed loop.

We ask three questions, using 1,440 surrogates on four one-dimensional PDEs:

1. Why do surrogates trained on closed-loop logs fail?
2. Can we tell before deployment whether a new controller will be harmful or near-optimal?
3. Can the failure be mitigated?

## Findings

**1. The surrogate's action response at the controller's query points is wrong, and open-loop error does not register it.** On weakly excited logs, median response agreement at the query points is far from its correct value of 1, while held-out one-step error barely changes with excitation (a, b below). Replacing only the surrogate's action response with the true one makes DPC near-optimal in 54 of 64 designs. Replacing the rest of the surrogate cuts held-out error about eightfold, yet makes only 1 of 64 near-optimal (c, d).

<p align="center"><img src="docs/assets/figure-2.png" width="100%" alt="Mechanism experiments"></p>

**2. Debiasing the response from the logs predicts failure before deployment.** We estimate the response from the residual actions in the logs and attach it to the frozen surrogate. A new controller is admitted only if its predicted cost on this debiased surrogate is below the incumbent's (ρ < 1). In a preregistered test on fresh seeds, this gate admits 1 of 179 harmful LR designs and 2 of 215 harmful DPC designs. At the same number of deployments, ten common pre-deployment checks admit 32 to 107 and 31 to 134. The debiased response also predicts near-optimal DPC on three of the four PDEs.

<p align="center"><img src="docs/assets/figure-3.png" width="100%" alt="Pre-deployment predictions"></p>

**3. Redesigning on the debiased surrogate repairs the failure without retraining.** On excited logs, the deployment rule replaces the incumbent for 89% of the surrogates. It is harmful in 1 of 240 data clusters (one-sided upper bound 1.96%) and attains 84% of the attainable improvement.

<p align="center"><img src="docs/assets/figure-4.png" width="100%" alt="Redesign and deployment rules"></p>

**Theory.** We derive an exact decomposition of the surrogate's error in judging a new controller against the incumbent. It explains these results. Its prediction that harmful designs are response-dominated was sealed before any fresh-seed outcome was computed, and it held for 351 of 356 harmful DPC designs.

## Setup

| | |
| --- | --- |
| PDEs | P1 linear reaction–diffusion, P2 cubic reaction–diffusion, P3 viscous Burgers, P4 Kuramoto–Sivashinsky |
| Logs | Six tiers of 10⁴ transitions under the incumbent: routine (σ = 0), three levels of Gaussian dithering, and two tiers of 10-step excited episodes |
| Surrogates | DeepONet, FNO, U-Net |
| Controllers | LR (linear regulator from a linear fit to the surrogate), DPC, and MPC (FNO, P2–P4) |
| Outcomes on the true system | Harmful if J > 1.01 J_old or the closed loop diverges; near-optimal if J ≤ 1.064 J_ref |
| Cohorts | Primary (preregistered): 576 surrogates in 192 data clusters. Fresh-seed: 864 surrogates in 288 clusters |

Code names:

| Paper | Code |
| --- | --- |
| Primary cohort | `e10` |
| Exploratory analysis of the primary cohort (proposed ρ, κ, the abstention rule and the deployment rule) | `e10x` |
| Fresh-seed cohort | `e11` |

## Installation

Hash-locked environments are provided for Linux x86-64 and macOS arm64. Install [uv](https://docs.astral.sh/uv/) 0.13.13, set `PLATFORM` to `linux-x86_64` or `macos-arm64`, and run:

```sh
git clone https://github.com/VinceWangVW/closed-loop-surrogates.git
cd closed-loop-surrogates
PLATFORM=linux-x86_64   # or macos-arm64
uv python install 3.12.14 3.13.14
uv venv --python 3.12.14 .venv-analysis
uv pip sync --require-hashes --python .venv-analysis/bin/python env/analysis-$PLATFORM.lock
uv venv --python 3.13.14 .venv-figures
uv pip sync --require-hashes --python .venv-figures/bin/python env/figures-$PLATFORM.lock
```

There are two environments because the paper's figures were rendered with Python 3.13, while the analyses ran on Python 3.12.

The GPU training and controller design workloads used Python 3.12.3, PyTorch 2.8.0+cu128 and CUDA 12.8 on A100 GPUs. That environment is in `env/gpu-linux-x86_64.lock`, and a matching `env/Dockerfile` is provided. See [installation details](docs/reproducibility.md#install).

## Quick start

Rebuild the paper's figures, tables and quoted numbers from the result tables in `results/`. This needs no artifact download:

```sh
.venv-figures/bin/python -B reproduce/paper.py --out build/paper
```

The command writes the 9 figures, 7 tables (CSV and LaTeX) and a LaTeX number file to `build/paper`. It then checks three things:

- the figures are pixel-identical to those in the paper;
- the tables are byte-identical to the archived versions;
- the [consistency report](paper/consistency.md) covers 442 quoted numbers and settings. It records 441 matches and one external reference.

**Quick tour.** A notebook walks through one fresh-seed P1 data cluster (bundled, 13.5 MB) in a few seconds on an Apple silicon CPU:

- the surrogate's held-out one-step error is 2.8%, but its response agreement is −0.02 (correct is 1);
- the natural DPC designed on it costs 4.0 times as much as the incumbent on the true system;
- the debiased surrogate predicts a cost ratio of 13.6, so the gate rejects that DPC;
- the corrected LR that the rule deploys comes within 0.004% of the reference.

```sh
uv pip install --require-hashes --python .venv-analysis/bin/python -r env/dev-analysis-$PLATFORM.lock
mkdir -p build && cp examples/quick_tour.ipynb build/
PATH="$PWD/.venv-analysis/bin:$PATH" jupyter execute --output quick_tour_executed build/quick_tour.ipynb
```

## Reproducing the paper

Results can be reproduced at four levels, each starting further back. The CPU times for L0, L1 and the L2 examples are approximate on Apple silicon, with one numerical thread per worker.

| Level | Starts from | Entry point | Data to download | Time |
| --- | --- | --- | --- | --- |
| L0 | Result tables in `results/` | `reproduce/paper.py` | None | Under 1 min |
| L1 | Per-unit records | `reproduce/analysis.py` | None for `e10` and `e10-mpc`; `records` for `e10x` and `e11` | About 1 s to 1 min per cohort |
| L2 | Saved models and gains | `reproduce/evaluate.py`, `reproduce/reprice.py` | `records` and `inputs`; also `models` for repricing | 30 s to 7 min. The original full repricing took about 11 h with up to 8 workers. |
| L3 | Frozen inputs and per-unit seeds | `reproduce/run_all.sh` | `inputs`, `records` | About 711 A100 GPU-hours |

L1 reruns the preregistered and exploratory analyses. Prepare the `records` group for `e10x` and `e11` as described in [Data and models](#data-and-models). Outputs are compared byte for byte with the archived ones (see [numerical reproducibility](#numerical-reproducibility)).

```sh
.venv-analysis/bin/python -B reproduce/analysis.py --cohort e10     --out build/analysis/e10
.venv-analysis/bin/python -B reproduce/analysis.py --cohort e10-mpc --out build/analysis/e10-mpc
.venv-analysis/bin/python -B reproduce/analysis.py --cohort e10x --records release_data/analysis --out build/analysis/e10x
.venv-analysis/bin/python -B reproduce/analysis.py --cohort e11  --records release_data/analysis --out build/analysis/e11
```

To redraw the paper from your own L1 run, pass `--analysis-root build/analysis` to `reproduce/paper.py`. If your outputs differ from the archived ones, also add `--allow-fresh-differences`.

L2 re-evaluates saved controllers on the true PDEs. The theory checks need no artifact download:

```sh
# 24 fixed LR/DPC gains across P1–P4, re-evaluated on the frozen initial-state bank
.venv-analysis/bin/python -B reproduce/evaluate.py --inputs release_data --records release_data --out build/l2-endpoints.json
# Paired repricing behind Figure 8: a 10-row audit on 4 workers, or --all for all 2,868 rows
.venv-analysis/bin/python -B reproduce/reprice.py --audit --workers 4 --out build/reprice-audit
# Decomposition identity, exact counterexample, sealed-prediction scores and the P1 log certificate
.venv-analysis/bin/python -B theory/verify.py --out build/theory
```

Each figure and table can also be built on its own:

| Paper item | Script | Inputs |
| --- | --- | --- |
| Figure 1 | `paper/figures/make_overview.py` | Illustration |
| Figures 2 and 6 | `paper/figures/make_mechanism.py` | Primary-cohort interventions and claim status, fresh-seed measures |
| Figures 3 and 7 | `paper/figures/make_prediction.py` | Fresh-seed units, measures, matched comparisons, κ accuracy |
| Figure 4 | `paper/figures/make_mitigation.py` | Fresh-seed paired redesigns and deployment rules |
| Figure 5 | `paper/figures/make_pde.py` | Bundled P2 fields. Re-export with `.venv-analysis/bin/python -B -m paper.export_p2_fields --artifact-root release_data` (needs `records`, `inputs` and `full`). See [platform differences](paper/README.md#re-export-the-fixed-p2-sample). |
| Figures 8 and 9 | `paper/figures/make_theory.py` | Fresh-seed paired prices (Figure 9 is a schematic) |
| Tables 1–7 | `python -m paper.tables` | Cohort and platform sources, analysis outputs, sealed scores |
| Numbers in the text | `python -m paper.numbers` | Each value records its source file |

Run the scripts with `.venv-figures/bin/python -B` from the repository root. See [paper/README.md](paper/README.md) for details.

## Data and models

The larger artifacts are on [Zenodo](https://doi.org/10.5281/zenodo.24892326) as four groups of ZIP volumes. [`configs/artifacts/manifest.json`](configs/artifacts/manifest.json) pins each volume's SHA256 and the digest of its per-file checksum list.

| Group | Contents | Download | Unpacked |
| --- | --- | ---: | ---: |
| `records` | Per-unit records of both cohorts and the portable analysis inputs | 0.53 GB | 2.7 GB |
| `models` | Deployed surrogates, designed gains, response estimates, initial-state banks and true references | 4.4 GB | 4.7 GB |
| `inputs` | Frozen platforms, incumbents, recipes and thresholds | 1.4 MB | 1.8 MB |
| `full` | Original training, validation and logged trajectories, and the four extra ensemble members per surrogate | 27.0 GB | 27.0 GB |

```sh
.venv-analysis/bin/python -B reproduce/download.py records inputs
```

This downloads the named groups, verifies every volume and member, and unpacks them into `release_data/`. Add `models` to the group list for repricing. Which groups each entry point needs is listed in [docs/data.md](docs/data.md#smallest-download-by-entry).

## Running from scratch

`reproduce/run_all.sh` runs the full pipeline on local GPUs, then the analyses and L0. It needs the GPU environment from the [installation details](docs/reproducibility.md#install). The pipeline covers data generation, training, controller design, the readouts, redesign and true evaluation. It replays the registered task plans: 5,603 tasks for the primary cohort and 9,792 for the fresh-seed cohort. Every unit uses the seed it was originally run with ([`configs/seeds/`](configs/seeds)).

```sh
reproduce/run_all.sh release_data release_data/analysis build/rerun 0 1 2 3
```

The original runs took 440.7 A100-80GB GPU-hours for the primary cohort (51.2 of them for MPC) and 270.4 for the fresh-seed cohort. The original exploratory runs took 21.0 GPU-hours.

For a quick check that the pipeline runs, the following finishes one shortened P1 unit in a few seconds on an Apple silicon CPU. It needs the `inputs` group.

```sh
.venv-analysis/bin/python -B -m pde_control.release.run --cohort e10 --platform P1 --tier LOG0 \
  --seed-index 0 --backbone deeponet --inputs release_data --work-dir build/smoke --smoke
```

This release did not repeat the full GPU run. Instead, the from-scratch path was checked by regenerating data, running shortened pipelines and re-evaluating saved controllers. See [docs/local_science.md](docs/local_science.md) and [docs/pipeline.md](docs/pipeline.md).

## Numerical reproducibility

- **L0:** figures are pixel-identical and tables byte-identical to the archived versions.
- **L1:** the primary-cohort analysis was originally run on Linux x86-64 and the fresh-seed analysis on macOS arm64. Each reproduces byte for byte on its original platform; `e10-mpc` and `e10x` do so on both. On the other platform, a few confidence bounds and p-values differ in their last printed digits (at most 2 × 10⁻¹⁶), and the verifier exits with status 1. All counts and decisions agree. See [docs/analysis_replay.md](docs/analysis_replay.md).
- **Logs:** logs regenerated from the recorded seeds agree with the originals to within 2.5 × 10⁻¹³. On P1 under macOS arm64 they are byte-identical. The `full` group contains the original logs, and every check that needs exact inputs uses them.
- **L2:** saved gains re-evaluate to within 10⁻¹⁰ of the archived true costs. The repricing audit matches exactly on macOS arm64, where it was originally run. In Linux x86-64 user space under Rosetta, the surrogate-side terms of two of the ten rows (corrected DPC on P2) differ beyond tolerance. Their true costs agree and W2 classifications are unchanged ([details](theory/README.md#price-fixed-gains)).

Use one numerical thread for CPU replay. The [original E10 Linux environment](docs/analysis_replay.md#linux-cpu-reference-for-e10) uses three. See [docs/reproducibility.md](docs/reproducibility.md) for thread settings.

## Preregistration and sealed predictions

[`preregistration/`](preregistration) holds both cohorts' protocols, machine-readable registrations and frozen manifests. The protocol texts are public excerpts of the original preregistrations, which were written in Chinese, with operational logistics removed. [`source_commitments.json`](preregistration/source_commitments.json) records the hashes of the originals. The sealed theory predictions and their hash lock are in [`theory/data/`](theory/data), and `theory/verify.py` scores them.

## Repository layout

```
pde_control/      PDE platforms, surrogates, controllers, readouts and analyses
                  (original module names kept; pde_control/release/ is the local runner)
reproduce/        entry points for L0–L3, downloads and data checks
paper/            figure, table and number builders; consistency check against the paper
results/          result tables behind every figure and table, with SHA256 manifest
theory/           decomposition, counterexample, learning and certificate checks; repricing
configs/          platform, recipe, controller and readout settings; seeds; artifact index
preregistration/  protocols, registrations and frozen manifests of both cohorts
examples/         quick-tour notebook and its bundled P1 cluster
tools/            seed export and run-schedule utilities
env/              hash-locked environments and Dockerfile
tests/            pytest suite run by CI
docs/             pipeline, data format, reproduction and configuration notes
```

## Tests

```sh
uv pip install --require-hashes --python .venv-analysis/bin/python -r env/dev-analysis-$PLATFORM.lock
uv pip install --require-hashes --python .venv-figures/bin/python -r env/dev-figures-$PLATFORM.lock
.venv-analysis/bin/python -B -m pytest -m 'not slow and not figures'
.venv-figures/bin/python -B -m pytest -m 'figures and not slow'
```

CI runs both test selections and L0 on every push, plus a strict Linux replay of the primary-cohort analysis.

## Citation

```bibtex
@misc{Wang2026reliability,
  title   = {On the Reliability of Neural Surrogates for Control: From Closed-Loop Data},
  author  = {Wenshuo Wang},
  year    = {2026}
}
```

## License

Code: [MIT](LICENSE). Data, model weights, results and figures: [CC BY 4.0](LICENSE-DATA). Third-party notices: [docs/third_party.md](docs/third_party.md).
