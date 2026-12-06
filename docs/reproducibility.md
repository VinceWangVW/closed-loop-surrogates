# Reproduction

Run commands from the checkout root. The CPU and figures locks support macOS 14 or later on arm64 and Linux x86-64. The figures environment uses Python 3.13 and NumPy 2.5.3. The CPU analysis environment uses Python 3.12.14 and NumPy 2.5.4. The GPU lock is for Linux x86-64.

## Install

Install uv 0.13.13, then use a new virtual environment. The base figures lock includes the PDFium raster checker needed for L0. The dev locks add pytest, notebook execution, and source-verification tools.

```sh
uv python install 3.12.14 3.13.14
uv venv --python 3.12.14 .venv-analysis
uv pip sync --require-hashes --python .venv-analysis/bin/python env/analysis-macos-arm64.lock
uv pip install --require-hashes --python .venv-analysis/bin/python -r env/dev-analysis-macos-arm64.lock
uv venv --python 3.13.14 .venv-figures
uv pip sync --require-hashes --python .venv-figures/bin/python env/figures-macos-arm64.lock
uv pip install --require-hashes --python .venv-figures/bin/python -r env/dev-figures-macos-arm64.lock
```

The Linux CPU profile uses the official CPU wheel for torch 2.15.0 and the `linux-x86_64` locks. Original production ran with Python 3.12.3, torch 2.8.0+cu128, NumPy 2.3.2 and SciPy 1.16.1 on A100 80GB. Build the CUDA 12.8 userspace container with `docker build --platform linux/amd64 -f env/Dockerfile .`. No production GPU job is needed for L0, L1 or fixed-gain CPU checks.

To install all three profiles on an Ubuntu 24.04 x86-64 production host, use the system CPython 3.12.3 for the GPU profile:

```sh
/usr/bin/python3.12 -c 'import sys; assert sys.version_info[:3] == (3, 12, 3)'
uv python install 3.12.14 3.13.14
uv venv --python /usr/bin/python3.12 .venv-gpu
uv pip sync --require-hashes --python .venv-gpu/bin/python env/gpu-linux-x86_64.lock
uv venv --python 3.12.14 .venv-analysis
uv pip sync --require-hashes --python .venv-analysis/bin/python env/analysis-linux-x86_64.lock
uv venv --python 3.13.14 .venv-figures
uv pip sync --require-hashes --python .venv-figures/bin/python env/figures-linux-x86_64.lock
# For Linux tests and notebook execution
uv pip install --require-hashes --python .venv-analysis/bin/python -r env/dev-analysis-linux-x86_64.lock
uv pip install --require-hashes --python .venv-figures/bin/python -r env/dev-figures-linux-x86_64.lock
```

## Tests and notebook

Install the dev dependencies to run the test selections and the quick-tour notebook.

```sh
.venv-analysis/bin/python -B -m pytest -m 'not slow and not figures'
.venv-figures/bin/python -B -m pytest -m 'figures and not slow'
mkdir -p build
cp examples/quick_tour.ipynb build/quick_tour.ipynb
PATH="$PWD/.venv-analysis/bin:$PATH" jupyter execute --output quick_tour_executed build/quick_tour.ipynb
```

Open `build/quick_tour_executed.ipynb` to inspect the five sections and recorded outputs. The notebook uses a local CPU kernel and its checked-in sample.

## Commands

Set the standard CPU replay to one numerical thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

```sh
# CPU only, self-contained checkout
.venv-figures/bin/python -B reproduce/paper.py --out build/paper

# Local artifact archives
.venv-analysis/bin/python -B reproduce/download.py records models inputs full --from-directory /path/to/volumes

# Archived analysis
.venv-analysis/bin/python -B reproduce/analysis.py --cohort e10 --out build/analysis/e10
.venv-analysis/bin/python -B reproduce/analysis.py --cohort e10-mpc --out build/analysis/e10-mpc
.venv-analysis/bin/python -B reproduce/analysis.py --cohort e10x --records release_data/analysis --out build/analysis/e10x
.venv-analysis/bin/python -B reproduce/analysis.py --cohort e11 --records release_data/analysis --out build/analysis/e11

# Fixed gains, data and a compact smoke run
.venv-analysis/bin/python -B reproduce/evaluate.py --inputs release_data --records release_data --out build/l2-endpoints.json
.venv-analysis/bin/python -B reproduce/verify_data.py --inputs release_data --original release_data --out build/data-replay.json
.venv-analysis/bin/python -B -m pde_control.release.run --cohort e10 --platform P1 --tier LOG0 --seed-index 0 --backbone deeponet --inputs release_data --work-dir build/smoke --smoke
.venv-analysis/bin/python -B -m paper.export_p2_fields --artifact-root release_data --out build/P2.npz
.venv-analysis/bin/python -B theory/verify.py --out build/theory
```

Use one numerical thread for the standard CPU replay, or three for the dedicated E10 Linux lock. On macOS arm64, the E10 primary analysis has one interval endpoint that differs from the archived Linux value by 2 × 10⁻¹⁶ in the printed decimals (about 1.67 × 10⁻¹⁶ in binary64). E10 MPC, E10X and E11 match their archived files on macOS arm64. On Linux x86-64, both E10 routes reproduce all 52 files. [Analysis environments and platform differences](analysis_replay.md#linux-cpu-reference-for-e10) · [Linux E10 output hashes](verification/e10_linux_current_replay.json)

Log regeneration uses the recorded seeds. On macOS arm64, P1 matches the archive byte for byte. P2–P4 can differ in the final floating-point digits. On Linux x86-64, all four platforms can show floating-point differences. The largest observed absolute difference across both environments is below 2.5 × 10⁻¹³. The command reports numerical differences and returns exit status 2 if a held-out log seed or hash differs. Use `full` for the original arrays. The fixed-gain comparison checks numerical endpoints with relative and absolute tolerances of 10⁻¹⁰ and compares categorical labels exactly. [Log regeneration on Linux](verification/e11_linux_log_regeneration.json) · [Fixed-gain comparison](verification/l2_fixed_gain_24.json)

The full rerun executes the registered task plans locally. E10 and E11 used about 440.7 and 270.4 A100 80 GB GPU-hours, respectively. The E10 total includes about 51.2 GPU-hours for MPC. The E10X exploratory computation used about 21 GPU-hours. Full paired repricing took about 11 hours in the original parallel run. [Repricing commands](../theory/README.md#price-fixed-gains)
