# Replay the archived analysis

The output verifier compares each scientific table and report with the size and SHA256 in the [analysis manifest](../results/replay_inputs/manifest.json). The checkout includes the E10 primary and MPC intake tables, so both commands run without downloaded records.

## Linux CPU reference for E10

The strict E10 Linux x86-64 environment uses CPython 3.12.3, NumPy 2.3.2, SciPy 1.16.1 and three numerical threads. For the standalone CPU lock, use Ubuntu 24.04's CPython 3.12.3 or supply the path of another exact 3.12.3 executable.

```sh
/usr/bin/python3.12 -c 'import sys; assert sys.version_info[:3] == (3, 12, 3)'
uv venv --python /usr/bin/python3.12 .venv-e10-cpu
uv pip sync --require-hashes --python .venv-e10-cpu/bin/python env/e10-analysis-linux.lock
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
.venv-e10-cpu/bin/python -B reproduce/analysis.py --cohort e10 --out build/analysis/e10
.venv-e10-cpu/bin/python -B reproduce/analysis.py --cohort e10-mpc --out build/analysis/e10-mpc
```

The standard and strict Linux x86-64 environments reproduce all 26 files in each of the E10 and E10 MPC routes byte for byte. On an Apple silicon CPU with one numerical thread, E10 takes about 40 seconds and E10 MPC takes about 1 second. All 26 MPC files match. In E10, the one-sided `upper_95` for C2.3 U-Net transfer across P2–P4 is `0.27928408000954` on macOS and `0.2792840800095402` in the archive. The other fields, claim decisions and row order agree. A byte mismatch returns exit status 1 and leaves the generated files and comparison report in the output directory. [Linux archive comparison](verification/linux_archive_alignment.json) · [Linux output hashes](verification/e10_linux_current_replay.json) · [E10 input hashes](verification/e10_linux_candidate_binding.json) · [macOS analysis results](verification/analysis_theory.json)

## E10X and E11

Install the analysis environment before running these commands. Extract the records volume using the path structure in [the data guide](data.md). Set `--records` to the shared extraction's `release_data/analysis` directory.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv-analysis/bin/python -B reproduce/analysis.py --cohort e10x --records release_data/analysis --out build/analysis/e10x
.venv-analysis/bin/python -B reproduce/analysis.py --cohort e11 --records release_data/analysis --out build/analysis/e11
```

On an Apple silicon CPU with one numerical thread, E10X takes about 3 seconds and E11 takes about 1 minute, excluding setup and extraction. E10X checks both sealed steps, then scores the second against the first step's output from the same run. Its 12 scientific outputs match the archive on macOS arm64 and Linux x86-64. E11 reads 864 pinned unit records and checks their sealed event order. Its 24 scientific outputs match the archive on macOS arm64.

With the standard Linux x86-64 analysis lock, E11 matches 19 of 24 files and returns exit status 1. The other five files differ in upper confidence bounds and one-sided sign-test p-values by at most 2 × 10⁻¹⁶ in the printed decimals. Counts and decision labels agree. Rendering the paper from the Linux E11 outputs changes six unrounded entries in `numbers.json`. All seven tables, the LaTeX numbers and the 442 manuscript check rows match the archive byte for byte. Use the macOS arm64 lock for an exact E11 output comparison. [Linux E11 output comparison](verification/e11_linux_l1_replay.json)

For a new L3 run, pass its generated E10 analysis input directory or E11 terminal index with `--local-input`. This verifies the local science input manifest and runs the same analysis on the new records. Its result describes the new run.

The replay records use unified event labels and encode event time as ordinal position within each event graph. Tied events share an ordinal. The original sealed specification is identified by digest. [CPU analysis and theory comparisons](verification/reproduction_checks.json)
