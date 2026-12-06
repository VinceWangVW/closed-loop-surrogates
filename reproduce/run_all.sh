#!/usr/bin/env bash
# Execute the immutable A100 task plan and then the local CPU replay.
set -euo pipefail

run_production=true
if [ "${1-}" = "--analysis-only" ]; then
    run_production=false
    shift
fi
if [ "$#" -lt 3 ]; then
    echo "usage: reproduce/run_all.sh [--analysis-only] INPUTS_ROOT RECORDS_ANALYSIS_ROOT WORK_ROOT [GPU_INDEX ...]" >&2
    exit 2
fi

inputs="$(cd "$1" && pwd -P)"
records="$(cd "$2" && pwd -P)"
mkdir -p "$3"
work="$(cd "$3" && pwd -P)"
shift 3
if [ "$#" -eq 0 ]; then
    set -- 0
fi

repository="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
cd "$repository"
gpu_python="${RELEASE_GPU_PYTHON:-.venv-gpu/bin/python}"
analysis_python="${RELEASE_ANALYSIS_PYTHON:-.venv-analysis/bin/python}"
figures_python="${RELEASE_FIGURES_PYTHON:-.venv-figures/bin/python}"
interpreters=("$analysis_python" "$figures_python")
if "$run_production"; then
    interpreters+=("$gpu_python")
fi
for interpreter in "${interpreters[@]}"; do
    if ! command -v "$interpreter" > /dev/null; then
        echo "Missing reproduction interpreter: $interpreter" >&2
        exit 2
    fi
done
manifest="$repository/configs/frozen/science_inputs.json"

if "$run_production"; then
    "$gpu_python" -B -m pde_control.release.run --cohort e10 --all \
        --inputs "$inputs" --work-dir "$work/e10" --manifest "$manifest" --devices "$@"
    "$gpu_python" -B -m pde_control.release.run --cohort e11 --all \
        --inputs "$inputs" --work-dir "$work/e11" --manifest "$manifest" --devices "$@"
fi

replay="$(mktemp -d "$work/replay.XXXXXX")"
printf 'Replay output directory: %s\n' "$replay"

"$analysis_python" -B reproduce/analysis.py --cohort e10 \
    --local-input "$work/e10/runs/e10/production/analysis/primary/inputs" \
    --local-manifest "$manifest" --out "$replay/analysis/e10"
"$analysis_python" -B reproduce/analysis.py --cohort e10-mpc \
    --local-input "$work/e10/runs/e10/production/analysis/mpc/inputs" \
    --local-manifest "$manifest" --out "$replay/analysis/e10-mpc"
"$analysis_python" -B reproduce/analysis.py --cohort e11 --local-manifest "$manifest" \
    --local-input "$work/e11/runs/e11/oned/production/terminal_index.json" --out "$replay/analysis/e11"

# E10X is the frozen exploratory analysis. Preserve its original issued inputs.
"$analysis_python" -B reproduce/analysis.py --cohort e10x \
    --records "$records" --out "$replay/analysis/e10x"
"$figures_python" -B reproduce/paper.py --analysis-root "$replay/analysis" --allow-fresh-differences --out "$replay/paper"
