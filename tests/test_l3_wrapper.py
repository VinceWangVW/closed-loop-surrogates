"""The L3 controller can restart local analysis after an interrupted replay."""

import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_replay_recovery_uses_a_new_output_and_skips_gpu(tmp_path):
    script = r"""#!/bin/bash
set -euo pipefail
role="$(basename "$0")"
cohort=paper
output=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --cohort) cohort="$2"; shift ;;
        --out) output="$2"; shift ;;
    esac
    shift
done
printf '%s\t%s\t%s\n' "$role" "$cohort" "$output" >> "$TRACE"
if [ "$role" = "analysis" ] && [ "$cohort" = "e10-mpc" ] && [ "$STOP_AT_MPC" = "1" ]; then
    exit 42
fi
if [ -n "$output" ]; then
    mkdir -p "$(dirname "$output")"
    mkdir "$output"
fi
"""
    programs = {}
    for role in ("gpu", "analysis", "figures"):
        program = tmp_path / role
        program.write_text(script)
        program.chmod(0o755)
        programs[f"RELEASE_{role.upper()}_PYTHON"] = str(program)
    trace = tmp_path / "trace"
    inputs = tmp_path / "inputs"
    records = tmp_path / "records"
    run = tmp_path / "run"
    inputs.mkdir()
    records.mkdir()
    command = ["bash", str(ROOT / "reproduce" / "run_all.sh")]
    paths = [str(inputs), str(records), str(run)]
    env = {**os.environ, **programs, "TRACE": str(trace), "STOP_AT_MPC": "1"}

    first = subprocess.run(command + paths, env=env, check=False, capture_output=True)
    assert first.returncode == 42
    first_replay, = run.glob("replay.*")
    assert (first_replay / "analysis" / "e10").is_dir()
    assert not (first_replay / "paper").exists()

    trace.write_text("")
    env.update(STOP_AT_MPC="0", RELEASE_GPU_PYTHON=str(tmp_path / "missing-gpu"))
    subprocess.run(command + ["--analysis-only", *paths], env=env, check=True, capture_output=True)
    second_replay, = set(run.glob("replay.*")) - {first_replay}
    assert (second_replay / "paper").is_dir()
    assert (first_replay / "analysis" / "e10").is_dir()
    assert [line.split("\t")[:2] for line in trace.read_text().splitlines()] == [
        ["analysis", "e10"], ["analysis", "e10-mpc"], ["analysis", "e11"],
        ["analysis", "e10x"], ["figures", "paper"],
    ]
