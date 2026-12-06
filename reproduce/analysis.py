"""Regenerate the four paper analysis routes and verify their scientific output bytes."""

from argparse import ArgumentParser, Namespace
from contextlib import chdir
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pde_control.release.replay import (
    REPLAY_INPUTS, check_file, cohort_spec, e10_inputs, e11_inputs, file_pin, local_e10_inputs, verify_outputs,
)


def e10(cohort, output, local=None, manifest=None):
    from pde_control.e10.analysis.report import run

    route = "mpc" if cohort == "e10-mpc" else "primary"
    if local is None:
        files, _, _ = e10_inputs(cohort)
        input_dir = REPLAY_INPUTS / cohort
        hashes = {name: file_pin(path)["sha256"] for name, path in files.items()}
    else:
        input_dir = local
        hashes = local_e10_inputs(cohort, input_dir, manifest)
    run(input_dir, output, mode="production", route=route, archived_input_sha256=hashes)


def e10x(root, output):
    from pde_control.e10x import score_step1, score_step2

    pins = cohort_spec("e10x")["inputs"]
    root = root.resolve()
    for name, value in pins.items():
        check_file(root, name, value)

    def pin_args(flag, path):
        return [f"--{flag}", path, f"--{flag}-sha256", pins[path]["sha256"]]

    seal = pin_args("seal", "runs/e10x/step1/free_seal.json")
    old_argv = sys.argv
    with chdir(root):
        try:
            sys.argv = [old_argv[0], *seal,
                        *pin_args("truth-index", "runs/e10x/step1/truth_index.json"),
                        "--out", str(output / "step1")]
            score_step1.main()
            step1_receipt = output / "step1/score_receipt.json"
            sys.argv = [old_argv[0], *seal, "--score1", str(step1_receipt),
                        "--score1-sha256", file_pin(step1_receipt)["sha256"],
                        *pin_args("evaluation-index", "runs/e10x/step2/evaluation_index.json"),
                        "--out", str(output / "step2")]
            score_step2.main()
        finally:
            sys.argv = old_argv


def e11(root, output, local=None, manifest=None):
    from pde_control.e11.analysis.run import run

    if local is None:
        settings, inputs = e11_inputs(root.resolve())
    else:
        required = Path("runs/e11/oned/production/terminal_index.json")
        local = local.resolve()
        if not local.is_file() or Path(*local.parts[-len(required.parts):]) != required:
            raise ValueError(f"Expected the local run's {required}")
        settings, inputs = e11_inputs(local.parents[len(required.parts) - 1],
                                     local_index=local, local_release=file_pin(manifest)["sha256"])
    run(Namespace(out=str(output), mode="production"), release_settings=settings, release_input=inputs)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, choices=("e10", "e10-mpc", "e10x", "e11"))
    parser.add_argument("--records", type=Path, default=ROOT / "release_data/analysis",
                        help="Extracted records/analysis directory, needed for e10x and e11")
    parser.add_argument("--out", type=Path, help="New directory for replay outputs")
    parser.add_argument("--local-input", type=Path,
                        help="Local L3 intake directory (E10/MPC) or terminal index (E11)")
    parser.add_argument("--local-manifest", type=Path, default=ROOT / "configs/frozen/science_inputs.json",
                        help="Scientific input manifest used by the local L3 run")
    args = parser.parse_args()
    output = (args.out or ROOT / "build/analysis" / args.cohort).resolve()
    if output.exists():
        parser.error(f"the output directory must be new: {output}")
    start = time.monotonic()
    if args.cohort == "e10x":
        if args.local_input:
            parser.error("E10X replay requires the historical sealed E10X records")
        e10x(args.records / "e10x", output)
    elif args.cohort == "e11":
        e11(args.records / "e11", output, args.local_input, args.local_manifest)
    else:
        e10(args.cohort, output, args.local_input, args.local_manifest)
    result = (verify_outputs(args.cohort, output) if args.local_input is None
              else {"cohort": args.cohort, "scope": "new local calculation", "mismatches": []})
    result["elapsed_seconds"] = round(time.monotonic() - start, 3)
    (output / "replay_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    if result["mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
