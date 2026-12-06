"""Local input validation for the four frozen one-dimensional analysis routes."""

from itertools import product
import json
from pathlib import Path

from pde_control.records import file_hash


PROJECT = Path(__file__).resolve().parents[2]
REPLAY_INPUTS = PROJECT / "results/replay_inputs"
ANALYSIS_MANIFEST = REPLAY_INPUTS / "manifest.json"


def read_json(path):
    return json.loads(Path(path).read_bytes())


def file_pin(path):
    return {"bytes": path.stat().st_size, "sha256": file_hash(path)}


def check_file(root, name, expected):
    relative = Path(name)
    path = root / relative
    if (relative.is_absolute() or ".." in relative.parts or path.resolve() != path
            or not path.is_file() or file_pin(path) != expected):
        raise ValueError(f"File differs from the release manifest: {name}")
    return path


def cohort_spec(cohort):
    manifest = read_json(ANALYSIS_MANIFEST)
    if manifest["schema"] != "article-analysis-materials-v1":
        raise ValueError("Unknown analysis manifest schema")
    return manifest["cohorts"][cohort]


def e10_inputs(cohort):
    root = REPLAY_INPUTS / cohort
    spec = cohort_spec(cohort)
    files = {name: check_file(root, name, pin) for name, pin in spec["inputs"].items()}
    if set(files) != {"A.csv", "B.csv", "C.csv", "analysis_config.json"}:
        raise ValueError(f"Expected the three sealed intakes and analysis configuration: {cohort}")
    intake = {"outputs": spec["inputs"], "attempt_id": "published-primary-intake"}
    report = {"outputs": spec["outputs"]}
    return files, read_json(files["analysis_config.json"]), {
        "intake": intake, "report": report, "registration": spec["original_registration"],
        "configuration": spec["inputs"]["analysis_config.json"],
    }


def e11_inputs(root, *, local_index=None, local_release=None):
    from pde_control.e11.oned.scope import ARCHITECTURES, PLATFORMS, SEED_COUNT, TIERS, identity

    spec = cohort_spec("e11")
    index_path = (check_file(root, "terminal_index.json", spec["index"])
                  if local_index is None else local_index)
    index = read_json(index_path)
    if index["schema"] != "e11-oned-intake-v1":
        raise ValueError("Expected the E11 one-dimensional terminal index")
    if local_release is not None and index["registration"]["sha256"] != local_release:
        raise ValueError("Local E11 terminal index must bind the same science input manifest as the run")
    expected = {entry["unit_id"]: entry for p, arch, tier, n in product(
        PLATFORMS, ARCHITECTURES, TIERS, range(SEED_COUNT))
        if (entry := identity(p, arch, tier, n))}
    if set(index["units"]) != set(expected) or index["unit_count"] != len(expected):
        raise ValueError("Terminal index does not cover the frozen 864-model E11 roster")
    bodies = []
    for unit_id, pin in index["units"].items():
        file = check_file(root, pin["path"], {key: pin[key] for key in ("bytes", "sha256")})
        unit = read_json(file)
        if (not all(unit[k] == v for k, v in expected[unit_id].items())
                or unit["binding"]["release"] != index["registration"]["sha256"]):
            raise ValueError(f"Unexpected terminal binding: {unit_id}")
        bodies.append(unit)
    config = read_json(check_file(REPLAY_INPUTS, "e11_config.json", spec["config"]))
    _, inherited, _ = e10_inputs("e10")
    return (config, inherited), (bodies, {
        "registration": index["registration"], "terminal_index": file_pin(index_path),
    })


def local_e10_inputs(cohort, input_dir, manifest):
    route = "mpc" if cohort == "e10-mpc" else "primary"
    intake = read_json(input_dir / "intake.json")
    if (intake.get("schema") != "e10-prod-analysis-intake-v1" or intake.get("route") != route
            or intake.get("registration_sha256") != file_hash(manifest)):
        raise ValueError("Local E10 intake must bind the same science input manifest as the run")
    hashes = {name: file_hash(input_dir / name) for name in ("A.csv", "B.csv", "C.csv", "analysis_config.json")}
    if hashes != intake["input_sha256"]:
        raise ValueError("Local E10 files differ from the sealed intake")
    return hashes


def verify_outputs(cohort, directory):
    expected = cohort_spec(cohort)["outputs"]
    receipts = {"analysis_receipt.json", "receipt.json", "score_receipt.json"}
    observed = {f.relative_to(directory).as_posix(): file_pin(f)
                for f in directory.rglob("*") if f.is_file() and f.name not in receipts}
    mismatches = sorted(name for name in expected.keys() | observed.keys()
                        if expected.get(name) != observed.get(name))
    return {"cohort": cohort, "files": len(expected), "matched": len(expected) - len(mismatches),
            "mismatches": mismatches}
