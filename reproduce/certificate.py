"""Rebuild the prospective P1 log certificate, frozen-bank decision and grade."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "theory/data/certificate"
PROGRAM = ROOT / "theory/certificate"


def copy_inputs(target, observation_root, design_sources, sha):
    held = shutil.ignore_patterns("evaluation_only.npy", "official_outcomes.json", "physical.npz",
                                "forecast.json", "bank_decisions.json")
    shutil.copytree(DATA, target, ignore=held)
    for cluster, block in design_sources["clusters"].items():
        platform, tier, seed = cluster.split("/")
        raw = observation_root / f"runs/e11/oned/production/data/A/{platform}/{tier}/{int(seed):02d}"
        for role in ("train", "validation"):
            observation = block.get(role)
            if observation is None:
                continue
            path = raw / f"{role}.npz"
            destination = target / observation["path"]
            if not destination.resolve().is_relative_to(target):
                raise ValueError(f"Certificate observation target escapes the workspace: {cluster}/{role}")
            if path.is_symlink() or sha(path) != observation["sha256"]:
                raise ValueError(f"Observation differs from the frozen log: {cluster}/{role}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(path, destination)
            except OSError:
                shutil.copyfile(path, destination)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=ROOT / "release_data")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(PROGRAM))
    from intake import doc, save, sha, utc
    from predict import issue
    from bank import apply
    from grade import grade

    start = monotonic()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    material = out / "inputs"
    copy_inputs(material, args.observations.resolve(), doc(DATA / "source/design_sources.json"), sha)
    primary = [sha(material / name) for name in ("study_release.json", "source/queue_projection.json",
                                                 "upstream.json", "original_roster_receipt.json")]

    # This forecast is issued before reading the public bank or evaluating true labels.
    forecast = issue(material, *primary, out / "issued")
    fpath = out / "issued/forecast.json"
    fsha = sha(fpath)

    shutil.copyfile(DATA / "source/evaluation_only.npy", material / "source/evaluation_only.npy")
    authorization = doc(material / "bank_authorization.json")
    authorization.update(issued_utc=utc(), forecast_sha256=fsha)
    apath = out / "bank_authorization.json"
    save(apath, authorization)
    ahash = sha(apath)
    bpath = out / "bank_decisions.json"
    bank = apply(material, fpath, fsha, apath, ahash, bpath)
    bsha = sha(bpath)

    for name in ("official_outcomes.json", "physical.npz"):
        shutil.copyfile(DATA / "source" / name, material / "source" / name)
    release = doc(material / "outcome_authorization.json")
    release.update(issued_utc=utc(), forecast_sha256=fsha, bank_decisions_sha256=bsha)
    rpath = out / "outcome_authorization.json"
    save(rpath, release)
    grade_path = out / "certificate_grade.json"
    grade(material, *primary, fpath, fsha, bpath, bsha, apath, ahash, rpath, sha(rpath), grade_path)
    result = doc(grade_path)

    archived_forecast = doc(DATA / "predicted/forecast.json")
    archived_bank = doc(DATA / "bank_decisions.json")
    reference = doc(DATA.parent / "certificate_reference.json")
    verdict = {
        "forecast_rows": len(forecast["records"]),
        "forecast_values_equal": all(forecast[key] == archived_forecast[key] for key in ("records", "geometry")),
        "bank_decisions_equal": bank["rows"] == archived_bank["rows"],
        "archived_grade_equal": all(result[key] == value for key, value in reference.items()),
        "elapsed_seconds": round(monotonic() - start, 3),
    }
    save(out / "verification.json", verdict)
    print(json.dumps(verdict))
    if not all(verdict[key] for key in ("forecast_values_equal", "bank_decisions_equal", "archived_grade_equal")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
