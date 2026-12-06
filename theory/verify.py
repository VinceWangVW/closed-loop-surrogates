"""Run the paper's frozen theory verifications on CPU."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "frozen"))


def checksum(path):
    with path.open("rb") as file:
        return __import__("hashlib").file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def writer(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def verify_sources(prices):
    pins = read_json(ROOT / "source_manifest.json")
    for name, seal in pins.items():
        path = prices if name.endswith("/prices.csv") else ROOT / name
        if path.is_file():
            if path.stat().st_size != seal["bytes"] or checksum(path) != seal["sha256"]:
                raise ValueError(f"Theory source does not match its explicit pin: {name}")
        elif not name.endswith("/prices.csv"):
            raise FileNotFoundError(path)


def paired_identity(out):
    import identity

    identity.HERE = out
    with identity.np.load(DATA / "p1_physical.npz", allow_pickle=False) as arrays:
        result = identity.full_linear(arrays)
    if not result["pass"] or result["draws"] != 1024:
        raise ValueError("The P1 paired identity did not satisfy its frozen tolerance")
    writer(out / "identity.json", result)
    return {"draws": result["draws"], "max_scaled_error": result["max_scaled_error"],
            "threshold": result["threshold"]}


def exact_counterexample(out):
    from counterexample import r2

    result = r2()
    writer(out / "counterexample.json", result)
    return {key: record["total"] for key, record in result.items()}


def learning(out):
    from score_w3 import compare
    from score_w5 import read

    reference = read_json(DATA / "W3_reference.json")
    baseline = {tuple(key.split("/")): value for key, value in read_json(DATA / "baselines.json").items()}
    result = compare(read(DATA / "A.csv"), read(DATA / "C.csv"), read(DATA / "cell_forecasts.csv"),
                     read(DATA / "paired_forecasts.csv"), baselines=baseline)
    writer(out / "learning_W3.json", result)
    if result != reference:
        raise ValueError("E.2 learning score differs from the frozen reference")
    group = result["groups"]["A"]
    return {"hits": group["tol_hits"], "total": group["possible"], "required": group["required_cells"]}


def sealed_predictions(out, prices):
    from score_w2 import indexed, score
    from score_w5 import read
    from w5_release import primary_w5, reference_comparability

    if not prices.is_file():
        raise FileNotFoundError(prices)
    a, b, paired, step1 = [read(DATA / f"{name}.csv") for name in ("A", "B", "step2", "step1")]
    w2 = score(a, b, paired, read(prices))
    forecast = read_json(DATA / "positive_price_forecast.json")
    comparability = reference_comparability(a, forecast["historical_reference_ratios"])
    w5 = primary_w5(forecast, a, indexed(step1, lambda row: row["unit_id"]), comparability)
    for name, result in (("W2", w2), ("W5", w5)):
        writer(out / (name + ".json"), result)
        if result != read_json(DATA / (name + "_reference.json")):
            raise ValueError(f"Published {name} theory score differs from the frozen reference")
    return {"W2_price_rows": w2["price_row_count"], "W5": w5["positive_BA_4_platforms"]}


def certificate_grade(out):
    root = DATA / "certificate"
    docs = ["predicted/forecast.json", "bank_decisions.json", "bank_authorization.json",
            "outcome_authorization.json"]
    files = [root / name for name in docs]
    report = out / "P1_certificate.json"
    primary = [root / name for name in ("study_release.json", "source/queue_projection.json",
                                       "upstream.json", "original_roster_receipt.json")]
    arguments = [str(root), *(checksum(path) for path in primary),
                 *(value for path in files for value in (str(path), checksum(path))), str(report)]
    subprocess.run([sys.executable, "-B", str(ROOT / "certificate/grade.py"), *arguments],
                   check=True, stdout=subprocess.DEVNULL)
    result = read_json(report)
    expected = read_json(DATA / "certificate_reference.json")
    if {key: result[key] for key in expected} != expected:
        raise ValueError("P1 certificate grades differ from the frozen scientific reference")
    return {"grades": len(result["rows"]), "across_methods": result["across_methods"]}


def interval_score(out):
    from score_geometry import certificate
    from score_w2 import indexed
    from score_w5 import read

    rows = read(DATA / "A.csv")
    models = indexed(read(DATA / "step1.csv"), lambda row: row["unit_id"])
    result = certificate(rows, models, read(DATA / "intervals.csv"), bootstrap=True)
    writer(out / "W6_log_interval.json", result)
    if result != read_json(DATA / "W6_reference.json"):
        raise ValueError("W6.2 interval scores differ from the frozen reference")
    return {m: result[f"{m}/ALL"]["matched_safe_rate_delta"] for m in ("LR", "DPC")}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Create a new output directory")
    parser.add_argument("--check", choices=("all", "identity", "counterexample", "learning", "sealed",
                                             "certificate", "interval"), default="all")
    parser.add_argument("--prices", type=Path,
                        default=ROOT.parent / "results/figures/E11T/reprice/full/prices.csv")
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    verify_sources(args.prices)
    args.out.mkdir(parents=True, exist_ok=False)
    checks = {
        "identity": paired_identity, "counterexample": exact_counterexample, "learning": learning,
        "sealed": lambda out: sealed_predictions(out, args.prices),
        "certificate": certificate_grade, "interval": interval_score,
    }
    report = {}
    for key, verify in checks.items():
        if key == args.check or args.check == "all":
            start = monotonic()
            report[key] = {"result": verify(args.out), "seconds": round(monotonic() - start, 3)}
    writer(args.out / "verification.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
