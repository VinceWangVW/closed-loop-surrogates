"""Project reviewed one-dimensional task graphs into a local schedule.

Use this at release preparation time with the original E10 and E11 task JSON.
Placement preferences and deployment authority are intentionally not emitted.
"""
import argparse
import hashlib
import json
from pathlib import Path


def project(e10, e11):
    inputs = {"e10": e10, "e11": e11}
    result = {}
    for cohort, path in inputs.items():
        content = path.read_bytes()
        packet = json.loads(content)
        jobs = []
        for task in packet["tasks"]:
            _, switch, module, operation, *options = task["argv"]
            if switch != "-m":
                raise ValueError(f"Unknown frozen task shape: {task['id']}")
            if module == "pde_control.e10.analysis.report":
                continue
            expected = {"e10": "pde_control.e10.production", "e11": "pde_control.e11.oned.worker"}[cohort]
            if module != expected or len(options) % 2:
                raise ValueError(f"Unknown frozen worker shape: {task['id']}")
            kwargs = [[name, value] for name, value in zip(options[::2], options[1::2])
                      if name not in ("--registration", "--registration-sha256", "--candidate")]
            jobs.append({"id": task["id"], "operation": operation, "options": kwargs,
                         "threads": task["threads"], "gpu": task["gpu"], "after": task["after"]})
        ordered = {item["id"] for item in jobs}
        if len(ordered) != len(jobs) or any(prior not in ordered for job in jobs for prior in job["after"]):
            raise ValueError("Task dependencies do not close")
        result[cohort] = {"original_sha256": hashlib.sha256(content).hexdigest(), "tasks": jobs}
        if cohort == "e10":
            result[cohort]["assignments"] = packet["assignments"]
    return {"schema": "closed-loop-surrogates-run-schedule-v1", "cohorts": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e10", type=Path)
    parser.add_argument("e11", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(project(args.e10, args.e11), handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


if __name__ == "__main__":
    main()
