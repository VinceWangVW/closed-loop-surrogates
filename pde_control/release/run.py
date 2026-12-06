"""Run the reviewed one-dimensional task graph on local CPU/GPU processes."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import chdir
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import monotonic

from pde_control.records import exclusive, file_hash, read_json, write_json
from pde_control.release.runtime import (
    ARCHITECTURES, PLATFORMS, SEED_COUNT, TIERS, E10Context, E11Context, FrozenInputs, identity, pin,
)

DEFAULT_MANIFEST = Path("configs/frozen/science_inputs.json")
DEFAULT_SCHEDULE = Path("configs/frozen/run_schedule.json")
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
SCHEDULE_SCHEMA = "closed-loop-surrogates-run-schedule-v1"
SCHEDULE_PIN = PACKAGE_ROOT / "configs/frozen/run_schedule.sha256"


def schedule_digest(path):
    data = Path(path).read_bytes()
    expected = SCHEDULE_PIN.read_text(encoding="ascii").split()[0]
    observed = sha256(data).hexdigest()
    if observed != expected:
        raise ValueError("Schedule differs from the published production SHA256")
    return observed, data


def load_schedule(path, cohort):
    _, data = schedule_digest(path)
    record = json.loads(data)
    if record.get("schema") != SCHEDULE_SCHEMA:
        raise ValueError("Invalid one-dimensional schedule")
    return record["cohorts"][cohort]


def arguments(job):
    options = defaultdict(list)
    for key, value in job["options"]:
        options[key.removeprefix("--")].append(value)
    return {key: values if key == "source" else values[0] for key, values in options.items()}


def target_tasks(schedule, cohort, platform, tier, index, backbone, *, all_units=False):
    tasks = {job["id"]: job for job in schedule["tasks"]}
    if len(tasks) != len(schedule["tasks"]):
        raise ValueError("Duplicate task ID in production projection")
    if all_units:
        return tasks
    if cohort == "e10":
        target = f"runs/e10/production/assignments/A/{platform}/{backbone}/{tier}/{index:02}/natural.json"
        if target not in schedule["assignments"]:
            raise ValueError("Unit falls outside E10's frozen cohort")
        needed = [key for key, job in tasks.items()
                  if job["operation"] == "unit" and arguments(job).get("assignment") == target]
    else:
        suffix = f"/{platform}/{backbone}/{tier}/{index:02}"
        needed = [key for key, job in tasks.items() if job["operation"] == "truth" and key.endswith(suffix)]
    if not needed:
        raise ValueError("Selected unit has no terminal task")
    included = set()
    while needed:
        task = needed.pop()
        if task not in included:
            included.add(task)
            needed.extend(tasks[task]["after"])
    return {key: task for key, task in tasks.items() if key in included}


def populate(work, frozen):
    """Materialize only files declared by the public scientific input manifest."""
    work.mkdir(parents=True, exist_ok=True)
    for name in frozen.files:
        pinned = frozen.pin(name)
        target = work / name
        if target.resolve() != target:
            raise ValueError(f"Refusing to stage frozen input through a symlink: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            if file_hash(target) != pinned["sha256"]:
                raise ValueError(f"Existing local file differs from the frozen input: {name}")
        else:
            with NamedTemporaryFile(dir=target.parent, prefix=".input-", delete=False) as output:
                candidate = Path(output.name)
                try:
                    with (frozen.root / name).open("rb") as original:
                        shutil.copyfileobj(original, output)
                    output.close()
                    if file_hash(candidate) != pinned["sha256"]:
                        raise ValueError(f"Staged input differs from the frozen input: {name}")
                    candidate.replace(target)
                finally:
                    candidate.unlink(missing_ok=True)


def e10_job(context, job, assignments, *, device):
    from pde_control.e10 import production

    options, operation = arguments(job), job["operation"]
    if operation == "natural-data":
        return production.natural_data(context, options["platform"], options["tier"], int(options["seed-index"]))
    if operation == "prepare":
        return production.prepare_unit(context, assignments[options["assignment"]], device)
    if operation == "unit":
        return production.run_unit(context, assignments[options["assignment"]], device=device, phase=options["phase"])
    if operation == "seal-batch":
        values = [assignments[path] for path in options["source"]]
        return production.seal_batch(context, values, options["method"], device, Path(options["out"]))
    if operation == "select-b":
        return production.select_b(context, options["platform"], options["architecture"],
                                   list(map(Path, options["source"])), Path(options["out"]))
    if operation == "intake":
        return production.assemble_intake(context, list(map(Path, options["source"])),
                                          Path(options["out"]), options["route"])
    raise ValueError(f"Unknown local E10 operation: {operation}")


def e11_job(context, job, *, device):
    from pde_control.e10.production_data import natural
    from pde_control.e11.oned.worker import Unit, dataset_path, phase_path

    options = arguments(job)
    platform, tier, index = options["platform"], options["tier"], int(options["index"])
    phase = job["operation"]
    backbone = options.get("arch")
    gate, gate_pin, recipe = context.frozen.gate(platform, backbone or "truth", include_mpc=False, only_dpc=True)
    plant, sigma = context.frozen.plant(platform, gate), context.frozen.sigma(platform, tier)
    if phase == "dataset":
        return natural(context, plant, dataset_path(platform, tier, index), tier=tier, sigma=sigma, index=index,
                       kind="EP" if tier.startswith("EP") else "LOG")
    meta = {**identity(platform, backbone, tier, index), "sigma": sigma}
    inherited = {"gate": gate_pin, "fit_recipe": recipe, "admission": context.frozen.pin(gate["admission"]),
                 "DPC_reference": context.frozen.pin(gate["matched_references"]["DPC"])}
    output = phase_path(meta, phase)
    directory = Path("runs") / meta["unit_id"]
    with exclusive(directory / "worker.lock"):
        unit = Unit(context, meta, gate, inherited, plant, device, output)
        result = unit.execute(phase)
        body = result if phase == "truth" else {"schema": "e11-oned-phase-v1", "phase": phase,
                                               "binding": unit.binding, "event": result}
        if output.exists():
            if read_json(output) != body:
                raise ValueError("A sealed local phase cannot be overwritten")
        else:
            write_json(output, body)
    return output


def dispatch_task(args):
    import torch

    schedule = load_schedule(args.schedule, args.cohort)
    job, = [item for item in schedule["tasks"] if item["id"] == args.job]
    torch.set_num_threads(job["threads"])
    torch.set_num_interop_threads(1)
    if job["gpu"]:
        if not torch.cuda.is_available() or "A100-SXM4-80GB" not in torch.cuda.get_device_name():
            raise ValueError("This phase requires one NVIDIA A100-SXM4-80GB")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    frozen = FrozenInputs(args.manifest, root=Path.cwd())
    device = "cuda" if job["gpu"] else "cpu"
    if args.cohort == "e10":
        return e10_job(E10Context(frozen), job, schedule["assignments"], device=device)
    return e11_job(E11Context(frozen), job, device=device)


def enqueue(args, work, job, slot):
    threads = str(job["threads"])
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(PACKAGE_ROOT),
           "CUDA_VISIBLE_DEVICES": slot if job["gpu"] else "", "OMP_NUM_THREADS": threads,
           "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "VECLIB_MAXIMUM_THREADS": threads}
    argv = [sys.executable, "-B", "-m", "pde_control.release.run", "--cohort", args.cohort, "--schedule",
            str(args.schedule), "--manifest", str(args.manifest), "--job", job["id"]]
    subprocess.run(argv, cwd=work, env=env, check=True)


def schedule_tasks(args, work, tasks):
    pending, followers = {}, defaultdict(list)
    ready = {False: deque(), True: deque()}
    for key, task in tasks.items():
        parents = set(task["after"])
        pending[key] = parents
        for parent in parents:
            followers[parent].append(key)
        if not parents:
            ready[bool(task["gpu"])].append(key)
    slots = {False: deque([""] * args.cpu_workers), True: deque(args.devices)}
    done = set()
    with ThreadPoolExecutor(max_workers=args.cpu_workers + len(args.devices)) as pool:
        active = {}
        while len(done) < len(tasks):
            for gpu in (False, True):
                while ready[gpu] and slots[gpu]:
                    key, slot = ready[gpu].popleft(), slots[gpu].popleft()
                    active[pool.submit(enqueue, args, work, tasks[key], slot)] = (key, gpu, slot)
            if not active:
                raise RuntimeError("Task dependencies contain a cycle or a required device is unavailable")
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                key, gpu, slot = active.pop(future)
                future.result()
                done.add(key)
                slots[gpu].append(slot)
                for child in followers[key]:
                    pending[child].remove(key)
                    if not pending[child]:
                        ready[bool(tasks[child]["gpu"])].append(child)


def collect_e11(work, manifest):
    from pde_control.e11.oned.worker import phase_path

    with chdir(work):
        units = {}
        for platform, backbone, tier, index in product(PLATFORMS, ARCHITECTURES, TIERS, range(SEED_COUNT)):
            meta = identity(platform, backbone, tier, index)
            unit_file = phase_path(meta, "truth")
            body = read_json(unit_file)
            if (body["schema"] != "e11-oned-unit-v1" or body["unit_id"] != meta["unit_id"]
                    or len(body["events"]) != 18 or body["events"][-1]["kind"] != "truth"
                    or body["binding"]["release"] != file_hash(manifest)):
                raise ValueError(f"Missing or misbound E11 local receipt: {unit_file}")
            units[meta["unit_id"]] = pin(unit_file)
        write_json(Path("runs/e11/oned/production/terminal_index.json"),
                   {"schema": "e11-oned-intake-v1", "registration": {"sha256": file_hash(manifest), "kind": "local"},
                    "unit_count": len(units), "units": units})


def smoke(frozen, work, *, tier, index, backbone):
    import torch
    from pde_control.e10 import production

    if tier != "LOG0":
        raise ValueError("CPU smoke uses the archived rehearsal conditions with P1 and LOG0")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with chdir(work):
        context = E10Context(FrozenInputs(frozen.manifest, root=work), smoke=True)
        production.natural_data(context, "P1", tier, index)
        assignment = {"experiment": "A", "platform": "P1", "architecture": backbone, "tier": tier,
                      "seed_index": index}
        path, body = production.run_unit(context, assignment, device="cpu")
        if not body["rows"] or body["events"][-1]["kind"] != "truth":
            raise RuntimeError("Smoke unit did not complete the evaluation lifecycle")
        return str(path)


def e11_smoke(frozen, work, *, tier, index, backbone):
    """Exercise every E11 phase on CPU with the E10 rehearsal-sized budget."""
    from dataclasses import replace
    from unittest.mock import patch

    import torch
    from pde_control.e10.controllers import design_dpc, design_lr
    from pde_control.e11.oned import science

    class SmokeContext(E11Context):
        rehearsal = True
        train_rows = 1000
        validation_rows = 1000

        def __init__(self, inputs):
            super().__init__(inputs)
            self.release = "local-e11-smoke"
            self.authorization.receipt = {"sha256": self.release}

    def short_lr(*args, **kwargs):
        return design_lr(*args, **kwargs, reference_count=300, max_iterations=2)

    def short_dpc(*args, spec, **kwargs):
        return design_dpc(*args, spec=replace(spec, horizon=3, iterations=2), **kwargs)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with chdir(work):
        context = SmokeContext(FrozenInputs(frozen.manifest, root=work))
        schedule = load_schedule(PACKAGE_ROOT / DEFAULT_SCHEDULE, "e11")
        tasks = target_tasks(schedule, "e11", "P1", tier, index, backbone)
        completed = set()
        with patch.object(science, "design_lr", short_lr), patch.object(science, "design_dpc", short_dpc):
            for key, job in tasks.items():
                if not set(job["after"]) <= completed:
                    raise ValueError("E11 smoke task graph is out of phase order")
                output = e11_job(context, job, device="cpu")
                completed.add(key)
        body = read_json(output)
        if len(body["events"]) != 18 or body["events"][-1]["kind"] != "truth":
            raise RuntimeError("E11 smoke did not complete the full local evaluation lifecycle")
        return str(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("e10", "e11"), default="e10")
    parser.add_argument("--platform", choices=PLATFORMS, default="P1")
    parser.add_argument("--tier", choices=TIERS, default="LOG0")
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--backbone", choices=ARCHITECTURES, default="deeponet")
    parser.add_argument("--all", action="store_true", dest="all_units")
    parser.add_argument("--smoke", action="store_true", help="Use a shortened P1 CPU workflow for E10 or E11")
    parser.add_argument("--plan", action="store_true", help="Report the dependency closure without running tasks")
    parser.add_argument("--inputs", type=Path, help="Root of extracted scientific inputs, read-only")
    parser.add_argument("--work-dir", type=Path, help="Separate work directory for generated outputs")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE)
    parser.add_argument("--devices", nargs="+", default=["0"], help="Local A100 device indices")
    parser.add_argument("--cpu-workers", type=int, default=1)
    parser.add_argument("--job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.job:
        dispatch_task(args)
        return
    if args.cpu_workers < 1 or len(set(args.devices)) != len(args.devices):
        parser.error("Provide positive CPU worker count and distinct GPU indices")
    if not args.smoke:
        args.schedule = args.schedule.resolve(strict=True)
        schedule = load_schedule(args.schedule, args.cohort)
        tasks = target_tasks(schedule, args.cohort, args.platform, args.tier, args.seed_index,
                             args.backbone, all_units=args.all_units)
        print(f"{args.cohort}: {len(tasks)} tasks ({sum(task['gpu'] for task in tasks.values())} GPU)", flush=True)
        if args.plan:
            return
    if not args.work_dir or not args.inputs or (args.smoke and (
            args.all_units or args.plan or args.platform != "P1")):
        parser.error("Supply --inputs and separate --work-dir. Smoke is one P1 unit.")
    args.manifest = args.manifest.resolve(strict=True)
    work, frozen = args.work_dir.resolve(), FrozenInputs(args.manifest, root=args.inputs)
    if work == frozen.root or work.is_relative_to(frozen.root) or frozen.root.is_relative_to(work):
        parser.error("The work directory and scientific input source must be separate")
    started = monotonic()
    work.mkdir(parents=True, exist_ok=True)
    with exclusive(work / ".local-run.lock"):
        state = work / ".local-run-inputs.json"
        binding = {
            "schema": "closed-loop-surrogates-local-run-v1",
            "cohort": args.cohort,
            "input_manifest_sha256": frozen.sha256,
            "schedule_sha256": None if args.smoke else schedule_digest(args.schedule)[0],
            "smoke": args.smoke,
        }
        if state.exists() and read_json(state) != binding:
            raise ValueError("This work directory is bound to a different protocol; select a new directory")
        populate(work, frozen)
        if not state.exists():
            write_json(state, binding)
        if args.smoke:
            check = smoke if args.cohort == "e10" else e11_smoke
            receipt = check(frozen, work, tier=args.tier, index=args.seed_index, backbone=args.backbone)
            print(f"CPU smoke complete: {receipt}")
        else:
            schedule_tasks(args, work, tasks)
            if args.cohort == "e11" and args.all_units:
                collect_e11(work, args.manifest)
    print(f"Elapsed local wall time: {monotonic() - started:.3f} seconds")


if __name__ == "__main__":
    main()
