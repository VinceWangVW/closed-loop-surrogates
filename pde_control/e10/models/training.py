"""Fixed-budget serial and model-batched training on observed transitions."""

from dataclasses import asdict, dataclass
from pathlib import Path
from math import ceil
import time

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

from pde_control import models as historical
from pde_control.e5.l3.training import load_model as load_legacy_model
from .networks import Recipe, build_model

@dataclass(frozen=True)
class TrainingUnit:
    data: object
    seed: int
    shuffle_seed: int | None = None

def legacy_shuffle(init_seed):
    return int(np.random.SeedSequence([init_seed, 0x53485546]).generate_state(1, dtype="uint64")[0])

def training_arrays(data):
    arrays = (data.q, data.a, data.y) if hasattr(data, "q") else data
    q, a, y = [np.asarray(array, dtype=np.float64) for array in arrays]
    if q.ndim != 2 or len(q) == 0 or q.shape != y.shape or a.ndim != 2 or len(q) != len(a):
        raise ValueError("Training requires aligned nonempty 2-D transitions")
    if any(not np.isfinite(array).all() for array in (q, a, y)):
        raise ValueError("Observed training transitions must be finite")
    return q, a, y

def _normalized(arrays, transform, dtype):
    q, a, y = [torch.as_tensor(array, dtype=torch.float64) for array in arrays]
    transform = torch.as_tensor(transform, dtype=torch.float64)
    u = q @ transform.T
    delta = (y - q) @ transform.T
    scales = torch.stack([value.square().mean().sqrt() for value in (u, a, delta)])
    if not torch.isfinite(scales).all() or torch.any(scales <= 0):
        raise ValueError("Training requires positive finite observed RMS values")
    inputs = torch.cat((u / scales[0], a / scales[1]), dim=-1)
    return inputs.to(dtype), (delta / scales[2]).to(dtype), scales

def fit_units(units, recipe, transform, *, periodic=False, device="cpu", batched=True,
              checkpoint=None, checkpoint_interval=480.0, binding=None):
    """Return one independent fixed-budget fitted model and history per unit.

    Ensemble members pass the same data and shuffle seed and distinct initialization
    seeds. A summed loss preserves the per-model gradient and Adam update. The caller
    partitions jobs by recipe and transition count, including the 2x budget arm.
    """
    units = tuple(units)
    transform = np.asarray(transform, dtype=np.float64)
    if not units or (not batched and len(units) != 1):
        raise ValueError("Serial mode accepts exactly one training unit")
    if any(type(unit.seed) is not int or not 0 <= unit.seed < 2**63 for unit in units):
        raise ValueError("Each initialization must be a signed 64-bit seed")
    torch_device = torch.device(device)
    dtype = getattr(torch, recipe.dtype)
    if torch_device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

    raw = [training_arrays(unit.data) for unit in units]
    if len({tuple(array.shape for array in arrays) for arrays in raw}) != 1:
        raise ValueError("A batch must have one state, action and transition shape")
    steps, n_actions = raw[0][1].shape
    batches_per_pass = ceil(steps / recipe.batch_size)
    update_stride = ceil((recipe.schedule_rows or steps) / recipe.batch_size)
    total_updates = recipe.epochs * update_stride
    passes = ceil(total_updates / batches_per_pass)
    pools = [_normalized(arrays, transform, dtype) for arrays in raw]
    members = [build_model(recipe, transform, scale, n_actions, seed=unit.seed, periodic=periodic)
               for unit, (_, _, scale) in zip(units, pools)]
    shuffles = [legacy_shuffle(unit.seed) if unit.shuffle_seed is None else unit.shuffle_seed
                for unit in units]
    generators = [torch.Generator(device="cpu").manual_seed(seed) for seed in shuffles]
    training_input = torch.stack([item[0] for item in pools]).to(torch_device)
    target = torch.stack([item[1] for item in pools]).to(torch_device)
    model_indices = torch.arange(len(members), device=torch_device)[:, None]
    base = members[0].to(torch_device)
    if batched and len(members) > 1:
        # Modules must agree on device before stacking. Keep the detached state
        # here, then reconstruct the ordinary modules at publication.
        stacked_modules = [member.to(torch_device) for member in members]
        parameters, buffers = stack_module_state(stacked_modules)

        def evaluate_model(parameters, buffers, inputs):
            return functional_call(base, (parameters, buffers), (inputs,), {"normalized": True})

        evaluate = vmap(evaluate_model, in_dims=(0, 0, 0))

        def predict(inputs):
            return evaluate(parameters, buffers, inputs)

    else:
        parameters = dict(base.named_parameters())
        buffers = None

        def predict(inputs):
            return base(inputs[0], normalized=True).unsqueeze(0)

    spec = {
        "schema": "e10-model-train-v1",
        "recipe": {key: value for key, value in asdict(recipe).items()
                   if key != "schedule_rows" or value is not None},
        "periodic": periodic,
        "batched": batched,
        "device_type": torch_device.type,
        "torch": str(torch.__version__),
        "data_sha256": [historical._digest_data(*arrays, transform) for arrays in raw],
        "seed": [unit.seed for unit in units],
        "shuffle": shuffles,
        "binding": binding,
    }
    optimizer = torch.optim.Adam(parameters.values(), lr=1e-3, betas=(0.9, 0.999),
                                 eps=1e-8, foreach=False)
    histories = [[] for _ in units]
    unit_updates = [0 for _ in units]
    active = torch.ones(len(units), device=torch_device, dtype=torch.bool)
    epoch_start = 0
    updates = 0
    elapsed = 0.0
    checkpoint = None if checkpoint is None else Path(checkpoint)
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["spec"] != spec:
            raise ValueError("Training checkpoint does not match the supplied inputs")
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(state["parameters"][name])
        optimizer.load_state_dict(state["optimizer"])
        for generator, saved in zip(generators, state["generators"]):
            generator.set_state(saved)
        histories, epoch_start = state["histories"], state["epoch"]
        updates = state.get("updates", min(epoch_start * batches_per_pass, total_updates))
        unit_updates = state.get("unit_updates", [len(history) * batches_per_pass for history in histories])
        active = state["active"].to(torch_device)
        elapsed = state["elapsed"]

    started = time.monotonic()
    last_checkpoint = started

    def save(epoch):
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            historical._atomic_save(checkpoint, {
                "spec": spec,
                "epoch": epoch,
                "updates": updates,
                "unit_updates": unit_updates,
                "histories": histories,
                "parameters": {key: val.detach().cpu() for key, val in parameters.items()},
                "optimizer": optimizer.state_dict(),
                "generators": [generator.get_state() for generator in generators],
                "active": active.cpu(),
                "elapsed": elapsed + time.monotonic() - started,
            })

    for epoch in range(epoch_start, passes):
        orders = torch.stack([torch.randperm(steps, generator=generator) for generator in generators])
        total = torch.zeros(len(units), dtype=dtype, device=torch_device)
        first_lr = historical.learning_rate(updates // update_stride, recipe.epochs)
        rows_this_pass = 0
        updates_this_pass = 0
        for indices in orders.split(recipe.batch_size, dim=1):
            if updates == total_updates:
                break
            lr = historical.learning_rate(updates // update_stride, recipe.epochs)
            optimizer.param_groups[0]["lr"] = lr
            indices = indices.to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            prediction = predict(training_input[model_indices, indices])
            losses = (prediction - target[model_indices, indices]).square().mean(dim=(1, 2))
            torch.where(active, losses, torch.zeros_like(losses)).sum().backward()
            optimizer.step()
            total += losses.detach() * indices.shape[1]
            rows_this_pass += indices.shape[1]
            updates_this_pass += 1
            updates += 1
        totals = (total / rows_this_pass).tolist()
        previously_active = active.tolist()
        if buffers is not None:
            good = torch.stack([param.detach().reshape(len(units), -1).isfinite().all(dim=1)
                                for param in parameters.values()]).all(dim=0)
        else:
            good = torch.stack([param.detach().isfinite().all() for param in parameters.values()]).all().reshape(1)
        active &= good & total.isfinite()
        for index, (history, average, alive, finite) in enumerate(zip(
                histories, totals, previously_active, active.tolist())):
            if alive:
                unit_updates[index] += updates_this_pass
                row = {"epoch": epoch + 1, "lr": first_lr, "mse": average if finite else None}
                if recipe.schedule_rows is not None:
                    row.update(last_lr=lr, updates=updates_this_pass, total_updates=unit_updates[index],
                               transitions_seen=rows_this_pass)
                history.append(row)
        if updates == total_updates or time.monotonic() - last_checkpoint >= checkpoint_interval:
            save(epoch + 1)
            last_checkpoint = time.monotonic()
        if not active.any().item():
            save(passes)
            break

    result = []
    for index, (unit, model) in enumerate(zip(units, members)):
        finite = bool(active[index])
        if finite and buffers is not None:
            model.load_state_dict({**{key: val[index] for key, val in parameters.items()},
                                   **{key: val[index] for key, val in buffers.items()}})
        if finite:
            model.eval().requires_grad_(False)
            if hasattr(model, "freeze"):
                model.freeze()
        result.append({
            "model": model if finite else None, "history": histories[index],
            "status": "complete" if finite else "nonfinite_training",
            "updates": unit_updates[index],
            "requested_updates": total_updates,
            "learning_rate_by_update": [
                {"first_update": update + 1, "lr": historical.learning_rate(update // update_stride, recipe.epochs)}
                for update in (0, *sorted({round(frac * recipe.epochs) * update_stride
                                           for frac in (.5, .75, .9)
                                           if 0 < round(frac * recipe.epochs) < recipe.epochs}))
            ],
            "seed": unit.seed, "shuffle_seed": shuffles[index], "data_sha256": spec["data_sha256"][index],
            "wall_seconds_group": elapsed + time.monotonic() - started,
        })
    return result

def save_model(path, model, recipe, *, periodic, seed, binding):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    historical._atomic_save(path, {
        "schema": "e10-model-v1", "recipe": asdict(recipe), "periodic": periodic,
        "seed": int(seed), "binding": binding, "weights": model.state_dict(),
    })

def load_model(path, *, actions, device="cpu"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state.get("schema") != "e10-model-v1":
        return load_legacy_model(path).to(device)
    weights = state["weights"]
    model = build_model(Recipe(**state["recipe"]), weights["S"], weights["scales"], actions,
                        seed=state["seed"], periodic=state["periodic"])
    model.load_state_dict(weights)
    model.to(device).eval().requires_grad_(False)
    if hasattr(model, "freeze"):
        model.freeze()
    return model
