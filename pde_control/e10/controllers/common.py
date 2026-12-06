"""Controller tensor placement and fixed-input rollout utilities."""

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

def tensor(array, *, device, dtype=torch.float64):
    if isinstance(array, torch.Tensor):
        return array.to(device=device, dtype=dtype)
    return torch.tensor(np.asarray(array), device=device, dtype=dtype)

def linear_policy(gain):
    gain = np.asarray(gain, dtype=np.float64)

    def policy(q):
        if isinstance(q, torch.Tensor):
            return q @ tensor(gain, device=q.device, dtype=q.dtype).T
        return np.asarray(q) @ gain.T

    return policy

def model_batch(models, *, device, dtype, vectorize=True):
    """Predict an independent batch of models without sharing trajectories."""
    models = tuple(models)
    if not models:
        raise ValueError("At least one forward map is required")
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    for model in models:
        if isinstance(model, torch.nn.Module):
            parameter = next(model.parameters())
            if parameter.device != target or parameter.dtype != dtype:
                raise ValueError("Place every surrogate on the chosen device and dtype first")
    if vectorize and len(models) > 1 and all(model is models[0] for model in models):
        # E10 networks and truth solvers accept arbitrary leading dimensions.
        return models[0]
    if vectorize and len(models) > 1 and all(
            isinstance(model, torch.nn.Module) and type(model) is type(models[0]) for model in models):
        # The physical E10 forward stores normalization values as buffers.
        # Legacy ResidualModel stores per-model scales as Python attributes and
        # must follow the explicit per-model path.
        if all(hasattr(model, "scales") for model in models):
            params, buffers = stack_module_state(models)
            buffers.update({
                key: torch.stack([getattr(model, key) for model in models])
                for key in ("_modal_trunk", "_modal_bias")
                if getattr(models[0], key, None) is not None
            })

            def model_call(p, b, q, a):
                return functional_call(models[0], (p, b), (q, a))

            paired = vmap(model_call, in_dims=(0, 0, 0, 0))

            def predict(q, a):
                return paired(params, buffers, q, a)

            return predict

    def predict(q, a):
        return torch.stack([model(x, u) for model, x, u in zip(models, q.unbind(), a.unbind())])

    return predict

def quad(value, matrix):
    return ((value @ matrix) * value).sum(dim=-1)

def action_scale(plant):
    """Normalize design parameters by platform constants, independent of data."""
    if plant.platform_id in ("P1", "P2"):
        from pde_control.platform import A_RMS, Q_RMS

        return A_RMS, Q_RMS
    state_cov = np.asarray(plant.sigma0)
    feedback = np.asarray(plant.k_old)
    return (
        max(float(np.trace(feedback @ state_cov @ feedback.T) / len(feedback))**.5, 1e-12),
        max(float(np.trace(state_cov) / len(state_cov))**.5, 1e-12),
    )
