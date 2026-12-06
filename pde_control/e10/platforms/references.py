"""Matched truth references, timing prefixes and platform admission assembly."""

from pde_control.e10.controllers import DPCSpec, MPCSpec

def inputs(plant, method, terminal_name, *, mpc_profile="initial"):
    choices = {"fixed5Q": (5. * plant.Q, 50, 15), "long_no_terminal": (None, 75, 25)}
    if terminal_name not in choices:
        raise ValueError("Historical fitted-terminal fallback requires a matched manager input")
    terminal, dpc_horizon, mpc_horizon = choices[terminal_name]
    if mpc_profile == "p1_revision":
        if plant.platform_id != "P1" or method != "MPC":
            raise ValueError("The single MPC optimization revision applies only to P1")
        return terminal, MPCSpec(horizon=mpc_horizon, eta=.10, iterations=96)
    if mpc_profile != "initial":
        raise ValueError("Unknown MPC optimization profile")
    specification = DPCSpec(horizon=dpc_horizon) if method == "DPC" else MPCSpec(horizon=mpc_horizon)
    return terminal, specification
