"""Periodic Fourier-Galerkin Burgers and KS with a held distributed input."""

from dataclasses import asdict, dataclass

import numpy as np

from pde_control.e3.l4.platform import _phi_functions
from pde_control.platform import cost_matrix, dlqr, radius

@dataclass(frozen=True)
class PeriodicSpec:
    platform: str
    equation: str
    length: float
    points: int
    dt: float
    substeps: int
    viscosity: float
    actuator_count: int
    actuator_width: float
    action_weight: float
    initial_rms: float
    initial_bandwidth: float
    old_gain_fraction: float

SPECS = {
    "P3": PeriodicSpec("P3", "burgers", 2 * np.pi, 64, .1, 2, .1, 4, .4, .025, .6, 3., .42),
    "P4": PeriodicSpec("P4", "ks", 22., 64, .25, 4, 1., 8, .8, .04, .85, 3., .62),
}

@dataclass(frozen=True)
class Coefficients:
    exp: object
    half_exp: object
    force: object
    half_force: object
    quadratic_multiplier: object
    cutoff: object
    half_nonlinear: object
    rk1: object
    rk2: object
    rk3: object

def _etdrk4_step(state, action, constants, substeps, rfft, irfft):
    # Evolve the smooth linear dynamics and the held forcing exactly at each
    # stage. Products use the strict two-thirds truncation to prevent aliasing.
    def nonlinear(spectrum):
        filtered = irfft(spectrum * constants.cutoff)
        return constants.quadratic_multiplier * rfft(filtered * filtered)

    spectrum = rfft(state)
    forcing = action @ constants.force.T
    half_forcing = action @ constants.half_force.T
    for _ in range(substeps):
        start = nonlinear(spectrum)
        halfway = constants.half_exp * spectrum + half_forcing
        first = halfway + constants.half_nonlinear * start
        first_nl = nonlinear(first)
        second = halfway + constants.half_nonlinear * first_nl
        second_nl = nonlinear(second)
        last = constants.half_exp * first + half_forcing + constants.half_nonlinear * (2 * second_nl - start)
        spectrum = (constants.exp * spectrum + forcing + constants.rk1 * start
                    + constants.rk2 * (first_nl + second_nl) + constants.rk3 * nonlinear(last))
    return irfft(spectrum)

class PeriodicPlatform:
    """Float64 NumPy truth step and matched differentiable Torch step.

    The state is the physical field at equally spaced points on a half-open
    periodic grid. The input is a row vector of individual actuator amplitudes.
    """

    def __init__(self, spec, *, admitted_feedback=None):
        self.spec = spec
        self.platform_id = spec.platform
        self.old_attempt = 1
        self.dt = spec.dt
        self.x = spec.length * np.arange(spec.points) / spec.points
        self.S = np.eye(spec.points)
        self.Q = self.S / spec.points
        self.R = np.eye(spec.actuator_count) * spec.action_weight
        self.actuator_centers = spec.length * np.arange(spec.actuator_count) / spec.actuator_count
        offset = self.x[:, None] - self.actuator_centers
        distance = np.remainder(offset + spec.length / 2, spec.length) - spec.length / 2
        self.actuators = np.exp(-.5 * (distance / spec.actuator_width) ** 2)
        self.wave_numbers = 2 * np.pi * np.fft.rfftfreq(spec.points, d=spec.length / spec.points)
        if spec.equation == "burgers":
            self.linear_rates = -spec.viscosity * self.wave_numbers**2
        elif spec.equation == "ks":
            self.linear_rates = self.wave_numbers**2 - self.wave_numbers**4
        else:
            raise ValueError("Unsupported periodic PDE")
        self._actuator_spectrum = np.fft.rfft(self.actuators, axis=0)
        self._constants = self._coefficients(spec.substeps)
        exp = np.exp(spec.dt * self.linear_rates)
        phi1, _, _ = _phi_functions(spec.dt * self.linear_rates)
        self.phi = np.fft.irfft(np.fft.rfft(self.S, axis=0) * exp[:, None], n=spec.points, axis=0)
        self.gamma = np.fft.irfft(self._actuator_spectrum * (spec.dt * phi1)[:, None], n=spec.points, axis=0)
        self._covariance_factor = self._initial_factor()
        self.sigma0 = self._covariance_factor @ self._covariance_factor.T
        if admitted_feedback is None:
            self.k_star = dlqr(self.phi, self.gamma, self.Q, self.R)
            self.default_old_gain = self.spec.old_gain_fraction * self.k_star
            self.k_old = self.default_old_gain.copy()
            self.old_selected_gain_fraction = spec.old_gain_fraction
            self.old_linear_search = None
        else:
            initial_gain, old_gain, receipt = admitted_feedback
            self.k_star = None
            self.default_old_gain, self.k_old = initial_gain.copy(), old_gain.copy()
            self.old_attempt = receipt["old_attempt"]
            self.old_selected_gain_fraction = receipt["specification"]["selected_old_gain_fraction"]
            self.old_correction_reason = receipt["old_correction"]
            self.old_linear_search = receipt["old_linearized_correction_search"]

    def _coefficients(self, substeps):
        h = self.spec.dt / substeps
        z = h * self.linear_rates
        p1, p2, p3 = _phi_functions(z)
        p1_half = _phi_functions(z / 2)[0] * h / 2
        cutoff = 3 * np.arange(len(z)) < self.spec.points
        return Coefficients(
            np.exp(z), np.exp(z / 2), self._actuator_spectrum * (h * p1)[:, None],
            self._actuator_spectrum * p1_half[:, None], -.5j * self.wave_numbers * cutoff,
            cutoff, p1_half, h * (p1 - 3 * p2 + 4 * p3), h * (2 * p2 - 4 * p3), h * (4 * p3 - p2),
        )

    def _initial_factor(self):
        n = self.spec.points
        modes = np.arange(n // 2 + 1)
        eigenvalues = (1 + (modes / self.spec.initial_bandwidth)**2)**-3.
        if self.platform_id == "P4":
            # KS starts include field amplitudes at the unstable wavelengths.
            # Downweight the conserved mean in the unforced PDE.
            eigenvalues[0] *= .04
        mean_variance = (2 * eigenvalues.sum() - eigenvalues[0] - eigenvalues[-1]) / n
        eigenvalues *= self.spec.initial_rms**2 / mean_variance
        return np.fft.irfft(np.fft.rfft(self.S, axis=0) * np.sqrt(eigenvalues[:, None]), n=n, axis=0)

    @property
    def specification(self):
        return {**asdict(self.spec), "coordinates": "periodic_grid_values",
                "gaussian_kernel": "exp(-0.5 * (shortest_periodic_distance / width)**2)",
                "integrator": "held-input Fourier ETDRK4, strict two-thirds nonlinear cutoff",
                "old_controller": "scaled full-state origin-linearized DARE gain",
                "old_attempt": self.old_attempt, "selected_old_gain_fraction": self.old_selected_gain_fraction,
                "old_correction_reason": getattr(self, "old_correction_reason", None)}

    def initial_states(self, rng, count):
        return rng.standard_normal((count, self.spec.points)) @ self._covariance_factor.T

    def true_step(self, q, a, *, refined_substeps=None):
        q = np.asarray(q, dtype=np.float64)
        a = np.asarray(a, dtype=np.complex128)
        substeps = self.spec.substeps if refined_substeps is None else refined_substeps
        if type(substeps) is not int or substeps < 1:
            raise ValueError("Expected a positive integer step count")
        centers = self._constants if substeps == self.spec.substeps else self._coefficients(substeps)

        def inverse(spectrum):
            return np.fft.irfft(spectrum, n=self.spec.points, axis=-1)

        with np.errstate(over="ignore", invalid="ignore"):
            return _etdrk4_step(q, a, centers, substeps, np.fft.rfft, inverse)

    def differentiable(self, *, device="cpu", dtype=None):
        import torch

        dtype = torch.float64 if dtype is None else dtype
        complex_dtype = {torch.float32: torch.complex64, torch.float64: torch.complex128}[dtype]
        buffers = {
            key: torch.as_tensor(value, dtype=complex_dtype if np.iscomplexobj(value) else dtype, device=device)
            for key, value in vars(self._constants).items()
        }
        constants = Coefficients(**buffers)

        def inverse(spectrum):
            return torch.fft.irfft(spectrum, n=self.spec.points, dim=-1)

        def forward(q, a):
            return _etdrk4_step(q, a.to(dtype=complex_dtype), constants, self.spec.substeps,
                                torch.fft.rfft, inverse)

        return forward

def _conservative_correction(plant):
    """Use origin-linearized costs to select a conservative periodic baseline."""
    def expected_cost(gain):
        value = cost_matrix(plant.phi, plant.gamma, plant.Q, plant.R, gain)
        return float(np.trace(value @ plant.sigma0))

    optimal = expected_cost(plant.k_star)
    trials = []
    for percentage in range(round(100 * plant.spec.old_gain_fraction) - 1, 19, -1):
        fraction = percentage / 100
        gain = fraction * plant.k_star
        pole = radius(plant.phi + plant.gamma @ gain)
        eligible_radius = pole <= .985
        expected = expected_cost(gain) if pole < 1. else None
        space = (expected - optimal) / optimal if expected is not None else None
        trials.append({"fraction": fraction, "origin_radius": pole, "linearized_old_expected_cost": expected,
                       "linearized_improvement_space": space,
                       "eligible": bool(eligible_radius and space is not None and space >= .65)})
    eligible = [trial for trial in trials if trial["eligible"]]
    if not eligible:
        raise ValueError("No correction meets both approved linearized selection targets")
    best = eligible[0]
    return best["fraction"], {"linearized_full_LQR_cost": optimal, "target_relative_space": .65,
                              "radius_limit": .985, "candidates": trials, "chosen": best}

def apply_old_correction(plant, reason):
    """Build the one revised baseline allowed by the pre-registration gate."""
    if plant.old_attempt != 1:
        raise ValueError("Only the first controller can receive a correction")
    if reason == "unstable":
        fraction = {"P3": .68, "P4": .83}[plant.platform_id]
    elif reason == "insufficient_improvement_space":
        fraction, plant.old_linear_search = _conservative_correction(plant)
    else:
        raise ValueError("Unknown old-control gate failure")
    # The excitation, standard-data action scale, and initial distributions
    # stay bound to the initial platform conventions after a gain revision.
    plant.k_old = plant.k_star * fraction
    plant.old_selected_gain_fraction = fraction
    plant.old_attempt = 2
    plant.old_correction_reason = reason
    return plant
