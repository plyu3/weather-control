"""MPC: at every time step, plan from the current state with an ensemble of forecasts and apply the first perturbation.

At every time step:
  1. Run M forecasts of H time steps without perturbations, each with its own noise. If they all stay in the target
     regime, do not perturb.
  2. Otherwise find a plan u_1, ..., u_H that lowers the cost J with GRAMPC v2.3 (Englert et al., 2019;
     csrc/grampc_problem.c). The perturbation at time step i is P u_i with |u_i| <= size. J is the mean over the
     forecasts of their summed distance below the threshold. All forecasts share the plan. GRAMPC starts from the
     previous plan, moved on by one time step, and uses projected gradient steps with the adjoint of the model, the
     explicit2 line search, at most 10 gradient iterations in each of at most 10 multiplier iterations, and its own
     estimate of the minimum penalty at each search. Its plan is brought back to the size limit.
  3. Apply P u_1 at full size, |u_1| = size, and drop the rest of the plan.

Cost, in model steps: M x H time steps for each check of the M forecasts, plus every forward model step inside GRAMPC
(the adjoint steps are not counted). GRAMPC runs on one thread, the checks on the threads given to MPC.
"""

import ctypes

import numpy as np

from .build import build_grampc
from .core import DOUBLE, DOUBLES, INT, CModel, f64, ptr

MARGIN = 1e-3  # a forecast stays in the regime if its regime value is at least threshold + MARGIN
MAX_REDRAWS = 5  # new noise for a forecast that blows up, at most this many times per time step

LIB = ctypes.CDLL(build_grampc())
LIB.solve.restype = None
# model, M, H, interval, state, noise, A, start plan, line search, gradient and multiplier iterations, gradient tolerance,
# minimum penalty, maximum line-search step, out: plan V, gradient, info (see csrc/grampc_problem.c)
LIB.solve.argtypes = [
    ctypes.POINTER(CModel),
    *[INT] * 3,
    *[DOUBLES] * 4,
    ctypes.c_char_p,
    INT,
    INT,
    *[DOUBLE] * 3,
    *[DOUBLES] * 3,
]

LINE_SEARCH, GRADIENT_ITERATIONS, MULTIPLIER_ITERATIONS, GRADIENT_TOL = b"explicit2", 10, 10, 1e-6
ESTIMATE_PENALTY = -1.0  # a negative minimum penalty: GRAMPC estimates it at each search


class ForecastBlowUp(FloatingPointError):
    """Some forecasts blew up; members holds their numbers."""

    def __init__(self, blown):
        self.members = np.flatnonzero(blown)
        super().__init__(f"forecasts {self.members.tolist()} blew up")


class MPC:
    """MPC with M forecasts of H time steps.

    P (D, 3) and size: the perturbations P u, |u| <= size. interval: model steps per time step.
    model_steps: used so far. searches: how often GRAMPC ran. failed: how often its plan was not finite (MPC then does
    not perturb)."""

    def __init__(self, model, M, H, P, size, interval, threads=1):
        self.model, self.M, self.H, self.P, self.size = model, M, H, np.asarray(P), size
        self.interval, self.threads = interval, threads
        self.A = f64(size * self.P)
        self.previous_plan = np.zeros((H, self.P.shape[1]))
        self.time_step = 0
        self.model_steps = 0
        self.searches, self.failed = 0, 0

    def choose(self, state):
        """The perturbation dx (D,) for the current state."""
        noise = np.stack([self._noise(m) for m in range(self.M)])
        for attempt in range(1, MAX_REDRAWS + 2):
            try:
                plan = self._plan(state, noise)
                break
            except ForecastBlowUp as error:
                if attempt > MAX_REDRAWS:
                    raise
                for m in error.members:
                    noise[m] = self._noise(m, attempt)
        self.previous_plan = np.vstack([plan[1:], np.zeros((1, plan.shape[1]))])
        self.time_step += 1
        u, norm = plan[0], np.linalg.norm(plan[0])
        return self.P @ (self.size * u / norm) if norm > 0 else np.zeros(len(self.P))

    def _noise(self, member, attempt=0):
        """Standard-normal noise of one forecast, (H x interval, 3). Its seed is set by the member (1, ..., M), the
        time step and the attempt, so it is new at every time step and repeats exactly in a new run."""
        key = (1 + int(member), 0, self.time_step) + ((attempt,) if attempt else ())
        return np.random.default_rng(np.random.SeedSequence(key)).standard_normal((self.H * self.interval, 3))

    def _check(self, state, noise):
        """Run the M forecasts without perturbations; True if they all stay in the target regime."""
        dx = np.zeros((self.H * self.interval, len(self.P)))
        _, _, regime, blown = self.model.distance_and_gradient(state, dx, noise, self.threads, False)
        self.model_steps += self.M * self.H * self.interval
        if blown.any():
            raise ForecastBlowUp(blown)
        return np.all(regime >= self.model.threshold + MARGIN)

    def _bounded(self, plan):
        """The plan with every |u_i| <= size."""
        norm = np.linalg.norm(plan, axis=1, keepdims=True)
        return plan * np.minimum(1.0, self.size / np.maximum(norm, 1e-300))

    def _plan(self, state, noise):
        zero = np.zeros_like(self.previous_plan)
        if self._check(state, noise):
            return zero
        V, grad, info = np.zeros_like(self.previous_plan), np.zeros_like(self.previous_plan), np.zeros(8)
        start = f64(self._bounded(self.previous_plan) / self.size)
        LIB.solve(
            ctypes.byref(self.model.c),
            self.M,
            self.H,
            self.interval,
            ptr(f64(state)),
            ptr(f64(noise)),
            ptr(self.A),
            ptr(start),
            LINE_SEARCH,
            GRADIENT_ITERATIONS,
            MULTIPLIER_ITERATIONS,
            GRADIENT_TOL,
            ESTIMATE_PENALTY,
            0.0,
            ptr(V),
            ptr(grad),
            ptr(info),
        )
        self.searches += 1
        self.model_steps += int(info[4])  # forward model steps of all forecasts inside GRAMPC
        plan = self._bounded(self.size * V)
        if not np.all(np.isfinite(plan)):
            self.failed += 1
            return zero
        return plan
