"""Testbed: a model with its data, and the test run that MPC and RL share."""

import os

import numpy as np

from .core import Model
from .settings import DAY, HM_SEED, N_PATTERNS

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA, RUNS = os.path.join(REPO, "data"), os.path.join(REPO, "results", "runs")


class Testbed:
    """Lorenz-63 ("l63") or Holton-Mass ("hm"). Reads the files written by experiments/make_data.py.

    interval          model steps per time step (one decision): 1 or 100 (a day)
    P                 (D, 3); a perturbation is P u. Holton-Mass: the leading patterns of the forecast uncertainty B
                      times their standard deviations. Lorenz-63: 0.1 I, since B = 0.01 I.
    training_states   the states of the run without control in the training period, one per time step
    start, forcing    the system at the start of the test, and its forcing (None: Lorenz-63's system has no noise)
    time_steps        the length of the test (10,000)"""

    __test__ = False  # not a pytest test class

    def __init__(self, name):
        self.name, self.model = name, Model(name)
        if name == "l63":
            d = np.load(os.path.join(DATA, "lorenz63.npz"))
            k = int(d["test_start_index"])
            self.interval, self.P = 1, 0.1 * np.eye(3)
            self.training_states, self.start, self.forcing = d["states"][: k + 1], d["states"][k], None
            self.time_steps = len(d["states"]) - 1 - k
        else:
            d = np.load(os.path.join(DATA, "holton_mass.npz"))
            b = np.load(os.path.join(DATA, "B_holton_mass.npz"))
            self.interval = DAY
            self.P = b["eigenvectors"][:, :N_PATTERNS] * np.sqrt(b["eigenvalues"][:N_PATTERNS])[None, :]
            self.training_states = d["training_states"].astype(float)
            self.start = d["test_start_state"]
            steps, first = len(d["u30"]) - 1, int(d["test_start_index"])
            self.forcing = np.random.default_rng(HM_SEED).standard_normal((steps, 3))[first:]
            self.time_steps = (steps - first) // DAY

    def run_test(self, choose, time_steps=None):
        """Control the system over the test. At every time step, choose(state) returns the perturbation dx (D,), which
        is added at the first model step of the time step.

        Returns the regime value after every model step and the perturbations (time steps, D)."""
        T, n = time_steps or self.time_steps, self.interval
        regime, perturbation = np.zeros(T * n), np.zeros((T, self.model.D))
        x = self.start.copy()
        for t in range(T):
            xi = None if self.forcing is None else self.forcing[t * n : (t + 1) * n]
            perturbation[t] = choose(x)
            x = self.model.step(x, perturbation[t], None if xi is None else xi[0])
            regime[t * n] = self.model.regime(x)
            if n > 1:
                x, regime[t * n + 1 : (t + 1) * n], _ = self.model.run(x, n - 1, xi[1:])
        return regime if n == 1 else regime.astype(np.float32), perturbation

    def outside(self, regime):
        """Outside the target regime or not, at every time step (Holton-Mass: at the end of each day)."""
        return outside(regime, self.interval, self.model.threshold)


def free_run(name):
    """The run without control of "l63" or "hm": the regime value (X or U30) at every model step, from the start of the
    run, and the model step at which the test starts."""
    if name == "l63":
        d = np.load(os.path.join(DATA, "lorenz63.npz"))
        free = d["states"][:, 0]
    else:
        d = np.load(os.path.join(DATA, "holton_mass.npz"))
        free = d["u30"].astype(float)
    return free, int(d["test_start_index"])


def outside(regime, interval, threshold):
    """Outside the target regime or not, at every time step. regime: the regime value after every model step.
    interval: model steps per time step; the value at the end of each time step counts."""
    return np.asarray(regime, float)[interval - 1 :: interval] < threshold


def exits(outside):
    """How many times a run leaves the target regime; outside (T,): outside or not at every time step."""
    return int(np.sum(outside[1:] & ~outside[:-1]) + outside[0])


def perturbed_fraction(perturbation):
    """The fraction of time steps with a perturbation; perturbation (T, D)."""
    return float(np.any(np.asarray(perturbation) != 0, axis=1).mean())


def round_half_up(x):
    """x > 0 with one decimal in scientific notation, halves rounded up: 2.55e6 -> (2.6, 6)."""
    e = int(np.floor(np.log10(x)))
    return np.floor(x / 10**e * 10 + 0.5 + 1e-9) / 10, e
