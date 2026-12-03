"""Step 1: the runs without control, and the forecast uncertainty B. Writes four files to data/ (about 3 seconds).

data/lorenz63.npz      states (15,001, 3) at every model step, for 150 time units from L63_X0
data/holton_mass.npz   u30 (1,500,001, float32) at every model step, for 15,000 days from HM_X0; training_states
                       (5,001, 75, float32), one per day; test_start_state (75), the exact state at day 5,000.
                       The noise of model step k is row k of np.random.default_rng(HM_SEED).standard_normal((steps, 3)).
                       Both files: test_start_index, the model step at which the test starts.
data/B_<model>.npz     B, the covariance of the forecast error over one time step, with its eigenvalues and
                       eigenvectors (largest first). From each of many training states, run 20 forecasts that differ
                       only in their noise. B is the mean of e e^T, where e is a forecast minus the mean of its 20
                       forecasts (divided by 19, not 20).
Usage: python experiments/make_data.py
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # the same last digits on every run
import numpy as np

from weather_control import settings as s
from weather_control.core import Model
from weather_control.testbed import DATA

CHUNK = 10_000  # Holton-Mass model steps per call, to limit the memory
B_SEED, MEMBERS = 2026, 20
B_EVERY = {"l63": 10, "hm": 1_000}  # one forecast start every this many model steps of the training period


def lorenz63():
    """The run without control; returns its training states at every model step."""
    steps, first = round(s.L63_LENGTH / s.DT), round(s.L63_TRAIN_END / s.DT)
    _, _, states = Model("l63").run(s.L63_X0, steps, stride=1)
    states = np.vstack([s.L63_X0, states])
    np.savez(os.path.join(DATA, "lorenz63.npz"), states=states, test_start_index=first)
    report("Lorenz-63", states[:, 0] < s.L63_THRESHOLD, first)
    return states[: first + 1]


def holton_mass():
    """The run without control; returns its training states at every B_EVERY-th model step."""
    m = Model("hm")
    if np.abs(m.step(s.HM_X0) - s.HM_X0).max() >= 1e-12:
        raise ValueError("HM_X0 in weather_control/settings.py is not a fixed point of the noise-free model")
    steps, first = s.HM_LENGTH * s.DAY, s.HM_TRAIN_END * s.DAY
    noise = np.random.default_rng(s.HM_SEED).standard_normal((steps, 3))
    x, u30, daily, starts = s.HM_X0.copy(), [[m.regime(s.HM_X0)]], [s.HM_X0[None]], [s.HM_X0[None]]
    for k in range(0, steps, CHUNK):
        x, regime, states = m.run(x, CHUNK, noise[k : k + CHUNK], stride=1)
        u30.append(regime)
        if k < first:
            daily.append(states[s.DAY - 1 :: s.DAY])
            starts.append(states[B_EVERY["hm"] - 1 :: B_EVERY["hm"]])
        if k + CHUNK == first:
            test_start_state = x.copy()
    u30 = np.concatenate(u30)
    np.savez(
        os.path.join(DATA, "holton_mass.npz"),
        u30=u30.astype(np.float32),
        training_states=np.vstack(daily).astype(np.float32),
        test_start_state=test_start_state,
        test_start_index=first,
    )
    report("Holton-Mass", u30[:: s.DAY] < s.HM_THRESHOLD, s.HM_TRAIN_END)
    return np.vstack(starts)


def forecast_uncertainty(name, starts, steps, filename):
    """B from forecasts of `steps` model steps (one time step) from each state in `starts`."""
    n, D = starts.shape
    noise = np.random.default_rng(B_SEED).standard_normal((n * MEMBERS, steps, 3))
    ends = Model(name).forward(np.repeat(starts, MEMBERS, axis=0), noise, threads=4).reshape(n, MEMBERS, D)
    error = ends - ends.mean(1, keepdims=True)
    B = np.einsum("nmi,nmj->ij", error, error) / (n * (MEMBERS - 1))
    values, vectors = np.linalg.eigh(B)
    np.savez(os.path.join(DATA, filename), B=B, eigenvalues=values[::-1], eigenvectors=vectors[:, ::-1])
    print(f"{filename}: {n} starts, the 3 leading patterns hold {values[-3:].sum() / values.sum():.1%} of the variance")


def report(name, outside, first):
    for period, o in (("training", outside[1 : first + 1]), ("test", outside[first + 1 :])):
        print(f"{name}, {period} without control: outside the target regime {o.mean():.1%} of the time steps")


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    l63_states, hm_states = lorenz63(), holton_mass()
    # the last state of the training period is not a start: its forecast would end after the period
    forecast_uncertainty("l63", l63_states[:: B_EVERY["l63"]][:-1], 1, "B_lorenz63.npz")
    forecast_uncertainty("hm", hm_states[:-1], s.DAY, "B_holton_mass.npz")
