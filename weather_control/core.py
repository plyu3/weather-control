"""Model: the C code (csrc/rc_core.c) called from Python."""

import ctypes

import numpy as np

from .build import build
from .models import make_holton_mass_parameters
from .settings import DT, HM_THRESHOLD, L63_NOISE, L63_THRESHOLD

DOUBLES = ctypes.POINTER(ctypes.c_double)
INT, DOUBLE, LONG = ctypes.c_int, ctypes.c_double, ctypes.c_long
BLOW_UP_COST = 1e5  # the cost of an RL episode that blows up


class CModel(ctypes.Structure):
    _fields_ = [
        ("model", INT),
        ("D", INT),
        ("h", DOUBLE),
        ("noise_scale", DOUBLE),
        ("threshold", DOUBLE),
        ("regime_scale", DOUBLE),
        ("regime_index", INT),
        ("Fn", DOUBLES),
    ]


MODEL = ctypes.POINTER(CModel)
LIB = ctypes.CDLL(build())
LIB.rc_distance_gradient.restype = DOUBLE
LIB.rc_distance_gradient.argtypes = [MODEL, INT, INT] + [DOUBLES] * 5 + [ctypes.POINTER(INT), INT]
LIB.rc_episodes.argtypes = (
    [MODEL, INT, INT, INT] + [DOUBLES] * 5 + [INT, DOUBLES, DOUBLES, INT, DOUBLES, DOUBLE, DOUBLE, DOUBLE, DOUBLES, INT]
)
LIB.rc_step.argtypes = [MODEL] + [DOUBLES] * 4
LIB.rc_run.argtypes = [MODEL, DOUBLES, LONG, DOUBLES, DOUBLES, INT, DOUBLES]
LIB.rc_forward.argtypes = [MODEL, INT, INT, DOUBLES, DOUBLES, INT]


def f64(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def ptr(a):
    return None if a is None else a.ctypes.data_as(DOUBLES)


class Model:
    """Lorenz-63 ("l63", D = 3 variables) or Holton-Mass ("hm", D = 75), integrated by RK4 with model step DT.

    The regime value is X or U30 (m/s), and the target regime is regime value >= threshold. xi is standard-normal
    noise (3 values per model step); without it, a step is noise-free."""

    def __init__(self, name):
        if name == "l63":
            code, self.D, self.threshold, index, scale = 0, 3, L63_THRESHOLD, 0, 1.0
            noise, forcing = L63_NOISE * np.sqrt(DT), np.eye(3)
        elif name == "hm":
            p = make_holton_mass_parameters()
            code, self.D, self.threshold = 1, 75, HM_THRESHOLD
            index, scale = 2 * p.levels + p.reference_level, float(p.wind_scale)
            noise, forcing = np.sqrt(DT), p.forcing_matrix
        else:
            raise ValueError(f"name must be 'l63' or 'hm', got {name!r}")
        self.name, self._forcing = name, f64(forcing)  # keep the array: the C struct points to it
        self.c = CModel(code, self.D, DT, noise, self.threshold, scale, index, ptr(self._forcing))

    def regime(self, states):
        """The regime value of states (..., D)."""
        return np.asarray(states)[..., self.c.regime_index] * self.c.regime_scale

    def step(self, state, dx=None, xi=None):
        """The state after one model step, with the perturbation dx (D,) added first."""
        out = np.zeros(self.D)
        dx, xi = None if dx is None else f64(dx), None if xi is None else f64(xi)
        LIB.rc_step(ctypes.byref(self.c), ptr(f64(state)), ptr(dx), ptr(xi), ptr(out))
        return out

    def run(self, state, steps, xi=None, stride=0):
        """A run without control. Returns the last state, the regime value after every step (steps,), and the state
        after every `stride` steps (steps // stride, D)."""
        s, reg = f64(state).copy(), np.zeros(steps)
        states = np.zeros((steps // stride if stride else 0, self.D))
        xi = None if xi is None else f64(xi)
        LIB.rc_run(ctypes.byref(self.c), ptr(s), steps, ptr(xi), ptr(reg), stride, ptr(states) if stride else None)
        return s, reg, states

    def forward(self, states, xi, threads=1):
        """The states (n, D) after xi.shape[1] model steps, each with its own noise xi (n, steps, 3)."""
        s, xi = f64(states).copy(), f64(xi)
        LIB.rc_forward(ctypes.byref(self.c), len(s), xi.shape[1], ptr(s), ptr(xi), threads)
        return s

    def distance_and_gradient(self, state, plan, noise, threads=1, gradient=True):
        """M forecasts of H model steps from `state`, with the perturbations plan (H, D) and noise (M, H, 3).

        Returns the mean over the forecasts of their summed distance below the threshold, its gradient (H, D) in the
        plan (None if gradient is False, which skips the adjoint), the regime values (M, H), and which forecasts blew
        up (M,)."""
        noise, plan = f64(noise), f64(plan)
        M, H = noise.shape[:2]
        grad = np.zeros((H, self.D)) if gradient else None
        reg, blown = np.zeros((M, H)), np.zeros(M, dtype=np.int32)
        distance = LIB.rc_distance_gradient(
            ctypes.byref(self.c),
            M,
            H,
            ptr(f64(state)),
            ptr(plan),
            ptr(noise),
            ptr(grad),
            ptr(reg),
            blown.ctypes.data_as(ctypes.POINTER(INT)),
            threads,
        )
        return distance, grad, reg, blown.astype(bool)

    def episodes(self, policy, theta, starts, steps, interval, xi, perturbation_cost=0.0, threads=1):
        """Episodes of the RL policy (rl.Policy), each with its own parameters theta (n, K, r + 1), from starts (n, D).

        interval: model steps per time step. xi: (n, steps, 3) or None. Returns each episode's cost (n,) (distance
        below the threshold, plus perturbation_cost per perturbation) and its last state (n, D)."""
        s, theta, PT = f64(starts).copy(), f64(theta), f64(policy.P.T)
        n, K, k = len(s), theta.shape[1], theta.shape[2] - 1
        cost = np.zeros(n)
        xi = None if xi is None else f64(xi)
        f = policy.features
        LIB.rc_episodes(
            ctypes.byref(self.c),
            n,
            steps,
            interval,
            ptr(s),
            ptr(xi),
            ptr(f64(f.mean)),
            ptr(f64(f.std)),
            ptr(f64(f.centres)),
            K,
            ptr(f64(f.width)),
            ptr(theta),
            k,
            ptr(PT),
            policy.size,
            perturbation_cost,
            BLOW_UP_COST,
            ptr(cost),
            threads,
        )
        return cost, s
