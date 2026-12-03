"""Fast tests (about 30 seconds). The last two need the data: python experiments/make_data.py."""

import os
import subprocess
import sys

import numpy as np
import pytest

from weather_control.core import Model
from weather_control.models import (
    holton_mass_tendency,
    lorenz63_tendency,
    make_holton_mass_parameters,
    runge_kutta_step,
)
from weather_control.settings import DT, HM_X0, L63_X0
from weather_control.testbed import DATA, REPO, Testbed, exits


def test_lorenz63_c_step_matches_python():
    m, x = Model("l63"), L63_X0.copy()
    for _ in range(100):
        expected = runge_kutta_step(lorenz63_tendency, x, DT)
        x = m.step(x)
        np.testing.assert_allclose(x, expected, rtol=1e-12, atol=1e-12)


def test_holton_mass_c_step_matches_python():
    m, p = Model("hm"), make_holton_mass_parameters()
    x = HM_X0 + 0.1 * np.random.default_rng(0).standard_normal(75)
    for _ in range(20):
        expected = runge_kutta_step(lambda s: holton_mass_tendency(p, s), x, DT)
        x = m.step(x)
        np.testing.assert_allclose(x, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", ["l63", "hm"])
def test_mpc_gradient_matches_finite_differences(name):
    m, rng = Model(name), np.random.default_rng(1)
    if name == "l63":
        x, H = np.array([-0.5, 1.0, 20.0]), 50  # near X = 0, so forecasts leave the target regime
    else:
        x, H = HM_X0 + 0.05 * rng.standard_normal(75), 300
        x[50:] *= 0.3  # a weak vortex, below the threshold
    noise = rng.standard_normal((4, H, 3))
    plan, direction = 0.01 * rng.standard_normal((H, m.D)), rng.standard_normal((H, m.D))
    cost, gradient, _, blown = m.distance_and_gradient(x, plan, noise)
    assert not blown.any() and cost > 0
    eps = 1e-6
    plus, minus = (m.distance_and_gradient(x, plan + e * direction, noise)[0] for e in (eps, -eps))
    np.testing.assert_allclose((plus - minus) / (2 * eps), np.sum(gradient * direction), rtol=1e-4)


# Another processor or compiler can change the last digits, so these two tests allow small differences.
@pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "lorenz63.npz")), reason="needs experiments/make_data.py")
@pytest.mark.parametrize(
    "script, args, perturbed, model_steps",
    [
        ("run_mpc.py", ["--H", "100", "--M", "10"], 0.462, 230_446_000),
        ("run_rl.py", ["--seed", "10"], 0.428, 2_550_000),
    ],
)
def test_paper_run_prevents_every_exit(tmp_path, script, args, perturbed, model_steps):
    out = str(tmp_path / "run")
    script = os.path.join(REPO, "experiments", script)
    subprocess.run([sys.executable, script, "--model", "l63", "--out", out, *args], check=True)
    r = np.load(out + ".npz")
    assert exits(Testbed("l63").outside(r["regime"])) == 0
    assert abs(np.any(r["perturbation"] != 0, axis=1).mean() - perturbed) < 0.03
    assert abs(float(r["model_steps"]) / model_steps - 1) < 0.02
