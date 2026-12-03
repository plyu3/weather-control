"""Step 5: the numbers quoted in the paper's text, from the saved runs and timing.json. Run it after the runs.

Each line names the result and its value, in the order of the paper: the runs without control, the main MPC and RL
runs, the Holton-Mass event of the control figure, MPC with other horizons and numbers of forecasts, the learning of
RL, the 20 RL training runs, and the computing times.

Output: printed, and saved to results/summary.txt (a few seconds). The saved file holds the paper's numbers, so after a
rerun you can compare yours with it, for example with git diff results/summary.txt.
Usage: python experiments/summarize_results.py
"""

import json
import os

import numpy as np

from weather_control.settings import DAY, MAIN_H, MAIN_M, MAIN_SEED
from weather_control.testbed import REPO, RUNS, Testbed, exits, free_run, perturbed_fraction, round_half_up

HORIZONS = {"l63": (10, 50, 100), "hm": (5, 10, 15)}
MEMBERS = {"l63": 50, "hm": 10}  # the horizon of the runs with M = 20 and 50 forecasts
SEEDS = range(1, 21)
TITLE = {"l63": "Lorenz-63", "hm": "Holton-Mass"}
SUMMARY = os.path.join(REPO, "results", "summary.txt")
LINES = []


def say(text):
    """Print one line of the summary and keep it for results/summary.txt."""
    print(text)
    LINES.append(text)


def load(name):
    return np.load(os.path.join(RUNS, name + ".npz"))


def scientific(x):
    """2.55e6 -> '2.6e+06': one decimal, halves rounded up, as in the figures."""
    mantissa, e = round_half_up(x)
    return f"{mantissa:.1f}e{e:+03d}"


def summary(testbed, run):
    """Exits, percentage of time steps outside, and percentage of time steps perturbed."""
    out = testbed.outside(run["regime"])
    perturbed = 100 * perturbed_fraction(run["perturbation"])
    return exits(out), 100 * out.mean(), perturbed


def free_test(name):
    """The run without control after the start of the test: the regime value after every model step."""
    free, first = free_run(name)
    return free[first + 1 :]


for name in ("l63", "hm"):
    testbed, unit = Testbed(name), "steps" if name == "l63" else "days"
    say(f"\n==== {TITLE[name]}")
    out = testbed.outside(free_test(name))
    say(f"no control: {exits(out)} exits, {100 * out.mean():.1f}% outside")

    mpc, rl = load(f"mpc_{name}_H{MAIN_H[name]}_M{MAIN_M}"), load(f"rl_{name}_s{MAIN_SEED}")
    for method, run in (("MPC", mpc), ("RL", rl)):
        n, outside, perturbed = summary(testbed, run)
        steps = "in the test" if method == "MPC" else "in training"
        say(
            f"{method} main run: {n} exits, {outside:.1f}% outside, {perturbed:.1f}% perturbed, "
            f"{scientific(float(run['model_steps']))} model steps {steps}"
        )

    if name == "hm":  # the event in panel d of the control figure, days 2,250-2,850 of the test
        free = free_test(name)
        window = slice(2_250 * DAY, 2_850 * DAY)
        low = [float(r[window].min()) for r in (free, mpc["regime"].astype(float), rl["regime"].astype(float))]
        say(f"days 2,250-2,850: lowest U30 {low[0]:.1f} without control, {low[1]:.1f} MPC, {low[2]:.1f} RL (m/s)")

    for H in HORIZONS[name]:
        run = load(f"mpc_{name}_H{H}_M{MAIN_M}")
        n, outside, perturbed = summary(testbed, run)
        searches = 100 * int(run["searches"]) / len(run["perturbation"])
        say(
            f"MPC H {H} {unit}, M {MAIN_M}: {n} exits, {outside:.1f}% outside, {scientific(float(run['model_steps']))} "
            f"model steps, GRAMPC at {searches:.1f}% of time steps"
        )
    for M in (20, 50):
        run = load(f"mpc_{name}_H{MEMBERS[name]}_M{M}")
        n, outside, _ = summary(testbed, run)
        say(
            f"MPC H {MEMBERS[name]} {unit}, M {M}: {n} exits, {outside:.1f}% outside, "
            f"{scientific(float(run['model_steps']))} model steps"
        )

    d = load(f"rl_{name}_s{MAIN_SEED}_updates")
    outside = np.array([100 * testbed.outside(r).mean() for r in d["update_regime"]])
    steps, perturbed = d["update_model_steps"], 100 * d["update_perturbed"]
    zero = outside == 0
    first = int(np.argmax(zero))
    last_leak = int(np.flatnonzero(~zero)[-1])
    say(
        f"RL learning: first policy with no time outside after update {first + 1} ({scientific(steps[first])} model "
        f"steps); last policy with time outside after update {last_leak + 1} ({scientific(steps[last_leak])}); "
        f"no time outside from update {last_leak + 2} ({scientific(steps[last_leak + 1])}) on"
    )
    relapse = np.flatnonzero(~zero[first:]) + first
    if len(relapse):
        say(
            f"RL learning: time outside again at updates {relapse[0] + 1}-{relapse[-1] + 1} "
            f"({scientific(steps[relapse[0]])}-{scientific(steps[relapse[-1]])} model steps), "
            f"{outside[relapse].min():.0f}-{outside[relapse].max():.0f}%"
        )
    after5 = exits(testbed.outside(d["update_regime"][4]))
    say(
        f"RL learning: after 5 updates ({scientific(steps[4])} model steps) {after5} exits; last policy "
        f"{perturbed[-1]:.1f}% perturbed"
    )

    runs = [summary(testbed, load(f"rl_{name}_s{seed}")) for seed in SEEDS]
    failed = [seed for seed, (n, _, _) in zip(SEEDS, runs) if n > 0]
    shares = [p for _, _, p in runs]
    say(
        f"RL seeds 1-20: {len(failed)} fail {failed}, perturbed {min(shares):.1f}-{max(shares):.1f}% "
        f"(median {np.median(shares):.1f}%)"
    )

with open(os.path.join(RUNS, "timing.json")) as f:
    t = json.load(f)
l63, hm = t["l63"], t["hm"]
say("\n==== Computing time (one thread)")
say(
    f"one model step: {1e6 * l63['model_step']:.3f} / {1e6 * hm['model_step']:.3f} us (x{hm['model_step'] / l63['model_step']:.0f})"
)
say(
    f"MPC per time step: {1e3 * l63['mpc']:.2f} ms per step / {1e3 * hm['mpc']:.0f} ms per day (x{hm['mpc'] / l63['mpc']:.0f})"
)
say(
    f"RL per time step: {1e6 * l63['rl']:.0f} us per step / {1e3 * hm['rl']:.2f} ms per day (x{hm['rl'] / l63['rl']:.1f})"
)
say(f"RL faster than MPC: x{l63['mpc'] / l63['rl']:.0f} / x{hm['mpc'] / hm['rl']:.0f}")
say(f"RL training: {l63['rl_training']:.1f} s / {hm['rl_training'] / 60:.1f} min")
say(f"same total time after: {l63['break_even_time_steps']:,.0f} steps / {hm['break_even_time_steps']:,.0f} days")

with open(SUMMARY, "w") as f:
    f.write("\n".join(LINES).lstrip("\n") + "\n")
