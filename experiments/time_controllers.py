"""Wall-clock time of one model step, MPC and RL on one thread. Run it on its own, on a computer that is doing nothing else.

In each round, for both models:
  model_step    one model step without control (median of 5 runs of many steps)
  mpc           MPC with the main settings (Lorenz-63 H 100, Holton-Mass H 15, M 10) over the whole test, per time step
  rl            the trained policy of seed 10 over the whole test, per time step
  rl_training   the training of seed 10, from just before the data are loaded, k-means included
Every time includes the model steps of the system. The paper's times are the mean of two rounds. Training RL takes as
long as it saves after break_even_time_steps = rl_training / (mpc - rl) time steps of control.

Output: results/runs/timing.json, in seconds.
Usage: python experiments/time_controllers.py   (about 45 minutes for two rounds)
       python experiments/time_controllers.py --rounds 1 --time-steps 200 --out /tmp/timing.json   (a quick check)
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

from weather_control.core import Model
from weather_control.settings import MAIN_H, MAIN_M, MAIN_SEED
from weather_control.testbed import DATA, RUNS

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_STEPS = {"l63": 2_000_000, "hm": 200_000}  # model steps per timing of one model step

parser = argparse.ArgumentParser(description="Time one model step, MPC and RL on one thread.")
parser.add_argument("--rounds", type=int, default=2, help="rounds to average (default 2, as in the paper)")
parser.add_argument("--time-steps", type=int, default=None, help="run MPC only over the first time steps (a check)")
parser.add_argument("--out", default=os.path.join(RUNS, "timing.json"), help="output file")
args = parser.parse_args()


def time_model_step(name):
    """Seconds per model step, without control, from a state of the run without control."""
    model, steps = Model(name), MODEL_STEPS[name]
    if name == "l63":
        state = np.load(os.path.join(DATA, "lorenz63.npz"))["states"][0]
    else:
        state = np.load(os.path.join(DATA, "holton_mass.npz"))["test_start_state"]
    noise = np.random.default_rng(0).standard_normal((steps, 3))
    model.run(state, 1000, noise[:1000])  # warm up
    times = []
    for _ in range(5):
        begin = time.perf_counter()
        model.run(state, steps, noise)
        times.append((time.perf_counter() - begin) / steps)
    return float(np.median(times))


def run(script, model, out, *options):
    subprocess.run([sys.executable, os.path.join(HERE, script), "--model", model, "--out", out, *options], check=True)
    return np.load(out + ".npz")


rounds = []
with tempfile.TemporaryDirectory() as folder:
    for _ in range(args.rounds):
        times = {}
        for model in ("l63", "hm"):
            out = os.path.join(folder, model)
            mpc_options = ["--H", str(MAIN_H[model]), "--M", str(MAIN_M), "--threads", "1"]
            if args.time_steps:
                mpc_options += ["--time-steps", str(args.time_steps)]
            r = run("run_mpc.py", model, out, *mpc_options)
            mpc = float(r["seconds"]) / len(r["perturbation"])
            r = run("run_rl.py", model, out, "--seed", str(MAIN_SEED))
            rl, training = float(r["test_seconds"]) / len(r["perturbation"]), float(r["training_seconds"])
            times[model] = dict(model_step=time_model_step(model), mpc=mpc, rl=rl, rl_training=training)
        rounds.append(times)

timing = {}
for model in ("l63", "hm"):
    mean = {key: float(np.mean([r[model][key] for r in rounds])) for key in rounds[0][model]}
    mean["break_even_time_steps"] = mean["rl_training"] / (mean["mpc"] - mean["rl"])
    mean["note"] = f"mean of {args.rounds} one-thread rounds, {time.strftime('%Y-%m-%d')}"
    timing[model] = mean
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w") as f:
    json.dump(timing, f, indent=1)
print(json.dumps(timing, indent=1))
