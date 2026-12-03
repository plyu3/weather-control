"""Run MPC on the test (method: weather_control/mpc.py, with GRAMPC v2.3 as the search).

Usage: python experiments/run_mpc.py --model l63
       python experiments/run_mpc.py --model hm
       python experiments/run_mpc.py --model l63 --H 50 --M 20
H is the forecast horizon in time steps (Lorenz-63: 0.01 time units, Holton-Mass: days) and M the number of forecasts.
The defaults are the settings of the main text: H 100, M 10 and 1 thread for Lorenz-63, and H 15, M 10 and 2 threads
for Holton-Mass. Another number of threads can change the last digits.

Output: results/runs/mpc_grampc_<model>_H<H>_M<M>.npz with regime (X or U30 after every model step), perturbation (one
per time step, zeros where MPC does not perturb), model_steps, searches and failed (see weather_control/mpc.py),
seconds and threads.
"""

import argparse
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from weather_control.mpc import MPC
from weather_control.settings import ALPHA
from weather_control.testbed import RUNS, Testbed, exits

DEFAULT_H = {"l63": 100, "hm": 15}
DEFAULT_THREADS = {"l63": 1, "hm": 2}

parser = argparse.ArgumentParser(description="Run MPC on the test of one model.")
parser.add_argument("--model", choices=("l63", "hm"), required=True, help="Lorenz-63 or Holton-Mass")
parser.add_argument("--H", type=int, help="forecast horizon, in time steps (default: l63 100, hm 15)")
parser.add_argument("--M", type=int, default=10, help="number of forecasts (default 10)")
parser.add_argument("--threads", type=int, help="threads for the forecasts (default: l63 1, hm 2)")
parser.add_argument("--time-steps", type=int, default=None, help="run only the first time steps of the test")
parser.add_argument("--out", default=None, help="output file without .npz")
args = parser.parse_args()
if args.H is None:
    args.H = DEFAULT_H[args.model]
if args.threads is None:
    args.threads = DEFAULT_THREADS[args.model]

testbed = Testbed(args.model)
if args.model == "l63":  # |dx| = 0.05, the same size as P u with P = 0.1 I and |u| = 0.5
    P, size = np.eye(3), 0.1 * ALPHA
else:
    P, size = testbed.P, ALPHA
mpc = MPC(testbed.model, args.M, args.H, P, size, testbed.interval, args.threads)

start = time.time()
regime, perturbation = testbed.run_test(mpc.choose, args.time_steps)
seconds = time.time() - start

os.makedirs(RUNS, exist_ok=True)
name = args.out or os.path.join(RUNS, f"mpc_grampc_{args.model}_H{args.H}_M{args.M}")
np.savez(
    name + ".npz",
    regime=regime,
    perturbation=perturbation,
    model_steps=mpc.model_steps,
    searches=mpc.searches,
    failed=mpc.failed,
    seconds=seconds,
    threads=args.threads,
)
perturbed = np.any(perturbation != 0, axis=1).mean()
print(
    f"MPC {args.model} H {args.H} M {args.M}: {exits(testbed.outside(regime))} exits, "
    f"{perturbed:.1%} of time steps perturbed, {mpc.model_steps:.3g} model steps, {seconds:.0f} s"
)
