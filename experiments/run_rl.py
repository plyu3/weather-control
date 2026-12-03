"""Train an RL policy and run it on the test (method: weather_control/rl.py).

Usage: python experiments/run_rl.py --model l63 --seed 10
       python experiments/run_rl.py --model hm --seed 10 --every-update
The paper uses seeds 1 to 20. The main text shows seed 10, and its figures of the learning need --every-update, which
also runs the policy after every update on the test. That is for analysis only: the policy is always the one after the
last update, and the test is never used to train or choose it.

Output: results/runs/rl_<model>_s<seed>.npz with regime (X or U30 after every model step), perturbation (one per time
step, zeros where the policy does not perturb), model_steps (training), theta (the policy's parameters), training_seconds
and test_seconds. With --every-update, the file name ends in _updates and holds three more arrays: update_regime (one
test run per update), update_perturbed (the fraction of time steps perturbed in each) and update_model_steps (used in
training up to each update).
"""

import argparse
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")  # k-means gives exactly the same clusters on every run
import numpy as np
from sklearn.cluster import KMeans

from weather_control.rl import Critic, Features, Policy, train
from weather_control.settings import ALPHA, MAIN_SEED, N_PATTERNS
from weather_control.testbed import RUNS, Testbed, exits, perturbed_fraction

CANDIDATES, SIGMA = 16, 0.5 * ALPHA / np.sqrt(N_PATTERNS)  # CMA-ES: candidates per update, and first step size
RIDGE, KEEP = 1e-3, 3  # critic: ridge, and the number of updates whose transitions it is fitted to
# clusters of the policy and of the critic; discount per time step; model steps per chunk and chunks per episode
SETTINGS = {
    "l63": dict(
        clusters=20,
        critic_clusters=100,
        perturbation_cost=0.3,
        gamma=0.985,
        chunk=10,
        chunks=10,
        episodes=20,
        updates=75,
    ),
    "hm": dict(
        clusters=10,
        critic_clusters=50,
        perturbation_cost=10.0,
        gamma=0.95,
        chunk=100,
        chunks=30,
        episodes=30,
        updates=40,
    ),
}


def cluster_features(states, clusters, n_init, seed):
    """Features on k-means clusters of the standardized states, and the cluster of every state."""
    mean, std = states.mean(0), states.std(0)
    z = (states - mean) / std
    kmeans = KMeans(n_clusters=clusters, n_init=n_init, random_state=seed).fit(z)
    width = 1.25 * kmeans.transform(z).min(1).mean()
    return Features(mean, std, kmeans.cluster_centers_, width), kmeans.labels_


parser = argparse.ArgumentParser(description="Train an RL policy and run it on the test of one model.")
parser.add_argument("--model", choices=("l63", "hm"), required=True, help="Lorenz-63 or Holton-Mass")
parser.add_argument("--seed", type=int, default=MAIN_SEED, help=f"random seed of the training (default {MAIN_SEED})")
parser.add_argument("--every-update", action="store_true", help="also run the policy after every update on the test")
parser.add_argument("--out", default=None, help="output file without .npz")
args = parser.parse_args()

# ---- training
start = time.time()
testbed, c = Testbed(args.model), dict(SETTINGS[args.model])
states = testbed.training_states
features, labels = cluster_features(states, c.pop("clusters"), 10, args.seed)
critic_features, _ = cluster_features(states, c.pop("critic_clusters"), 4, args.seed + 100)
policy, critic = Policy(features, testbed.P, ALPHA), Critic(critic_features, RIDGE, KEEP)
weights = 1.0 / (len(features.centres) * np.bincount(labels)[labels])
weights /= weights.sum()  # every cluster is equally likely to be a start
steps_per_update = (CANDIDATES + 1) * c["episodes"] * c["chunk"] * c["chunks"]
policies = []

theta = train(
    testbed.model,
    policy,
    critic,
    states,
    weights,
    testbed.interval,
    candidates=CANDIDATES,
    step_size=SIGMA,
    seed=args.seed,
    after_update=lambda update, theta: policies.append(theta),
    **c,
)
training_seconds = time.time() - start

# ---- test
start = time.time()
regime, perturbation = testbed.run_test(lambda x: policy.choose(x, theta))
test_seconds = time.time() - start
result = dict(
    regime=regime,
    perturbation=perturbation,
    model_steps=steps_per_update * len(policies),
    theta=theta,
    training_seconds=training_seconds,
    test_seconds=test_seconds,
)
if args.every_update:
    tests = [testbed.run_test(lambda x, theta=theta: policy.choose(x, theta)) for theta in policies]
    result.update(
        update_regime=np.array([r for r, _ in tests], np.float32),
        update_perturbed=np.array([perturbed_fraction(dx) for _, dx in tests]),
        update_model_steps=steps_per_update * np.arange(1, len(policies) + 1),
    )

os.makedirs(RUNS, exist_ok=True)
suffix = "_updates" if args.every_update else ""
name = args.out or os.path.join(RUNS, f"rl_{args.model}_s{args.seed}{suffix}")
np.savez(name + ".npz", **result)
perturbed = perturbed_fraction(perturbation)
print(
    f"RL {args.model} seed {args.seed}: {exits(testbed.outside(regime))} exits, {perturbed:.1%} of time steps "
    f"perturbed, {result['model_steps']:.3g} model steps and {training_seconds:.0f} s of training"
)
