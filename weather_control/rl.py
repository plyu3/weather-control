"""RL: a policy trained before control, by CMA-ES with a critic.

Policy pi_theta. Features phi_k(x) >= 0 measure how close the state x is to each of K clusters, and sum to 1. Each
cluster has r direction values w_k and one gate value g_k. The policy perturbs only where the gate sum_k phi_k g_k > 0,
along u = sum_k phi_k w_k at full size: dx = P (size u / |u|). Its parameters are theta (K, r + 1), with g_k in the last
column.

Critic V_psi. V(x) estimates the discounted cost still to come from x. It is linear in its own features (more clusters) plus a
constant, and is fitted by least-squares temporal difference (Bradtke & Barto, 1996) with a small ridge to the
transitions of the last few updates. One transition is one chunk: V(x) = cost of the chunk + discount * V(x after it).

Training (train). One update:
  1. Draw the start states (each cluster equally likely) and the noise of the episodes.
  2. CMA-ES draws candidate parameters. Every candidate, and the current policy, runs the same episodes: a few chunks,
     with the same starts and noise, so they differ only in their policy.
  3. Refit the critic. A candidate's cost is the sum over its episodes of the discounted costs of the chunks plus the
     discounted V of the last state.
  4. CMA-ES moves the policy towards the candidates with the lowest cost.
The cost of a model step is the distance below the threshold, and every perturbation adds perturbation_cost (lambda).
"""

import numpy as np

from .core import BLOW_UP_COST


class Features:
    """Normalized radial basis functions on clusters of the standardized states."""

    def __init__(self, mean, std, centres, width):
        self.mean, self.std, self.centres = mean, std, centres
        self.width = np.full(len(centres), float(width))

    def __call__(self, states):
        """phi (n, K) of states (n, D)."""
        z = (states - self.mean) / self.std
        d2 = (z * z).sum(1)[:, None] - 2 * z @ self.centres.T + (self.centres**2).sum(1)[None, :]
        logits = -np.maximum(d2, 0.0) / (2 * self.width[None, :] ** 2)
        phi = np.exp(logits - logits.max(1, keepdims=True))
        return phi / phi.sum(1, keepdims=True)


class Policy:
    """The policy pi_theta: the perturbation P (size u / |u|) where the gate is positive, else none (see the top)."""

    def __init__(self, features, P, size):
        self.features, self.P, self.size = features, P, float(size)

    def choose(self, state, theta):
        """The perturbation dx (D,) for one state."""
        values = self.features(state[None]) @ theta
        u = values[:, :-1] * (values[:, -1:] > 0)
        norm = np.linalg.norm(u, axis=1, keepdims=True)
        return ((self.size * u / np.where(norm > 0, norm, 1.0)) @ self.P.T)[0]


class Critic:
    """V(x) = psi(x) . weights, where psi holds the features and a constant; fitted to the last `keep` updates."""

    def __init__(self, features, ridge, keep):
        self.features, self.ridge, self.keep = features, ridge, keep
        self.weights = np.zeros(len(features.centres) + 1)
        self.transitions = []

    def _psi(self, states):
        return np.hstack([self.features(states), np.ones((len(states), 1))])

    def value(self, states):
        return self._psi(states) @ self.weights

    def fit(self, states, cost, next_states, discount):
        """Add one update's transitions, drop the oldest, and refit the weights."""
        ok = np.isfinite(next_states).all(1) & np.isfinite(cost)
        self.transitions.append((self._psi(states[ok]), cost[ok], self._psi(next_states[ok])))
        self.transitions = self.transitions[-self.keep :]
        psi, cost, next_psi = (np.concatenate(a) for a in zip(*self.transitions))
        A = psi.T @ (psi - discount * next_psi)
        b = psi.T @ cost
        A += self.ridge * (np.abs(np.diag(A)).mean() + 1e-12) * np.eye(len(b))
        self.weights = np.linalg.solve(A, b)


class SepCMAES:
    """CMA-ES with a diagonal covariance (Ros & Hansen, 2008), minimizing."""

    def __init__(self, start, step_size, candidates, seed):
        n, mu = len(start), candidates // 2
        self.n, self.mu, self.candidates = n, mu, candidates
        self.mean, self.sigma = np.array(start, float), float(step_size)
        self.rng = np.random.default_rng(seed)
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.weights = w / w.sum()
        self.mu_eff = me = 1.0 / (self.weights**2).sum()
        self.c_sigma = (me + 2) / (n + me + 5)
        self.d_sigma = 1 + 2 * max(0.0, np.sqrt((me - 1) / (n + 1)) - 1) + self.c_sigma
        self.c_c = (4 + me / n) / (n + 4 + 2 * me / n)
        c1 = 2 / ((n + 1.3) ** 2 + me)
        cmu = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
        scale = (n + 2) / 3  # the diagonal is learned faster than a full covariance
        self.c1 = min(1.0, c1 * scale)
        self.cmu = min(1.0 - self.c1, cmu * scale)
        self.chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.diagonal, self.p_sigma, self.p_c = np.ones(n), np.zeros(n), np.zeros(n)
        self.updates = 0

    def ask(self):
        """Candidate parameters (candidates, n)."""
        z = self.rng.standard_normal((self.candidates, self.n))
        return self.mean + self.sigma * z * np.sqrt(self.diagonal)

    def tell(self, candidates, costs):
        """Move the mean towards the candidates with the lowest costs; update the step size and the covariance."""
        y = (candidates[np.argsort(costs)[: self.mu]] - self.mean) / self.sigma
        y_w = self.weights @ y
        self.mean = self.mean + self.sigma * y_w
        self.p_sigma = (1 - self.c_sigma) * self.p_sigma + np.sqrt(
            self.c_sigma * (2 - self.c_sigma) * self.mu_eff
        ) * y_w / np.sqrt(self.diagonal)
        self.updates += 1
        norm = np.linalg.norm(self.p_sigma) / np.sqrt(1 - (1 - self.c_sigma) ** (2 * self.updates))
        h_sigma = float(norm < (1.4 + 2 / (self.n + 1)) * self.chi_n)
        self.p_c = (1 - self.c_c) * self.p_c + h_sigma * np.sqrt(self.c_c * (2 - self.c_c) * self.mu_eff) * y_w
        self.diagonal = (
            (1 - self.c1 - self.cmu) * self.diagonal
            + self.c1 * (self.p_c**2 + (1 - h_sigma) * self.c_c * (2 - self.c_c) * self.diagonal)
            + self.cmu * (self.weights @ (y**2))
        )
        self.sigma *= np.exp((self.c_sigma / self.d_sigma) * (np.linalg.norm(self.p_sigma) / self.chi_n - 1))


def run_chunks(model, policy, theta, starts, noise, chunk, interval, perturbation_cost, threads):
    """Run episodes one chunk (chunk model steps) at a time. theta (n, K, r + 1), noise (n, steps, 3).

    Returns each chunk's cost (n, chunks) and the states at the chunks' ends, the starts first (n, chunks + 1, D)."""
    states, costs = [np.array(starts, float)], []
    for j in range(noise.shape[1] // chunk):
        xi = noise[:, j * chunk : (j + 1) * chunk]
        cost, end = model.episodes(policy, theta, states[-1], chunk, interval, xi, perturbation_cost, threads=threads)
        costs.append(cost)
        states.append(end)
    return np.stack(costs, axis=1), np.stack(states, axis=1)


def train(
    model,
    policy,
    critic,
    states,
    weights,
    interval,
    gamma,
    chunk,
    chunks,
    perturbation_cost,
    updates,
    candidates,
    episodes,
    step_size,
    seed,
    threads=1,
    after_update=None,
):
    """Train the policy (see the top of this file) and return its parameters theta (K, r + 1).

    states, weights: the training states and the probability of starting from each. gamma: discount per time step.
    chunk: model steps per chunk; an episode has `chunks` chunks. after_update(update, theta) is called after every update.
    One update uses (candidates + 1) x episodes x chunk x chunks model steps."""
    shape = (len(policy.features.centres), policy.P.shape[1] + 1)
    search = SepCMAES(np.zeros(shape).ravel(), step_size, candidates, seed)
    rng = np.random.default_rng(seed + 1)
    discount = gamma ** (chunk / interval)  # per chunk
    for update in range(1, updates + 1):
        starts = states[rng.choice(len(states), size=episodes, p=weights)]
        noise = rng.standard_normal((episodes, chunk * chunks, 3))
        drawn = search.ask()
        theta = np.concatenate([drawn, search.mean[None]]).reshape(candidates + 1, *shape)  # the current policy is last
        costs, ends = run_chunks(
            model,
            policy,
            np.repeat(theta, episodes, axis=0),
            np.tile(starts, (candidates + 1, 1)),
            np.tile(noise, (candidates + 1, 1, 1)),
            chunk,
            interval,
            perturbation_cost,
            threads,
        )
        D = ends.shape[2]
        critic.fit(ends[:, :-1].reshape(-1, D), costs.reshape(-1), ends[:, 1:].reshape(-1, D), discount)
        tail = critic.value(ends[:, -1])
        tail = np.where(np.isfinite(tail), tail, BLOW_UP_COST)
        total = (costs @ discount ** np.arange(chunks) + discount**chunks * tail).reshape(candidates + 1, episodes)
        search.tell(drawn, total.sum(1)[:candidates])
        if after_update:
            after_update(update, search.mean.reshape(shape).copy())
    return search.mean.reshape(shape).copy()
