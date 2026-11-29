"""Bandit learners (plain Python and NumPy).

Every learner has the same three methods:
    select(context)                  -> arm index (may explore)
    update(context, arm, reward)     -> learn from the one reward we saw
    greedy(context)                  -> arm index with the best estimate (no exploring; used on held-out data)

Only the reward of the arm that was chosen is shown to the learner, as in real
life; the replay in src/replay.py hides the other arms' rewards from it.
"""
import numpy as np


class Fixed:
    """Always the same arm: the comparison the course asks for."""

    def __init__(self, n_arms, arm, seed=0):
        self.arm = arm

    def select(self, ctx=None):
        return self.arm

    def update(self, ctx, arm, reward):
        pass

    def greedy(self, ctx=None):
        return self.arm


class RandomArm:
    def __init__(self, n_arms, seed=0):
        self.n, self.rng = n_arms, np.random.default_rng(seed)

    def select(self, ctx=None):
        return int(self.rng.integers(self.n))

    def update(self, ctx, arm, reward):
        pass

    def greedy(self, ctx=None):
        return int(self.rng.integers(self.n))


class _Estimates:
    def __init__(self, n_arms):
        self.n = np.zeros(n_arms)
        self.mean = np.zeros(n_arms)

    def update(self, arm, reward):
        self.n[arm] += 1
        self.mean[arm] += (reward - self.mean[arm]) / self.n[arm]

    def best(self):
        # untried arms are never "best"; ties go to the lowest index
        return int(np.argmax(np.where(self.n > 0, self.mean, -np.inf))) if self.n.any() else 0


class EpsilonGreedy:
    """With probability eps pick a random arm, otherwise the best so far."""

    def __init__(self, n_arms, eps=0.1, seed=0):
        self.k, self.eps, self.rng = n_arms, eps, np.random.default_rng(seed)
        self.est = _Estimates(n_arms)

    def select(self, ctx=None):
        if self.est.n.min() == 0 and self.rng.random() < 0.5:
            return int(self.rng.choice(np.flatnonzero(self.est.n == 0)))  # try unseen arms early
        if self.rng.random() < self.eps:
            return int(self.rng.integers(self.k))
        return self.est.best()

    def update(self, ctx, arm, reward):
        self.est.update(arm, reward)

    def greedy(self, ctx=None):
        return self.est.best()


class UCB1:
    """Pick the arm with the highest mean + c * sqrt(2 ln t / n): optimism for rarely tried arms.

    Rewards here are small (about 0 to 0.3), so `c` is a scale (default 0.2 = the typical size of a reward).
    """

    def __init__(self, n_arms, c=0.2, seed=0):
        self.k, self.c = n_arms, c
        self.est, self.t = _Estimates(n_arms), 0

    def select(self, ctx=None):
        untried = np.flatnonzero(self.est.n == 0)
        if len(untried):
            return int(untried[0])
        bonus = self.c * np.sqrt(2 * np.log(self.t) / self.est.n)
        return int(np.argmax(self.est.mean + bonus))

    def update(self, ctx, arm, reward):
        self.t += 1
        self.est.update(arm, reward)

    def greedy(self, ctx=None):
        return self.est.best()


class Contextual:
    """One independent learner per context (a tabular contextual bandit).

    A context with too little data falls back to the learner that ignores context (`shared`),
    so rare contexts are not decided by one or two lucky examples.
    """

    def __init__(self, n_arms, make, min_pulls=8, seed=0):
        self.make, self.k, self.min_pulls, self.seed = make, n_arms, min_pulls, seed
        self.per_ctx = {}
        self.shared = make(n_arms, seed)

    def _get(self, ctx):
        if ctx not in self.per_ctx:
            self.per_ctx[ctx] = self.make(self.k, self.seed + 1 + len(self.per_ctx))
        return self.per_ctx[ctx]

    def select(self, ctx):
        learner = self._get(ctx)
        return learner.select(ctx) if self._pulls(learner) >= self.min_pulls else self.shared.select(ctx)

    def update(self, ctx, arm, reward):
        self._get(ctx).update(ctx, arm, reward)
        self.shared.update(ctx, arm, reward)

    def greedy(self, ctx):
        learner = self._get(ctx)
        return learner.greedy(ctx) if self._pulls(learner) >= self.min_pulls else self.shared.greedy(ctx)

    @staticmethod
    def _pulls(learner):
        return int(learner.est.n.sum())
