import numpy as np

from src.bandit import UCB1, Contextual, EpsilonGreedy, Fixed, RandomArm

MEANS = [0.1, 0.5, 0.3]


def train(policy, steps=600, seed=0, means=MEANS, ctx=None):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        a = policy.select(ctx)
        policy.update(ctx, a, means[a] + rng.normal(0, 0.1))
    return policy


def test_learners_find_the_best_arm():
    for make in (lambda: EpsilonGreedy(3, 0.1, 1), lambda: UCB1(3, 0.2, 1)):
        assert train(make()).greedy() == 1


def test_ucb_tries_every_arm_first():
    p = UCB1(4)
    first = []
    for _ in range(4):
        a = p.select()
        first.append(a)
        p.update(None, a, 0.0)
    assert sorted(first) == [0, 1, 2, 3]


def test_greedy_never_picks_an_untried_arm():
    p = EpsilonGreedy(3, 0.1, 0)
    p.update(None, 2, -0.5)  # the only arm tried has a negative reward
    assert p.greedy() == 2


def test_fixed_and_random():
    f = Fixed(3, 2)
    assert f.select() == f.greedy() == 2
    r = RandomArm(3, 0)
    assert {r.select() for _ in range(100)} == {0, 1, 2}


def test_contextual_learns_a_different_best_arm_per_context():
    rng = np.random.default_rng(0)
    means = {"a": [0.6, 0.1, 0.1], "b": [0.1, 0.1, 0.6]}
    p = Contextual(3, lambda k, s: UCB1(k, 0.2, s), min_pulls=5, seed=0)
    for _ in range(800):
        ctx = "a" if rng.random() < 0.5 else "b"
        arm = p.select(ctx)
        p.update(ctx, arm, means[ctx][arm] + rng.normal(0, 0.1))
    assert p.greedy("a") == 0 and p.greedy("b") == 2


def test_contextual_falls_back_to_shared_learner_for_a_new_context():
    p = Contextual(3, lambda k, s: EpsilonGreedy(k, 0.0, s), min_pulls=5, seed=0)
    for _ in range(30):
        p.update("seen", 1, 0.5)
    assert p.greedy("never seen before") == 1
