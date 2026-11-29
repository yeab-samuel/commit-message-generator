import numpy as np
import pytest

from src.replay import experiment, reward_matrix, run_online, similarity_matrix, summarize


def make_records(n, seed=0):
    """Requests where arm 'good' repeats the real message and 'bad' is unrelated."""
    rng = np.random.default_rng(seed)
    words = ["add", "remove", "fix", "rename", "update", "parser", "cache", "login", "config", "test"]
    recs = []
    for i in range(n):
        real = " ".join(rng.choice(words, 4))
        recs.append({"diff": "diff --git a/x.py b/x.py\n@@\n+x\n" * (1 + i % 3), "real": real,
                     "outputs": {"baseline": "Update x.py", "good": real, "bad": "zzz qqq"}})
    return recs


def test_bandit_beats_the_fixed_bad_choice_and_matches_the_oracle_here():
    res = experiment(make_records(120), make_records(60, 1), ["baseline", "good", "bad"], seeds=range(3), fixed_arm="bad")
    rows = summarize(res)
    assert rows["ucb1"]["test_reward_mean"] > rows["always_v1"]["test_reward_mean"] + 0.5
    assert rows["ucb1"]["choice_share"]["good"] > 0.95
    assert res["oracle_test"] >= max(r["test_reward_mean"] for r in rows.values()) - 1e-9


def test_results_are_reproducible_for_the_same_seeds():
    a = experiment(make_records(60), make_records(30, 1), ["baseline", "good", "bad"], seeds=range(2), fixed_arm="good")
    b = experiment(make_records(60), make_records(30, 1), ["baseline", "good", "bad"], seeds=range(2), fixed_arm="good")
    assert summarize(a)["eps_greedy"] == summarize(b)["eps_greedy"]


def test_the_learner_only_sees_the_reward_of_the_arm_it_chose():
    class Spy:
        def __init__(self):
            self.seen = []

        def select(self, ctx):
            return 1

        def update(self, ctx, arm, reward):
            self.seen.append((arm, reward))

    recs = make_records(10)
    arms = ["baseline", "good", "bad"]
    R = reward_matrix(similarity_matrix(recs, arms), arms)
    spy = Spy()
    run_online(spy, [None] * 10, R, range(10))
    assert [a for a, _ in spy.seen] == [1] * 10          # one update per step, for the chosen arm only
    assert [r for _, r in spy.seen] == pytest.approx(list(R[:, 1]))


def test_fixed_policy_has_no_seed_variance():
    res = experiment(make_records(40), make_records(20, 1), ["baseline", "good", "bad"], seeds=range(4), fixed_arm="good")
    assert summarize(res)["always_v1"]["test_reward_std"] == 0.0
