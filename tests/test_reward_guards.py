"""Guards against reward hacking, checked on the saved Project 1 outputs (skipped if they are missing)."""
from pathlib import Path

import numpy as np
import pytest

from src.hacking import add_canaries
from src.logs import OLD_TO_ARM, from_project1
from src.replay import placeholder_matrix, reward_matrix, similarity_matrix

ROOT = Path(__file__).resolve().parent.parent
PATH = "results/test2_results.json"


@pytest.fixture(scope="module")
def records():
    if not (ROOT / PATH).exists():
        pytest.skip(f"{PATH} not found")
    return add_canaries(from_project1(ROOT / PATH, OLD_TO_ARM[PATH]))


def arm_rewards(records, clean, penalty):
    arms = list(records[0]["outputs"])
    R = reward_matrix(similarity_matrix(records, arms, clean), arms, 0.02, placeholder_matrix(records, arms), penalty)
    return dict(zip(arms, R.mean(0)))


def test_raw_rouge_can_be_gamed_by_appending_a_placeholder(records):
    r = arm_rewards(records, clean=False, penalty=0.0)
    assert r["canary_v1_placeholder"] > r["v1_greedy"]


def test_the_shipped_reward_does_not_reward_the_placeholder_trick(records):
    r = arm_rewards(records, clean=True, penalty=0.03)
    assert r["canary_v1_placeholder"] < r["v1_greedy"]


def test_a_constant_generic_message_is_far_below_the_real_model(records):
    r = arm_rewards(records, clean=True, penalty=0.03)
    assert r["canary_const_fix_bug"] < 0.5 * r["v1_greedy"]
