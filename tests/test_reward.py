import pytest

from src.features import context
from src.reward import (LAMBDA, PLACEHOLDER_PENALTY, arm_cost, has_placeholder, is_generic, is_grounded,
                        reward, similarity, strip_placeholders)


def test_placeholders_are_removed_from_both_sides():
    assert strip_placeholders("Fixes #<I> in <URL>").split() == ["Fixes", "#", "in"]
    assert has_placeholder("Bump to <I>") and not has_placeholder("Bump to 3")


def test_copying_a_placeholder_does_not_raise_similarity():
    real = "Fixes issue #<I>"
    assert similarity(real, "Fixes issue", clean=True) == pytest.approx(similarity(real, "Fixes issue #<I>", clean=True))
    # the raw metric does reward it, which is the hack the cleaning removes
    assert similarity(real, "Fixes issue #<I>", clean=False) > similarity(real, "Fixes issue", clean=False)


def test_reward_subtracts_cost_and_placeholder_penalty():
    base = reward("add login", "add login", "baseline")
    assert base == pytest.approx(1.0)
    assert reward("add login", "add login", "v1_beam4") == pytest.approx(1.0 - 2 * LAMBDA)
    assert reward("add login", "add login <I>", "baseline") == pytest.approx(1.0 - PLACEHOLDER_PENALTY)


def test_arm_costs():
    assert arm_cost("baseline") == 0 and arm_cost("v1_greedy") == 1 and arm_cost("v1_beam4") == 2
    assert arm_cost("v2") == 1  # unknown arms default to 1
    assert arm_cost("canary_const_fix_bug") == 0


@pytest.mark.parametrize("text, expected", [("Fix bug", True), ("Fix bug in the code.", True), ("Update code", True),
                                            ("Fix typo in README parser", False), ("Add retry to fetch_user", False)])
def test_generic_messages(text, expected):
    assert is_generic(text) is expected


DIFF = "diff --git a/pkg/utils.py b/pkg/utils.py\n@@ -1,3 +1,3 @@\n-def fetch_user(x):\n+def fetch_user(x, retry=3):\n"


def test_grounded_ignores_file_names_in_the_header():
    assert is_grounded(DIFF, "Add retry argument to fetch_user")
    assert not is_grounded(DIFF, "Update pkg/utils.py")


def test_context_buckets():
    assert context("+a\n" * 10) == (0, 0)                 # short, additions only
    assert context("-a\n" * 10 + "x" * 700) == (1, 1)     # medium, deletions only
    assert context("+a\n-b\n" + "x" * 1300)[0] == 2
