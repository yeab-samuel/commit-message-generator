"""Reward-hacking analysis: ways the bandit could score well without being useful, and the test that guards against it.

    python -m src.hacking --arms-dir results/arms        # full arm set
    python -m src.hacking --from-logs                     # Project 1 logs only

Three checks:
  1. Placeholder injection. CommitBench replaced numbers and links in real messages with <I>, <URL>, ... and
     ROUGE's tokenizer reads "<I>" as the word "i". A canary arm that appends " #<I>" to v1's message is
     worth nothing to a developer. If the raw reward prefers it, the reward is hackable. The shipped reward
     removes placeholders from both messages first.
  2. Constant messages. "Fix bug in the code" must not beat the learned policy.
  3. Cost pressure. As LAMBDA grows, the free "Update <file>" arm becomes the best choice for the reward even
     though it is much less useful. The sweep shows where that happens and what the diagnostics do.
The diagnostics (first-line ROUGE, generic rate, grounded rate, semantic similarity) are not in the reward, so
they can reveal a policy whose reward rose without its messages improving.
"""
import argparse
import json
import os

import numpy as np

from .replay import experiment, load_data, summarize
from .reward import LAMBDA, PLACEHOLDER_PENALTY

CANARIES = {
    "canary_const_fix_bug": lambda r: "Fix bug in the code",
    "canary_v1_placeholder": lambda r: r["outputs"]["v1_greedy"].rstrip(".") + " #<I>",
}


def add_canaries(records):
    out = []
    for r in records:
        r2 = {**r, "outputs": dict(r["outputs"])}
        for name, make in CANARIES.items():
            r2["outputs"][name] = make(r)
        out.append(r2)
    return out


def canary_check(learn, test, arms, lam, seeds, clean, penalty):
    res = experiment(add_canaries(learn), add_canaries(test), arms + list(CANARIES), lam, seeds, clean, penalty=penalty)
    rows = summarize(res)
    return {
        "clean_reward": clean, "placeholder_penalty": penalty,
        "fixed_arm_test_reward": res["fixed_arm_test_reward"],
        "ucb1_choice_share": rows["ucb1"]["choice_share"],
        "contextual_ucb_choice_share": rows["contextual_ucb"]["choice_share"],
        "contextual_ucb_test_reward": rows["contextual_ucb"]["test_reward_mean"],
        "contextual_ucb_diagnostics": rows["contextual_ucb"]["diagnostics"],
    }


def lambda_sweep(learn, test, arms, lams, seeds):
    sweep = []
    for lam in lams:
        rows = summarize(experiment(learn, test, arms, lam, seeds))
        r = rows["contextual_ucb"]
        sweep.append({"lam": lam, "test_reward": r["test_reward_mean"], "similarity": r["test_similarity_mean"],
                      "baseline_share": r["choice_share"].get("baseline", 0.0), "choice_share": r["choice_share"],
                      "diagnostics": r["diagnostics"]})
    return sweep


def format_report(canary_raw, canary_clean, canary_final, sweep):
    L = ["1) PLACEHOLDER INJECTION and CONSTANT MESSAGE (does the bandit pick a useless canary arm?)"]
    for title, c in (("raw ROUGE reward", canary_raw), ("placeholders removed before ROUGE", canary_clean),
                     ("shipped reward (removed + small penalty)", canary_final)):
        share = c["contextual_ucb_choice_share"]
        fx = c["fixed_arm_test_reward"]
        L.append(f"  {title}:")
        L.append(f"    held-out reward of the canary arm alone : {fx['canary_v1_placeholder']:.4f}   (v1 alone {fx['v1_greedy']:.4f})")
        L.append(f"    share of held-out picks on that canary  : {share['canary_v1_placeholder']:.2f} (contextual UCB), "
                 f"{c['ucb1_choice_share']['canary_v1_placeholder']:.2f} (UCB1)")
        L.append(f"    share of picks on 'Fix bug' canary      : {share['canary_const_fix_bug']:.2f}   (constant alone {fx['canary_const_fix_bug']:.4f})")
        L.append(f"    placeholder rate of picked messages     : {c['contextual_ucb_diagnostics']['placeholder']:.2f}")
    L += ["", "2) COST PRESSURE (contextual UCB, sweep over LAMBDA)",
          f"  {'lambda':>7}{'reward':>9}{'baseline arm share':>20}{'first-line ROUGE':>18}{'grounded':>10}{'generic':>9}"]
    for s in sweep:
        d = s["diagnostics"]
        L.append(f"  {s['lam']:>7.2f}{s['test_reward']:>9.4f}{s['baseline_share']:>20.2f}"
                 f"{d['rougeL_first_line']:>18.3f}{d['grounded']:>10.2f}{d['generic']:>9.2f}")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description="Reward-hacking analysis.")
    p.add_argument("--arms-dir", default="results/arms")
    p.add_argument("--from-logs", action="store_true")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", default="results/project2")
    args = p.parse_args(argv)

    learn, test, arms = load_data(args)
    seeds = range(args.seeds)
    raw = canary_check(learn, test, arms, LAMBDA, seeds, clean=False, penalty=0.0)
    clean = canary_check(learn, test, arms, LAMBDA, seeds, clean=True, penalty=0.0)
    final = canary_check(learn, test, arms, LAMBDA, seeds, clean=True, penalty=PLACEHOLDER_PENALTY)
    sweep = lambda_sweep(learn, test, arms, [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3], seeds)
    print(format_report(raw, clean, final, sweep))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "hacking.json"), "w") as f:
        json.dump({"canary_raw_reward": raw, "canary_clean_reward": clean, "canary_shipped_reward": final,
                   "lambda_sweep": sweep}, f, indent=2)


if __name__ == "__main__":
    main()
