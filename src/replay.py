"""Offline evaluation: train bandits on logged outputs, then test them on held-out requests.

Setup
  - Every request has the output of every arm (src/generate_arms.py), so the reward of every arm is known.
  - While LEARNING, a bandit sees the reward of the arm it chose only. That simulates real feedback.
  - After learning the policy is frozen (no exploring) and scored on HELD-OUT requests it never saw.
  - Repeated for several seeds (random order of the learning stream, random exploration).

    python -m src.replay --arms-dir results/arms            # full arm set (after the Colab run)
    python -m src.replay --from-logs                         # Project 1 logs only (3 arms, no GPU needed)
"""
import argparse
import json
import os

import numpy as np

from .bandit import UCB1, Contextual, EpsilonGreedy, Fixed, RandomArm
from .data import load_json
from .features import context
from .logs import OLD_TO_ARM, common_arms, from_project1, load_split
from .reward import LAMBDA, PLACEHOLDER_PENALTY, arm_cost, diagnostics, has_placeholder, similarity

DIAG_KEYS = ["rougeL_first_line", "placeholder", "generic", "grounded", "semantic"]


def similarity_matrix(records, arms, clean=True):
    return np.array([[similarity(r["real"], r["outputs"][a], clean) for a in arms] for r in records])


def placeholder_matrix(records, arms):
    return np.array([[float(has_placeholder(r["outputs"][a])) for a in arms] for r in records])


def reward_matrix(sim, arms, lam=LAMBDA, ph=None, penalty=PLACEHOLDER_PENALTY):
    """reward = similarity - lam * cost(arm) - penalty * [suggestion has a placeholder]  (see src/reward.py)."""
    R = sim - lam * np.array([arm_cost(a) for a in arms])
    return R if ph is None else R - penalty * ph


def diagnostic_matrices(records, arms):
    mats = {}
    for key in DIAG_KEYS:
        if key == "semantic" and not all("sem" in r for r in records):
            continue
        mats[key] = np.array([[float(diagnostics(r, a)[key]) for a in arms] for r in records])
    return mats


def policy_factories(n_arms, fixed_arm, best_fixed_on_learn):
    """name -> function(seed) that builds a fresh learner."""
    return {
        "always_v1": lambda s: Fixed(n_arms, fixed_arm),
        "best_fixed_on_learn": lambda s: Fixed(n_arms, best_fixed_on_learn),
        "random": lambda s: RandomArm(n_arms, s),
        "eps_greedy": lambda s: EpsilonGreedy(n_arms, 0.1, s),
        "ucb1": lambda s: UCB1(n_arms, 0.2, s),
        "contextual_eps": lambda s: Contextual(n_arms, lambda k, sd: EpsilonGreedy(k, 0.1, sd), seed=s),
        "contextual_ucb": lambda s: Contextual(n_arms, lambda k, sd: UCB1(k, 0.2, sd), seed=s),
    }


def run_online(policy, ctxs, R, order):
    """One pass over the learning stream with bandit feedback. Returns the reward obtained at each step."""
    got = np.zeros(len(order))
    for t, i in enumerate(order):
        a = policy.select(ctxs[i])
        got[t] = R[i, a]
        policy.update(ctxs[i], a, R[i, a])
    return got


def experiment(learn, test, arms, lam=LAMBDA, seeds=range(10), clean=True, fixed_arm="v1_greedy", progress=None,
               penalty=PLACEHOLDER_PENALTY):
    """Train every learner on `learn`, freeze, score on `test`. Returns a dict of results."""
    k = len(arms)
    Rl = reward_matrix(similarity_matrix(learn, arms, clean), arms, lam, placeholder_matrix(learn, arms), penalty)
    sim_t = similarity_matrix(test, arms, clean)
    Rt = reward_matrix(sim_t, arms, lam, placeholder_matrix(test, arms), penalty)
    Dt = diagnostic_matrices(test, arms)
    ctx_l, ctx_t = [context(r["diff"]) for r in learn], [context(r["diff"]) for r in test]
    fixed = arms.index(fixed_arm)
    factories = policy_factories(k, fixed, int(np.argmax(Rl.mean(0))))

    out = {"arms": arms, "lam": lam, "n_learn": len(learn), "n_test": len(test), "seeds": list(seeds),
           "oracle_test": float(Rt.max(1).mean()), "policies": {}}
    for name, make in factories.items():
        runs = []
        for seed in seeds:
            policy = make(seed)
            order = np.random.default_rng(1000 + seed).permutation(len(learn))
            online = run_online(policy, ctx_l, Rl, order)
            choice = np.array([policy.greedy(c) for c in ctx_t])
            rows = np.arange(len(test))
            runs.append({
                "seed": seed,
                "online_mean": float(online.mean()),
                "online_curve": np.cumsum(online).tolist(),
                "test_reward": float(Rt[rows, choice].mean()),
                "test_reward_per_example": Rt[rows, choice].tolist(),
                "test_similarity": float(sim_t[rows, choice].mean()),
                "choice_share": {a: float((choice == j).mean()) for j, a in enumerate(arms)},
                "diagnostics": {m: float(D[rows, choice].mean()) for m, D in Dt.items()},
            })
            if progress:
                progress(name, seed)
        out["policies"][name] = runs
    out["fixed_arm_test_reward"] = {a: float(Rt[:, j].mean()) for j, a in enumerate(arms)}
    return out


def summarize(result):
    """Mean and std over seeds for each policy, plus a paired comparison with always-v1."""
    base = np.mean([r["test_reward_per_example"] for r in result["policies"]["always_v1"]], axis=0)
    rng = np.random.default_rng(0)
    rows = {}
    for name, runs in result["policies"].items():
        tr = np.array([r["test_reward"] for r in runs])
        per_ex = np.mean([r["test_reward_per_example"] for r in runs], axis=0) - base
        boots = [per_ex[rng.integers(0, len(per_ex), len(per_ex))].mean() for _ in range(2000)]
        rows[name] = {
            "test_reward_mean": float(tr.mean()), "test_reward_std": float(tr.std()),
            "test_similarity_mean": float(np.mean([r["test_similarity"] for r in runs])),
            "online_mean": float(np.mean([r["online_mean"] for r in runs])),
            "diff_vs_always_v1": float(per_ex.mean()),
            "diff_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "diagnostics": {m: float(np.mean([r["diagnostics"][m] for r in runs])) for m in runs[0]["diagnostics"]},
            "choice_share": {a: float(np.mean([r["choice_share"][a] for r in runs])) for a in result["arms"]},
        }
    return rows


def format_table(result, rows):
    lines = [f"arms: {', '.join(result['arms'])}   lambda={result['lam']}   learn={result['n_learn']}  "
             f"test={result['n_test']}  seeds={len(result['seeds'])}",
             f"{'policy':<22}{'test reward':>13}{'  +-std':>8}{'vs always_v1 [95% CI]':>30}{'first-line':>12}"]
    for name, r in rows.items():
        lo, hi = r["diff_ci95"]
        lines.append(f"{name:<22}{r['test_reward_mean']:>13.4f}{r['test_reward_std']:>8.4f}"
                     f"{r['diff_vs_always_v1']:>+14.4f} [{lo:+.4f}, {hi:+.4f}]{r['diagnostics']['rougeL_first_line']:>12.3f}")
    lines.append(f"{'oracle (per example)':<22}{result['oracle_test']:>13.4f}   (upper bound, uses the answer)")
    return "\n".join(lines)


def load_data(args):
    """(learn records, test records, arm names)."""
    if args.from_logs:
        learn = from_project1("results/test1_results.json", OLD_TO_ARM["results/test1_results.json"])
        test = from_project1("results/test2_results.json", OLD_TO_ARM["results/test2_results.json"])
    else:
        dev, t1, test = (load_split(args.arms_dir, s) for s in ("dev", "test1", "test2"))
        learn = dev + t1
    return learn, test, common_arms(learn, test)


def plot_curves(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name in ["always_v1", "eps_greedy", "ucb1", "contextual_eps", "contextual_ucb", "random"]:
        curves = np.array([r["online_curve"] for r in result["policies"][name]])
        avg = curves / np.arange(1, curves.shape[1] + 1)
        m, s = avg.mean(0), avg.std(0)
        ax[0].plot(m, label=name)
        ax[0].fill_between(range(len(m)), m - s, m + s, alpha=0.15)
    ax[0].set(title="Learning: running average reward", xlabel="requests seen", ylabel="reward")
    ax[0].legend(fontsize=8)
    names = ["always_v1", "best_fixed_on_learn", "random", "eps_greedy", "ucb1", "contextual_eps", "contextual_ucb"]
    rows = summarize(result)
    ax[1].bar(range(len(names)), [rows[n]["test_reward_mean"] for n in names],
              yerr=[rows[n]["test_reward_std"] for n in names], capsize=3)
    ax[1].set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8)
    ax[1].set(title="Held-out requests (mean +- std over seeds)", ylabel="reward")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="Offline bandit experiment on logged outputs.")
    p.add_argument("--arms-dir", default="results/arms")
    p.add_argument("--from-logs", action="store_true", help="use the Project 1 result files (3 arms, no GPU run needed)")
    p.add_argument("--lam", type=float, default=LAMBDA)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out", default="results/project2")
    args = p.parse_args(argv)

    learn, test, arms = load_data(args)
    result = experiment(learn, test, arms, args.lam, range(args.seeds))
    rows = summarize(result)
    print(format_table(result, rows))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bandit_results.json"), "w") as f:
        json.dump({"summary": rows, "oracle_test": result["oracle_test"], "arms": arms, "lam": args.lam,
                   "fixed_arm_test_reward": result["fixed_arm_test_reward"]}, f, indent=2)
    plot_curves(result, os.path.join(args.out, "bandit_curves.png"))
    print(f"\nwrote {args.out}/bandit_results.json and bandit_curves.png")


if __name__ == "__main__":
    main()
