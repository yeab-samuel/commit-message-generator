"""Convert the Project 1 result files into the Project 2 format (a list of records with an `outputs` dict).

This lets the whole bandit pipeline run on the saved Project 1 outputs without a GPU. Only three arms exist
in both old files (baseline, prompted_greedy, v1_greedy); the full arm set comes from src/generate_arms.py.
"""
from .data import load_json

OLD_TO_ARM = {
    "results/test1_results.json": {"baseline": "baseline", "model": "prompted_greedy", "finetuned": "v1_greedy"},
    "results/test2_results.json": {"baseline": "baseline", "prompted": "prompted_greedy", "v1": "v1_greedy"},
}


def from_project1(path, mapping):
    return [
        {"diff": r["diff"], "real": r["real"], "outputs": {new: r[old] for old, new in mapping.items()}}
        for r in load_json(path)
    ]


def load_split(arms_dir, split):
    return load_json(f"{arms_dir}/arms_{split}.json")


def common_arms(*splits):
    names = set(splits[0][0]["outputs"])
    for s in splits[1:]:
        names &= set(s[0]["outputs"])
    return [n for n in splits[0][0]["outputs"] if n in names]  # keep the first file's order
