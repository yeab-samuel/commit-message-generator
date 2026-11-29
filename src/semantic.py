"""Semantic similarity diagnostic (not part of the reward): cosine similarity of sentence embeddings.

Run once after generation (needs `sentence-transformers`; the small MiniLM model is free):

    python -m src.semantic results/arms

It adds record["sem"][arm] = cosine(first line of the real message, suggestion) to each arms_<split>.json.
Unlike ROUGE it gives credit to "Delete unused imports" for "Remove unnecessary imports", so it is a second
opinion on whether the bandit's choices are really better and not just better at matching words.
"""
import json
import os
import sys

import numpy as np

from .data import first_line


def add_semantic(records, encode):
    """`encode(list_of_strings)` -> array (n, d). Adds record["sem"] for every arm."""
    arms = list(records[0]["outputs"])
    real = _unit(encode([first_line(r["real"]) for r in records]))
    for arm in arms:
        out = _unit(encode([r["outputs"][arm] or " " for r in records]))
        for r, s in zip(records, (real * out).sum(1)):
            r.setdefault("sem", {})[arm] = float(s)
    return records


def _unit(x):
    x = np.asarray(x, dtype=float)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def main(arms_dir):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    for split in ("dev", "test1", "test2"):
        path = os.path.join(arms_dir, f"arms_{split}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            records = json.load(f)
        add_semantic(records, lambda texts: model.encode(texts, batch_size=64))
        with open(path, "w") as f:
            json.dump(records, f)
        print("semantic scores added to", path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/arms")
