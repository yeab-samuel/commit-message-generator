import json

from src.arms import ARMS
from src.generate_arms import SPLITS, clean, run_generation

DIFF = "diff --git a/a.py b/a.py\nindex <HASH>..<HASH> 100644\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n"


class StubBackend:
    def __init__(self):
        self.calls = []

    def generate(self, diffs, arm):
        self.calls.append(arm.name)
        return [f'"{arm.name} message"\nsecond line'] * len(diffs), [5] * len(diffs), [0.1] * len(diffs)


def make_data(tmp_path):
    (tmp_path / "data").mkdir()
    for split, rel in SPLITS.items():
        (tmp_path / rel).write_text(json.dumps([{"diff": DIFF, "message": "real msg"}] * 3))
    return str(tmp_path)


def test_clean_keeps_first_line_and_removes_quotes():
    assert clean('"Fix the thing"\nmore') == "Fix the thing"


def test_generation_writes_every_arm_and_skips_the_model_for_the_baseline(tmp_path):
    data_dir, out = make_data(tmp_path), str(tmp_path / "out")
    backend = StubBackend()
    run_generation(backend, out, splits=["dev"], data_dir=data_dir, log=lambda *_: None)
    recs = json.load(open(f"{out}/arms_dev.json"))
    assert set(recs[0]["outputs"]) == set(ARMS)
    assert recs[0]["outputs"]["baseline"] == "Update a.py"
    assert recs[0]["outputs"]["v1_beam4"] == "v1_beam4 message"
    assert "baseline" not in backend.calls and len(backend.calls) == len(ARMS) - 1
    assert recs[0]["real"] == "real msg" and recs[0]["tokens"]["v1_greedy"] == 5


def test_a_second_run_resumes_instead_of_regenerating(tmp_path):
    data_dir, out = make_data(tmp_path), str(tmp_path / "out")
    run_generation(StubBackend(), out, splits=["dev"], arm_names=["baseline", "v1_greedy"], data_dir=data_dir, log=lambda *_: None)
    again = StubBackend()
    run_generation(again, out, splits=["dev"], arm_names=["baseline", "v1_greedy", "v1_short"], data_dir=data_dir, log=lambda *_: None)
    assert again.calls == ["v1_short"]
    assert set(json.load(open(f"{out}/arms_dev.json"))[0]["outputs"]) == {"baseline", "v1_greedy", "v1_short"}


def test_limit_only_generates_the_first_n_requests(tmp_path):
    data_dir, out = make_data(tmp_path), str(tmp_path / "out")
    run_generation(StubBackend(), out, splits=["dev"], arm_names=["v1_greedy"], data_dir=data_dir, log=lambda *_: None, limit=2)
    assert len(json.load(open(f"{out}/arms_dev.json"))) == 2


def test_semantic_scores_are_cosines_per_arm():
    import numpy as np

    from src.semantic import add_semantic

    vecs = {"real": [1.0, 0.0], "same": [2.0, 0.0], "other": [0.0, 1.0]}
    records = [{"real": "real", "outputs": {"a": "same", "b": "other"}}]
    add_semantic(records, lambda texts: np.array([vecs[t] for t in texts]))
    assert records[0]["sem"] == {"a": 1.0, "b": 0.0}
