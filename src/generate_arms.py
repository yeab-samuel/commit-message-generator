"""Generate the output of every arm for every request (needs a GPU; run in Colab).

    python -m src.generate_arms --out /content/drive/MyDrive/commit_project/arms

Writes one file per split, arms_<split>.json, a list of records:
    {"diff": ..., "real": ..., "outputs": {arm: message}, "tokens": {arm: n}, "seconds": {arm: s}}
The run is resumable: finished (split, arm) pairs are skipped, and the file is
saved after each one, so a dropped free Colab session loses at most one arm.
"""
import argparse
import json
import os
import time

from .arms import ARMS, MODEL_ARMS
from .baseline import baseline_message
from .data import load_json
from .prompt import build_messages, clean_output

SPLITS = {"dev": "data/dev.json", "test1": "data/test.json", "test2": "data/test2.json"}


def load_records(path, limit=None):
    return [{"diff": e["diff"], "real": e["message"], "outputs": {}, "tokens": {}, "seconds": {}}
            for e in load_json(path)[:limit]]


def clean(text):
    return clean_output(text).strip("\"'` ")


class HFBackend:
    """Batched generation with the base model and the LoRA adapter (loaded once)."""

    def __init__(self, adapter_dir="adapter_v1", batch_size=8):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .model import BASE_MODEL

        self.torch = torch
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype).to(self.device)
        self.model = PeftModel.from_pretrained(base, adapter_dir)
        self.model.eval()

    def generate(self, diffs, arm, seed=0):
        """Return (messages, n_new_tokens, seconds_per_example) for a list of diffs."""
        import contextlib

        torch = self.torch
        torch.manual_seed(seed)
        order = sorted(range(len(diffs)), key=lambda i: len(diffs[i]))  # similar lengths -> less padding
        messages, tokens, seconds = [None] * len(diffs), [0] * len(diffs), [0.0] * len(diffs)
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            texts = [
                self.tokenizer.apply_chat_template(
                    build_messages(diffs[i], instruction=arm.instruction), tokenize=False, add_generation_prompt=True
                )
                for i in idx
            ]
            enc = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.device)
            adapter_ctx = contextlib.nullcontext() if arm.adapter else self.model.disable_adapter()
            amp_ctx = (torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda"
                       else contextlib.nullcontext())
            t0 = time.time()
            with torch.no_grad(), adapter_ctx, amp_ctx:
                out = self.model.generate(**enc, max_new_tokens=40, pad_token_id=self.tokenizer.pad_token_id,
                                          **arm.gen_kwargs)
            dt = (time.time() - t0) / len(idx)
            new = out[:, enc["input_ids"].shape[1]:]
            for row, i in enumerate(idx):
                ids = new[row]
                messages[i] = self.tokenizer.decode(ids, skip_special_tokens=True)
                tokens[i] = int((ids != self.tokenizer.pad_token_id).sum())
                seconds[i] = dt
        return messages, tokens, seconds


def run_generation(backend, out_dir, splits=None, arm_names=None, data_dir=".", log=print, limit=None):
    """Fill in every (split, arm) that is not done yet. `backend` needs a .generate(diffs, arm) method."""
    os.makedirs(out_dir, exist_ok=True)
    arm_names = arm_names or list(ARMS)
    for split in splits or SPLITS:
        path = os.path.join(out_dir, f"arms_{split}.json")
        records = load_json(path) if os.path.exists(path) else load_records(os.path.join(data_dir, SPLITS[split]), limit)
        diffs = [r["diff"] for r in records]
        for name in arm_names:
            arm = ARMS[name]
            if all(name in r["outputs"] for r in records):
                log(f"[{split}] {name}: already done")
                continue
            t0 = time.time()
            if arm.use_model:
                msgs, toks, secs = backend.generate(diffs, arm)
            else:
                msgs, toks, secs = [baseline_message(d) for d in diffs], [0] * len(diffs), [0.0] * len(diffs)
            for r, m, k, s in zip(records, msgs, toks, secs):
                r["outputs"][name], r["tokens"][name], r["seconds"][name] = clean(m), k, s
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(records, f)
            os.replace(path + ".tmp", path)  # a half-written file never replaces a good one
            log(f"[{split}] {name}: {len(records)} done in {time.time() - t0:.0f}s")
    return out_dir


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate commit messages for every arm (GPU).")
    p.add_argument("--out", default="results/arms", help="output folder (use a Google Drive folder in Colab)")
    p.add_argument("--adapter", default="adapter_v1")
    p.add_argument("--splits", nargs="*", default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--arms", nargs="*", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="only the first N requests per split (quick smoke test)")
    args = p.parse_args(argv)
    backend = HFBackend(args.adapter, args.batch_size) if any(a in MODEL_ARMS for a in args.arms) else None
    run_generation(backend, args.out, args.splits, args.arms, limit=args.limit)


if __name__ == "__main__":
    main()
