"""Step 1: build the answer-checkable prompt pool (MATH train + GSM8K train, ~15k).

    python pilot/build_prompt_pool.py --out data/pool.jsonl [--heldout-out data/heldout.jsonl]

Each row: {"id", "source", "question", "answer"}. A held-out set (MATH test + GSM8K test)
is written too, for the Section 11 held-out measurements.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import last_boxed, write_jsonl  # noqa: E402


def load_math(split):
    from datasets import load_dataset
    ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split=split)
    rows = []
    for i, ex in enumerate(ds):
        ans = last_boxed(ex["solution"])
        if ans is None:
            continue
        rows.append(dict(id=f"math-{split}-{i}", source="math", question=ex["problem"], answer=ans,
                         level=ex.get("level"), type=ex.get("type")))
    return rows


def load_gsm8k(split):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    rows = []
    for i, ex in enumerate(ds):
        ans = ex["answer"].split("####")[-1].strip().replace(",", "")
        rows.append(dict(id=f"gsm8k-{split}-{i}", source="gsm8k", question=ex["question"], answer=ans))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/pool.jsonl")
    ap.add_argument("--heldout-out", default="data/heldout.jsonl")
    args = ap.parse_args()
    train = load_math("train") + load_gsm8k("train")
    write_jsonl(train, args.out)
    held = load_math("test") + load_gsm8k("test")
    write_jsonl(held, args.heldout_out)
    print(f"pool: {len(train)} prompts -> {args.out}; held-out: {len(held)} -> {args.heldout_out}")


if __name__ == "__main__":
    main()
