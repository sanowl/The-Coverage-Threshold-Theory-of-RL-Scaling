"""Build training subsets (Predictions 2, 3) and write verl-format parquet files.

    # full pool
    python pilot/make_datasets.py --pool data/pool.jsonl --out data/verl/full
    # narrow / wide spread subsets with matched A and median (Prediction 2)
    python pilot/make_datasets.py --pool data/pool.jsonl --counts data/base_counts.jsonl \
        --subset spread --n-each 1500 --out data/verl
    # homogeneous band p in [0.03, 0.06] (Prediction 3)
    python pilot/make_datasets.py --pool data/pool.jsonl --counts data/base_counts.jsonl \
        --subset band --out data/verl/band

Each output dir gets train.parquet (+ ids.json). verl reads columns
data_source / prompt / ability / reward_model / extra_info.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))
from common import build_messages, read_jsonl  # noqa: E402
from coverage_threshold.subsets import band_subset, spread_subsets  # noqa: E402


def to_verl(rows):
    return [dict(data_source=r["source"], prompt=build_messages(r["question"]), ability="math",
                 reward_model=dict(style="rule", ground_truth=r["answer"]),
                 extra_info=dict(index=i, id=r["id"])) for i, r in enumerate(rows)]


def write(rows, out_dir):
    import pandas as pd
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(to_verl(rows)).to_parquet(out_dir / "train.parquet")
    (out_dir / "ids.json").write_text(json.dumps([r["id"] for r in rows]))
    print(f"{len(rows)} prompts -> {out_dir}/train.parquet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--counts", default=None)
    ap.add_argument("--subset", choices=["none", "spread", "band"], default="none")
    ap.add_argument("--n-each", type=int, default=1500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pool = read_jsonl(args.pool)
    if args.subset == "none":
        write(pool, args.out)
        return
    counts = {r["id"]: r for r in read_jsonl(args.counts)}
    pool = [r for r in pool if r["id"] in counts]
    ph = np.array([counts[r["id"]]["k"] / counts[r["id"]]["n"] for r in pool])
    if args.subset == "spread":
        narrow, wide = spread_subsets(ph, n_each=args.n_each, seed=args.seed)
        for name, idx in [("narrow", narrow), ("wide", wide)]:
            sub = ph[idx]
            lp = np.log(sub[sub > 0])
            print(f"{name}: A={np.mean(sub > 0):.3f} median={np.exp(np.median(lp)):.4f} "
                  f"IQR(log p)={np.subtract(*np.percentile(lp, [75, 25])):.2f}")
            write([pool[i] for i in idx], Path(args.out) / name)
    else:
        idx = band_subset(ph, seed=args.seed)
        write([pool[i] for i in idx], args.out)


if __name__ == "__main__":
    main()
