"""Step 6: compare the pre-RL prediction with measured training reward (Prediction 1),
fit the ScaleRL sigmoid for B, per-prompt onset vs 1/p_hat (Figure 4), and the
all-correct / all-incorrect group fractions from rollout dumps (Prediction 5 diagnostics).

Expects, per run directory:
    run_config.json                       (written by run_grpo.sh)
    step{S}_counts.jsonl                  (pilot/sample_base.py on checkpoint S; one per ckpt)
    rollouts/*.jsonl                      (optional: verl rollout dumps)

    python pilot/analyze_run.py --base data/base_counts.jsonl --runs runs/g8_s0 runs/g8_s1 \
        --n-calib 2 --out runs/analysis_g8
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coverage_threshold.estimation import fit_logistic_censored, summarize_histogram  # noqa: E402
from coverage_threshold.fitting import (fit_onset_slope, fit_scalerl, onset_compute,  # noqa: E402
                                        prediction1_test)
from coverage_threshold.plotting import fig2_pred_vs_measured, fig4_onset  # noqa: E402


def load_counts(path):
    return {r["id"]: r for r in (json.loads(l) for l in open(path) if l.strip())}


def load_run(run_dir, ids):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "run_config.json").read_text())
    steps, traj = [], []
    for f in sorted(glob.glob(str(run_dir / "step*_counts.jsonl")),
                    key=lambda s: int(re.search(r"step(\d+)_", s).group(1))):
        c = load_counts(f)
        steps.append(int(re.search(r"step(\d+)_", f).group(1)))
        traj.append([c[i]["k"] / c[i]["n"] if i in c else np.nan for i in ids])
    C = np.array(steps) * cfg["batch"] * cfg["G"] / cfg["N"]
    return cfg, C, np.array(traj)


def group_fractions(run_dir):
    """Per-step all-correct / all-incorrect fractions from verl rollout dumps (if present).

    Assumes each dumped line has 'step', 'input' (prompt text) and 'score'; adjust the keys
    if your verl version differs.
    """
    out = {}
    for f in sorted(glob.glob(str(Path(run_dir) / "rollouts" / "*.jsonl"))):
        groups = defaultdict(list)
        step = None
        for line in open(f):
            r = json.loads(line)
            step = r.get("step", step)
            groups[r["input"]].append(float(r["score"]) > 0.5)
        sizes = [g for g in groups.values()]
        if not sizes or step is None:
            continue
        out[int(step)] = dict(all_correct=float(np.mean([all(g) for g in sizes])),
                              all_wrong=float(np.mean([not any(g) for g in sizes])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="seeds of the same configuration")
    ap.add_argument("--n-calib", type=int, default=2)
    ap.add_argument("--abs-tol", type=float, default=0.05,
                    help="cap on the Prediction 1 tolerance (reward units)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    first_cfg = json.loads((Path(args.runs[0]) / "run_config.json").read_text())
    ids = json.loads((Path(first_cfg["data"]) / "ids.json").read_text())
    base = load_counts(args.base)
    k = np.array([base[i]["k"] for i in ids])
    n = np.array([base[i]["n"] for i in ids])
    p0 = k / n
    summ = summarize_histogram(k, n)
    mu_c, s_c = fit_logistic_censored(k, n)

    Cs, Rs, trajs = [], [], []
    for r in args.runs:
        _, C, traj = load_run(r, ids)
        Cs.append(C)
        trajs.append(traj)
        Rs.append(np.nanmean(traj, axis=1))
    m = min(len(c) for c in Cs)
    C = Cs[0][:m]
    R_seeds = np.array([R[:m] for R in Rs])

    if len(args.runs) < 2:
        print("warning: Prediction 1 needs >= 2 seeds; reporting passed=False", file=sys.stderr)
    if m <= args.n_calib:
        raise SystemExit(f"only {m} checkpoints; need more than --n-calib={args.n_calib}")
    p1 = prediction1_test(p0, C, R_seeds, n_calib=args.n_calib, counts=(k, n),
                          abs_tol=args.abs_tol)
    sig = fit_scalerl(C, R_seeds.mean(0), R0=summ.R0)
    onset = onset_compute(C, trajs[0][:m], p0)
    pos = p0 > 0
    k_ols, k_med, r2, slope = fit_onset_slope(onset[pos], p0[pos])

    report = dict(
        histogram=summ.as_dict(),
        prediction1=dict(kappa=p1.kappa, max_abs_dev=p1.max_abs_dev, tolerance=p1.tolerance,
                         passed=p1.passed, n_calib=args.n_calib,
                         C=C.tolist(), predicted=p1.predicted.tolist(),
                         measured=p1.measured.tolist(), seed_sd=p1.seed_sd.tolist()),
        scalerl_fit=sig.__dict__,
        theory_constants=dict(A=summ.A, B=1 / s_c, B_plugin=1 / summ.s,
                              C_mid=p1.kappa * np.exp(-mu_c)),
        onset=dict(kappa_ols=k_ols, kappa_logmedian=k_med, loglog_r2=r2, loglog_slope=slope,
                   frac_rose=float(np.isfinite(onset[pos]).mean()),
                   zero_success_that_rose=float(np.isfinite(onset[~pos]).mean()) if (~pos).any() else None),
        group_fractions={r: group_fractions(r) for r in args.runs},
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    fig2_pred_vs_measured([(Path(args.runs[0]).name, p1.predicted, p1.measured)],
                          out / "fig2_pred_vs_measured.png")
    fig4_onset(1 / p0[pos], onset[pos], k_med, out / "fig4_onset.png")
    print(json.dumps({k_: v for k_, v in report.items() if k_ != "group_fractions"},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
