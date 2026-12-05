"""Steps 3-4: summarize the base histogram and write the predicted curve BEFORE any RL.

    python pilot/analyze_histogram.py --counts data/base_counts.jsonl --out runs/prediction

Writes summary.json (A, R0, median, mu, s, logistic GOF, pass@k curve and the go/no-go
gates of Section 13; the censored fit also gives A_implied, the coverage corrected for
solvable prompts with 0 of n successes), predicted_curve.csv (plug-in and posterior-smoothed
read-out for nG in [8, 4096] with kappa = 1, i.e. in units where only a horizontal shift
remains to be fitted), and plots.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coverage_threshold import estimation as est  # noqa: E402
from coverage_threshold.plotting import fig1_worked_example  # noqa: E402
from coverage_threshold.theory import (constants_from_logistic, exact_readout,  # noqa: E402
                                       posterior_readout)


def load_counts(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    ids = [r["id"] for r in rows]
    return ids, np.array([r["k"] for r in rows]), np.array([r["n"] for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--out", default="runs/prediction")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ids, k, n = load_counts(args.counts)
    summ = est.summarize_histogram(k, n)
    mu_c, s_c = est.fit_logistic_censored(k, n)
    n_min = int(n.min())
    ks = sorted({2 ** j for j in range(20) if 2 ** j < n_min} | {n_min})
    if len(ks) < 2:
        raise SystemExit(f"need at least 2 samples per prompt for the pass@k gate (n_min={n_min})")
    pak = est.pass_at_k_curve(k, n, ks)
    # gate: is A still rising steeply at k = n? slope of pass@k per doubling at the end
    late_slope = float(pak[-1] - pak[-2]) / max(np.log2(ks[-1] / ks[-2]), 1e-9)

    C = np.geomspace(8, 4096, 60)
    ph = k / n
    R_pred = exact_readout(ph, C, kappa=1.0)
    R_smooth = posterior_readout(k, n, C, kappa=1.0)
    A_implied = est.implied_coverage(summ.A, mu_c, s_c, n_min)
    consts = constants_from_logistic(1 - summ.A, summ.mu, summ.s, kappa=1.0, R0=summ.R0)

    report = dict(summary=summ.as_dict(),
                  censored_fit=dict(mu=mu_c, s=s_c, B=1.0 / s_c, A_implied=A_implied),
                  predicted_constants_kappa1=consts.__dict__,
                  pass_at_k=dict(zip(map(str, ks), map(float, pak))),
                  gates=dict(unimodal=bool(summ.bimodality_coef < 0.555),
                             A_saturated=bool(late_slope < 0.01), pass_at_k_late_slope=late_slope))
    (out / "summary.json").write_text(json.dumps(report, indent=2, default=float))
    np.savetxt(out / "predicted_curve.csv", np.c_[C, R_pred, R_smooth], delimiter=",",
               header="nG_kappa1,R_pred_plugin,R_pred_posterior", comments="")
    fig1_worked_example(ph, C, R_pred, consts.curve(C), consts, out / "fig1_prediction.png")
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
