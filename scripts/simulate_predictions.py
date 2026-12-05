"""Check the six predictions inside the tabular GRPO simulator (CPU only).

This is a sanity check of the *mechanism*, not evidence about LLMs: the simulator has no
transfer between prompts, so it lives in the idealized regime of Sections 4-6.

    python scripts/simulate_predictions.py --quick          # ~seconds, tiny sizes
    python scripts/simulate_predictions.py --N 5000 --c-max 4096 --out figures/sim
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coverage_threshold import distributions as dist  # noqa: E402
from coverage_threshold import estimation as est  # noqa: E402
from coverage_threshold.fitting import (curve_overlay_distance, fit_onset_slope, fit_scalerl,  # noqa: E402
                                        onset_compute, prediction1_test)
from coverage_threshold.plotting import (fig2_pred_vs_measured, fig3_B_vs_inv_spread,  # noqa: E402
                                         fig4_onset, fig5_group_overlay)
from coverage_threshold.simulate import SimConfig, dapo_speedup, run  # noqa: E402
from coverage_threshold.subsets import spread_subsets  # noqa: E402


def subsample(log, n=40):
    a = log.arrays()
    idx = np.unique(np.geomspace(1, len(a["C"]), n).astype(int) - 1)
    return a["C"][idx], a["reward"][idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=3000)
    ap.add_argument("--c-max", type=float, default=2048)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4.0)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="figures/sim")
    args = ap.parse_args()
    if args.quick:
        args.N, args.c_max, args.batch = 600, 256, 64
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {}

    # base model: the Section 8 histogram, estimated with 512 samples per prompt
    p_true = dist.logistic_logp(args.N, 0.35, np.log(0.05), 0.8, seed=1)
    k = est.simulate_counts(p_true, 512, seed=2)
    p_hat = k / 512
    base = dict(G=8, batch_prompts=args.batch, lr=args.lr, max_rollouts_per_prompt=args.c_max)

    # --- Prediction 1 -----------------------------------------------------
    snaps = list(np.geomspace(4, args.c_max * 0.95, 10))
    logs = [run(p_true, SimConfig(**base, seed=s), snapshot_C=snaps) for s in range(args.seeds)]
    C_ck = np.array(sorted(logs[0].snapshots))
    R_seeds = np.array([[lg.snapshots[c].mean() for c in C_ck] for lg in logs])
    p1 = prediction1_test(p_hat, C_ck, R_seeds, n_calib=2, counts=(k, np.full(k.size, 512)))
    rep["P1"] = dict(kappa=p1.kappa, max_abs_dev=p1.max_abs_dev, tolerance=p1.tolerance,
                     passed=p1.passed)
    fig2_pred_vs_measured([("sim G=8", p1.predicted, p1.measured)], out / "fig2_sim.png")

    # onset scatter (Figure 4)
    traj = np.array([logs[0].snapshots[c] for c in C_ck])
    onset = onset_compute(C_ck, traj, p_true)
    pos = p_true > 0
    k_ols, k_med, r2, slope = fit_onset_slope(onset[pos], p_true[pos])
    rep["onset"] = dict(kappa_logmedian=k_med, loglog_slope=slope, loglog_r2=r2,
                        zero_success_that_rose=float(np.isfinite(onset[~pos]).mean()))
    fig4_onset(1 / p_true[pos], onset[pos], k_med, out / "fig4_sim.png")

    # --- Prediction 4: G invariance at matched nG -------------------------
    curves = []
    for G in (4, 8, 16, 32):
        lg = run(p_true, SimConfig(**{**base, "G": G}, seed=0))
        C, R = subsample(lg)
        curves.append((f"G={G}", C, R))
    rep["P4_max_overlay_gap"] = max(curve_overlay_distance(curves[0][1], curves[0][2], c[1], c[2])
                                    for c in curves[1:])
    fig5_group_overlay(curves, out / "fig5_sim.png")

    # --- Prediction 2: B vs spread ----------------------------------------
    big = dist.logistic_logp(args.N * 4, 0.35, np.log(0.05), 1.5, seed=3)
    kb = est.simulate_counts(big, 512, seed=4)
    narrow, wide = spread_subsets(kb / 512, n_each=args.N // 2, seed=0)
    Bs, inv_s, labels = [], [], []
    for name, idx in [("narrow", narrow), ("wide", wide)]:
        lg = run(big[idx], SimConfig(**base, seed=0))
        C, R = subsample(lg, 60)
        summ = est.summarize_histogram(kb[idx], np.full(idx.size, 512))
        fit = fit_scalerl(C, R, R0=summ.R0)
        Bs.append(fit.B)
        inv_s.append(1 / summ.s_iqr)
        labels.append(name)
        rep[f"P2_{name}"] = dict(fitted_B=fit.B, inv_s=1 / summ.s_iqr, A=summ.A, median=summ.median_p)
    rep["P2_B_ratio_narrow_over_wide"] = Bs[0] / Bs[1]
    fig3_B_vs_inv_spread(np.array(inv_s), np.array(Bs), out / "fig3_sim.png", labels)

    # --- Prediction 3: homogeneous band -> near-step ----------------------
    band = dist.homogeneous_band(args.N // 2, seed=5)
    lg = run(band, SimConfig(**base, seed=0))
    a = lg.arrays()
    r10 = a["C"][np.argmax(a["reward"] >= band.mean() + 0.1 * (1 - band.mean()))]
    r90 = a["C"][np.argmax(a["reward"] >= band.mean() + 0.9 * (1 - band.mean()))]
    rep["P3_band"] = dict(C_10pct=float(r10), C_90pct=float(r90), ratio=float(r90 / r10),
                          predicted_onset_kappa_over_0p06=float(p1.kappa / 0.06))

    # --- Prediction 5: DAPO gain grows over training ----------------------
    lg_g = run(p_true, SimConfig(**base, seed=0))
    lg_d = run(p_true, SimConfig(**base, dynamic_sampling=True, seed=0))
    levels, sp = dapo_speedup(lg_g, lg_d, axis="step")
    _, sp_c = dapo_speedup(lg_g, lg_d, axis="C")
    rep["P5_per_step_speedup_first_last"] = [float(sp[0]), float(sp[-1])]
    rep["P5_per_step_speedup_monotone_frac"] = float(np.mean(np.diff(sp) >= 0))
    rep["P5_per_rollout_speedup_first_last"] = [float(sp_c[0]), float(sp_c[-1])]
    rep["P5_frac_all_correct_first_last"] = [float(lg_g.frac_all_correct[0]),
                                             float(lg_g.frac_all_correct[-1])]

    # --- Prediction 6: shared asymptote = coverage ------------------------
    lg_dr = run(p_true, SimConfig(**base, std_norm=False, seed=0))
    # NB: in this simulator p = 0 prompts have theta = -inf and can never move, so "the
    # asymptote is at most A" holds by construction; only the approach to A is informative.
    rep["P6"] = dict(note="upper bound A is built into the simulator; compare finals only",
                     coverage_A=float((p_true > 0).mean()),
                     grpo_final=float(lg_g.reward[-1]), dr_grpo_final=float(lg_dr.reward[-1]),
                     dapo_final=float(lg_d.reward[-1]))

    (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    print(json.dumps(rep, indent=2, default=float))


if __name__ == "__main__":
    main()
