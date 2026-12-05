"""The five paper figures (Section 15)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#1f2328"
C1, C2, C3 = "#2f6fdb", "#d1495b", "#3b9b6b"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def fig1_worked_example(p, C, R_exact, R_closed, consts, path):
    """Figure 1: histogram of log p (inset) + exact vs closed-form curves."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(C, R_exact, color=C1, lw=2.2, label="exact histogram read-out")
    ax.plot(C, R_closed, color=C2, lw=1.6, ls="--", label="closed-form ScaleRL sigmoid")
    ax.axhline(consts.A, color=INK, lw=0.8, ls=":")
    ax.axhline(consts.R0, color=INK, lw=0.8, ls=":")
    ax.axvline(consts.C_mid, color=INK, lw=0.8, ls=":")
    ax.text(C[0] * 1.1, consts.A + 0.01, f"A = {consts.A:.2f}", fontsize=8)
    ax.text(C[0] * 1.1, consts.R0 + 0.01, f"R₀ = {consts.R0:.3f}", fontsize=8)
    ax.text(consts.C_mid * 1.08, 0.02, f"C_mid = {consts.C_mid:.0f}", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("compute C (rollouts per prompt, nG)")
    ax.set_ylabel("mean training reward R(C)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    _style(ax)
    ins = ax.inset_axes([0.62, 0.12, 0.35, 0.33])
    lp = np.log10(p[p > 0])
    ins.hist(lp, bins=60, color=C1, alpha=0.7)
    ins.set_title("log₁₀ p (solvable)", fontsize=8)
    ins.tick_params(labelsize=7)
    ins.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig2_pred_vs_measured(runs, path):
    """Figure 2: predicted vs measured reward across runs, identity line.

    ``runs``: list of (label, predicted_array, measured_array).
    """
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    for (label, pr, me), col in zip(runs, [C1, C2, C3, "#8a63d2", "#e0a100"] * 5):
        ax.scatter(pr, me, s=18, color=col, label=label)
    ax.plot([0, 1], [0, 1], color=INK, lw=0.8)
    ax.set_xlabel("predicted reward (pre-RL histogram, κ fit early)")
    ax.set_ylabel("measured reward")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig3_B_vs_inv_spread(inv_s, B_fit, path, labels=None):
    """Figure 3: fitted B against measured 1/s, with the predicted identity line."""
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.scatter(inv_s, B_fit, color=C1, s=30, zorder=3)
    if labels:
        for x, y, t in zip(inv_s, B_fit, labels):
            ax.annotate(t, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    m = max(np.max(inv_s), np.max(B_fit)) * 1.1
    ax.plot([0, m], [0, m], color=INK, lw=0.8, label="B = 1/s")
    ax.set_xlabel("measured 1/s (inverse spread of log p̂)")
    ax.set_ylabel("fitted B")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig4_onset(inv_p, onset, kappa, path):
    """Figure 4: per-prompt onset compute vs 1/p̂, with the kappa line through the origin."""
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ok = np.isfinite(onset)
    ax.scatter(inv_p[ok], onset[ok], s=6, alpha=0.4, color=C1)
    x = np.geomspace(inv_p[ok].min(), inv_p[ok].max(), 50)
    ax.plot(x, kappa * x, color=C2, lw=1.4, label=f"onset = κ/p̂, κ = {kappa:.2g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("1 / p̂ (base)")
    ax.set_ylabel("onset compute (nG)")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig5_group_overlay(curves, path):
    """Figure 5: training curves at several G overlaid against nG.

    ``curves``: list of (label, C, R).
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for (label, C, R), col in zip(curves, [C1, C2, C3, "#8a63d2"] * 3):
        ax.plot(C, R, color=col, lw=1.6, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("rollouts per prompt (nG)")
    ax.set_ylabel("training reward")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
