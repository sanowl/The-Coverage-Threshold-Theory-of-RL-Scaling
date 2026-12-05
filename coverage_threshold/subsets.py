"""Prompt-subset construction for Predictions 2 and 3 (Section 9, Section 13 step 8)."""
from __future__ import annotations

import numpy as np


def spread_subsets(p_hat, n_each: int = 1500, narrow_halfwidth: float = 0.5,
                   wide_halfwidth: float = 2.0, seed: int = 0):
    """Build narrow and wide subsets with matched A and matched median p_hat.

    Both subsets draw the same number of zero-success prompts (matching A to the pool's
    A) and solvable prompts whose log p_hat lies within +/- halfwidth of the pool median.
    The wide subset is sampled log-uniformly across its window so its median stays at the
    centre and its spread is ~halfwidth_ratio times larger.

    Returns (narrow_idx, wide_idx) into p_hat.
    """
    rng = np.random.default_rng(seed)
    p_hat = np.asarray(p_hat, dtype=float)
    zero = np.nonzero(p_hat == 0)[0]
    solv = np.nonzero(p_hat > 0)[0]
    A = solv.size / p_hat.size
    n_solv = int(round(A * n_each))
    n_zero = n_each - n_solv
    logp = np.log(p_hat[solv])
    m = np.median(logp)

    def pick(halfwidth, stratify):
        inwin = solv[np.abs(logp - m) <= halfwidth]
        if inwin.size < n_solv:
            raise ValueError(f"only {inwin.size} prompts within ±{halfwidth} of median")
        if not stratify:
            return rng.choice(inwin, n_solv, replace=False)
        # symmetric log-uniform stratification -> median stays at m
        lp = np.log(p_hat[inwin])
        n_bins = 20
        edges = np.linspace(m - halfwidth, m + halfwidth, n_bins + 1)
        b = np.clip(np.digitize(lp, edges) - 1, 0, n_bins - 1)
        per = np.full(n_bins, n_solv // n_bins)
        per[: n_solv - per.sum()] += 1
        out = []
        for j in range(n_bins):
            cand = inwin[b == j]
            out.append(rng.choice(cand, min(per[j], cand.size), replace=False))
        out = np.concatenate(out)
        if out.size < n_solv:  # top up from leftovers
            rest = np.setdiff1d(inwin, out)
            out = np.concatenate([out, rng.choice(rest, n_solv - out.size, replace=False)])
        return out

    zeros_n = rng.choice(zero, n_zero, replace=False)
    zeros_w = rng.choice(zero, n_zero, replace=False)
    narrow = np.concatenate([zeros_n, pick(narrow_halfwidth, False)])
    wide = np.concatenate([zeros_w, pick(wide_halfwidth, True)])
    return narrow, wide


def band_subset(p_hat, lo: float = 0.03, hi: float = 0.06, n_max: int | None = 1000, seed: int = 0):
    """Prediction 3: prompts with p_hat in [lo, hi]."""
    rng = np.random.default_rng(seed)
    idx = np.nonzero((np.asarray(p_hat) >= lo) & (np.asarray(p_hat) <= hi))[0]
    if n_max is not None and idx.size > n_max:
        idx = rng.choice(idx, n_max, replace=False)
    return idx
