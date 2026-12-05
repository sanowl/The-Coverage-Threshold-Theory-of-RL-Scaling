"""Fitting and test statistics for the six predictions (Sections 9 and 13)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize

from .theory import exact_readout, posterior_readout, scalerl_sigmoid


# ---------------------------------------------------------------------------
# ScaleRL sigmoid fit (what ScaleRL does after the run)
# ---------------------------------------------------------------------------

@dataclass
class SigmoidFit:
    R0: float
    A: float
    C_mid: float
    B: float
    rmse: float

    def curve(self, C):
        return scalerl_sigmoid(C, self.R0, self.A, self.C_mid, self.B)


def fit_scalerl(C, R, R0: float | None = None, p0=None) -> SigmoidFit:
    """Least-squares fit of R(C) = R0 + (A-R0)/(1+(C_mid/C)^B), in log C_mid.

    Pass ``R0`` to hold the pre-RL reward fixed (ScaleRL measures it directly).
    """
    C = np.asarray(C, dtype=float)
    R = np.asarray(R, dtype=float)
    fix = R0 is not None

    def model(theta):
        if fix:
            A, lcm, B = theta
            r0 = R0
        else:
            r0, A, lcm, B = theta
        return scalerl_sigmoid(C, r0, A, np.exp(lcm), B)

    if p0 is None:
        A0 = float(R.max())
        lcm0 = float(np.log(C[np.argmin(np.abs(R - (R.min() + R.max()) / 2))]))
        p0 = [A0, lcm0, 1.0] if fix else [float(R.min()), A0, lcm0, 1.0]
    lo = [0, -50, 1e-3] if fix else [0, 0, -50, 1e-3]
    hi = [1, 50, 20] if fix else [1, 1, 50, 20]
    res = optimize.least_squares(lambda th: model(th) - R, p0, bounds=(lo, hi))
    th = res.x
    if fix:
        A, lcm, B = th
        r0 = R0
    else:
        r0, A, lcm, B = th
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))
    return SigmoidFit(R0=float(r0), A=float(A), C_mid=float(np.exp(lcm)), B=float(B), rmse=rmse)


# ---------------------------------------------------------------------------
# Prediction 1: zero-parameter curve up to kappa
# ---------------------------------------------------------------------------

def _readout_fn(p_hat, counts):
    """Read-out as a function of (C, kappa): smooth posterior read-out if counts are given."""
    if counts is not None:
        k, n = counts
        return lambda C, kappa: posterior_readout(k, n, C, kappa)
    return lambda C, kappa: exact_readout(p_hat, C, kappa)


def fit_kappa(p_hat, C, R, readout=None, bounds=(-30.0, 30.0), counts=None) -> float:
    """Fit only kappa (a horizontal shift in log C) to measured (C, R) points.

    Use only the earliest checkpoint(s), as specified in Section 9. Pass ``counts=(k, n)``
    to fit against the smooth posterior read-out; with plug-in p_hat = k/n the loss is
    piecewise constant in kappa and kappa is only identified to within a count level.
    ``readout(C, kappa)`` overrides both.
    """
    C = np.atleast_1d(np.asarray(C, dtype=float))
    R = np.atleast_1d(np.asarray(R, dtype=float))
    fn = readout if readout is not None else _readout_fn(p_hat, counts)

    def loss(lk):
        return float(np.sum((fn(C, np.exp(lk)) - R) ** 2))

    grid = np.linspace(*bounds, 241)
    step = grid[1] - grid[0]
    lk0 = grid[np.argmin([loss(g) for g in grid])]
    res = optimize.minimize_scalar(loss, bounds=(lk0 - step, lk0 + step), method="bounded")
    return float(np.exp(res.x))


@dataclass
class Prediction1Result:
    kappa: float
    predicted: np.ndarray
    measured: np.ndarray
    max_abs_dev: float
    seed_sd: np.ndarray
    tolerance: float
    passed: bool


def prediction1_test(p_hat, C, R_seeds, n_calib: int = 1, counts=None,
                     abs_tol: float = 0.05) -> Prediction1Result:
    """Fit kappa on the first ``n_calib`` budgets, test the rest.

    ``R_seeds``: array (n_seeds, len(C)) of measured training reward.
    Pass criterion: |pred - seed mean| <= tol at every held-out budget, with
    tol = min(2 * pooled between-seed SD, abs_tol). The SD is pooled over held-out budgets
    because a per-budget SD from 2-3 seeds is too noisy to use alone, and ``abs_tol`` caps
    the tolerance so a noisier run cannot pass more easily. Needs >= 2 seeds.
    """
    C = np.asarray(C, dtype=float)
    R_seeds = np.atleast_2d(np.asarray(R_seeds, dtype=float))
    R_mean = R_seeds.mean(0)
    kappa = fit_kappa(p_hat, C[:n_calib], R_mean[:n_calib], counts=counts)
    pred = _readout_fn(p_hat, counts)(C, kappa)
    multi = R_seeds.shape[0] > 1
    sd = R_seeds.std(0, ddof=1) if multi else np.full(C.shape, np.nan)
    dev = np.abs(pred - R_mean)[n_calib:]
    if multi and dev.size:
        tol = float(min(2 * np.sqrt(np.mean(sd[n_calib:] ** 2)), abs_tol))
        passed = bool(np.all(dev <= tol))
    else:
        tol, passed = float("nan"), False
    return Prediction1Result(kappa, pred, R_mean, float(dev.max()) if dev.size else 0.0, sd,
                             tol, passed)


# ---------------------------------------------------------------------------
# Per-prompt onset (Section 13 measurement details; Figure 4)
# ---------------------------------------------------------------------------

def onset_compute(C_ckpt, p_traj, p0, rise: float = 0.5) -> np.ndarray:
    """Compute at which each prompt first gains ``rise`` of its remaining headroom.

    ``p_traj``: (n_ckpt, n_prompts) per-prompt solve rates at each checkpoint.
    Returns NaN for prompts that never rise.
    """
    C_ckpt = np.asarray(C_ckpt, dtype=float)
    p_traj = np.asarray(p_traj, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    target = p0 + rise * (1 - p0)
    hit = p_traj >= target[None, :]
    first = np.where(hit.any(0), hit.argmax(0), -1)
    return np.where(first >= 0, C_ckpt[np.maximum(first, 0)], np.nan)


def fit_onset_slope(onset, p0):
    """Fit onset = kappa * (1/p0) through the origin (log-space median ratio + OLS).

    Returns (kappa_ols, kappa_logmedian, r2_loglog). A straight line through the origin
    means constant kappa (Section 14, risk 3).
    """
    onset = np.asarray(onset, dtype=float)
    x = 1.0 / np.asarray(p0, dtype=float)
    ok = np.isfinite(onset) & np.isfinite(x) & (x > 0)
    x, y = x[ok], onset[ok]
    k_ols = float((x * y).sum() / (x * x).sum())
    k_med = float(np.exp(np.median(np.log(y) - np.log(x))))
    lx, ly = np.log(x), np.log(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    resid = ly - (slope * lx + intercept)
    r2 = float(1 - resid.var() / ly.var()) if ly.var() > 0 else np.nan
    return k_ols, k_med, r2, float(slope)


# ---------------------------------------------------------------------------
# Prediction 4: overlay at matched nG
# ---------------------------------------------------------------------------

def curve_overlay_distance(C_a, R_a, C_b, R_b, n_grid: int = 50) -> float:
    """Max |R_a - R_b| on the overlapping log-C range (linear interpolation in log C)."""
    lo = max(np.min(C_a), np.min(C_b))
    hi = min(np.max(C_a), np.max(C_b))
    g = np.geomspace(lo, hi, n_grid)
    ra = np.interp(np.log(g), np.log(C_a), R_a)
    rb = np.interp(np.log(g), np.log(C_b), R_b)
    return float(np.max(np.abs(ra - rb)))
