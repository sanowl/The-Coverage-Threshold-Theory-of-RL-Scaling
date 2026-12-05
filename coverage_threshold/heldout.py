"""Held-out reward under the difficulty-concentrated transfer assumption (Section 11).

The held-out curve is the held-out histogram read out at the *training* threshold
tau(C), convolved with a Gaussian transfer kernel of width w_T in log p. With w_T -> 0 it
reduces to the exact step read-out of the held-out histogram with the same kappa.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .theory import threshold


def heldout_readout(p_heldout, C, kappa: float = 1.0, w_T: float = 0.0, p_star: float = 1.0):
    """R_heldout(C) = E[p_j + (p* - p_j) * Phi((log p_j - log tau(C)) / w_T)] over p_j > 0.

    Zero-coverage held-out prompts stay at 0, so the held-out A is held-out coverage.
    """
    p = np.asarray(p_heldout, dtype=float)
    C = np.atleast_1d(np.asarray(C, dtype=float))
    tau = threshold(C, kappa)[:, None]
    pos = p[None, :] > 0
    logp = np.log(np.where(pos, p[None, :], 1.0))
    if w_T <= 0:
        frac = (p[None, :] >= tau).astype(float)
    else:
        frac = norm.cdf((logp - np.log(tau)) / w_T)
    val = np.where(pos, p[None, :] + (p_star - p[None, :]) * frac, 0.0)
    return val.mean(axis=1)


def fit_transfer_width(p_heldout, C, R_heldout, kappa: float, grid=None):
    """Grid-search w_T given kappa fitted on the training curve."""
    if grid is None:
        grid = np.concatenate([[0.0], np.geomspace(0.05, 5.0, 60)])
    errs = [np.mean((heldout_readout(p_heldout, C, kappa, w) - R_heldout) ** 2) for w in grid]
    return float(grid[int(np.argmin(errs))])
