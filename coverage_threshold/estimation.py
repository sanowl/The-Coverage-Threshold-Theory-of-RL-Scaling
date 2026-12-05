"""Pre-RL measurements of the base model (Section 7 table, Section 13 steps 2-3).

Input everywhere is per-prompt success counts ``k_i`` out of ``n_i`` samples drawn at
the RL temperature, max length and prompt template.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import optimize, special, stats

LOGISTIC_IQR = 2.0 * np.log(3.0)  # IQR of a standard logistic ≈ 2.197 ("IQR/2.2")


def p_hat(successes, n_samples) -> np.ndarray:
    return np.asarray(successes, dtype=float) / np.asarray(n_samples, dtype=float)


def pass_at_k(successes, n_samples, k: int) -> np.ndarray:
    """Unbiased per-prompt pass@k estimator 1 - C(n-c, k)/C(n, k) (Chen et al. 2021)."""
    c = np.asarray(successes, dtype=float)
    n = np.asarray(n_samples, dtype=float)
    out = np.ones_like(c)
    ok = (n - c) >= k
    # log C(n-c,k) - log C(n,k)
    lr = (special.gammaln(n - c + 1) - special.gammaln(n - c - k + 1)
          - special.gammaln(n + 1) + special.gammaln(n - k + 1))
    out[ok] = 1.0 - np.exp(lr[ok])
    return out


def pass_at_k_curve(successes, n_samples, ks) -> np.ndarray:
    """Mean pass@k across prompts for each k (check that A has saturated, Section 13)."""
    return np.array([pass_at_k(successes, n_samples, k).mean() for k in ks])


def detection_probability(p, n: int = 512) -> np.ndarray:
    """Probability of at least one success in n samples (Section 8: >90% for p >= 0.005)."""
    return 1.0 - (1.0 - np.asarray(p, dtype=float)) ** n


def p_hat_halfwidth(p, n: int = 512, z: float = 1.0) -> np.ndarray:
    """z-sigma binomial half-width of p_hat."""
    p = np.asarray(p, dtype=float)
    return z * np.sqrt(p * (1 - p) / n)


@dataclass
class HistogramSummary:
    N: int
    R0: float          # mean pass@1
    A: float           # fraction with >= 1 success
    median_p: float    # median p_hat over solvable prompts
    mu: float          # logistic location of log p (MLE, solvable prompts)
    s: float           # logistic scale of log p (MLE)
    s_iqr: float       # IQR/2.197 estimate of s
    ks_stat: float     # KS goodness-of-fit of the logistic
    ks_pvalue: float
    bimodality_coef: float  # Sarle's b; > 0.555 suggests non-unimodal (Section 13 gate)

    def as_dict(self):
        return asdict(self)

    def constants(self, kappa: float = 1.0):
        return dict(R0=self.R0, A=self.A, C_mid=kappa * np.exp(-self.mu), B=1.0 / self.s)


def summarize_histogram(successes, n_samples) -> HistogramSummary:
    """Section 13 step 3: estimate A, median, spread s; fit a logistic; record GOF."""
    ph = p_hat(successes, n_samples)
    solv = ph[ph > 0]
    logp = np.log(solv)
    q1, q3 = np.percentile(logp, [25, 75])
    loc, scale = stats.logistic.fit(logp)
    ks = stats.kstest(logp, "logistic", args=(loc, scale))
    g = stats.skew(logp)
    kurt = stats.kurtosis(logp)  # excess
    n = logp.size
    bc = (g ** 2 + 1) / (kurt + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))) if n > 3 else np.nan
    return HistogramSummary(
        N=int(ph.size), R0=float(ph.mean()), A=float((ph > 0).mean()),
        median_p=float(np.median(solv)), mu=float(loc), s=float(scale),
        s_iqr=float((q3 - q1) / LOGISTIC_IQR), ks_stat=float(ks.statistic),
        ks_pvalue=float(ks.pvalue), bimodality_coef=float(bc),
    )


def fit_logistic_censored(successes, n_samples, solvable_mask=None, n_grid: int = 4000,
                          p_min: float = 1e-9):
    """Binomial-likelihood fit of a logistic over log p that accounts for finite sampling.

    Model: on solvable prompts X = log p ~ Logistic(mu, s), clipped at p = 1 (as in
    ``distributions.logistic_logp``); k_i ~ Binomial(n_i, p_i). The likelihood conditions on
    k_i >= 1, because prompts with 0 successes cannot be told apart from unsolvable ones.
    Removes the upward bias of p_hat at low counts and the discreteness of log p_hat.

    The integral over p is done on a fixed grid in log p (spacing ~5e-3 by default, well
    below the binomial peak width 1/sqrt(n)), so the binomial matrix is computed once per
    unique (k, n) pair and the objective is smooth in (mu, s). Mass below ``p_min`` is
    treated as undetectable. ``solvable_mask`` defaults to k_i > 0; any mask must keep only
    prompts with k_i >= 1 for the conditioning to be right.
    """
    k = np.asarray(successes, dtype=float)
    n = np.asarray(n_samples, dtype=float)
    if solvable_mask is None:
        solvable_mask = k > 0
    k, n = k[solvable_mask], n[solvable_mask]
    if np.any(k < 1):
        raise ValueError("fit_logistic_censored conditions on k >= 1; mask out k = 0 prompts")
    pairs, cnt = np.unique(np.c_[k, n], axis=0, return_counts=True)
    kk, nn = pairs[:, 0], pairs[:, 1]

    x = np.linspace(np.log(p_min), 0.0, n_grid)
    tw = np.full(n_grid, x[1] - x[0])
    tw[[0, -1]] *= 0.5                          # trapezoid weights
    log1m = np.log1p(-np.minimum(np.exp(x), 1 - 1e-15))
    ll = kk[:, None] * x[None, :] + (nn - kk)[:, None] * log1m[None, :]
    mx = ll.max(1)
    L = np.exp(ll - mx[:, None])                # (pairs, grid), params-independent
    detect = -np.expm1(nn[:, None] * log1m[None, :])
    full = kk == nn                             # only k = n is possible at p = 1

    def nll(theta):
        mu, log_s = theta
        sc = np.exp(log_s)
        w = stats.logistic.pdf(x, mu, sc) * tw
        top = stats.logistic.sf(0.0, mu, sc)   # mass clipped to p = 1
        like = L @ w + full * top * np.exp(-mx)
        norm = detect @ w + top
        return -(cnt * (np.log(like) + mx - np.log(norm))).sum()

    lp = np.log(k / n)
    x0 = [np.median(lp), np.log(max(np.std(lp) * np.sqrt(3) / np.pi, 0.05))]
    opts = dict(xatol=1e-7, fatol=1e-9, maxiter=4000)
    res = optimize.minimize(nll, x0, method="Nelder-Mead", options=opts)
    res = optimize.minimize(nll, res.x, method="Nelder-Mead", options=opts)  # restart
    return float(res.x[0]), float(np.exp(res.x[1]))


def implied_coverage(A_observed: float, mu: float, s: float, n: int = 512) -> float:
    """Coverage corrected for solvable prompts that got 0 successes in n samples.

    Under log p ~ Logistic(mu, s) on solvable prompts, A_obs = A * E[1 - (1-p)^n], so
    A = A_obs / E[1 - (1-p)^n]. Use (mu, s) from ``fit_logistic_censored``. This is an
    upper bound that leans on the logistic tail below 1/n, so report it next to A_obs
    rather than in place of it.
    """
    u, wq = np.polynomial.legendre.leggauss(400)
    u, wq = 0.5 * (u + 1), 0.5 * wq
    p = np.minimum(np.exp(mu + s * np.log(u / (1 - u))), 1.0)
    detect = float((wq * (1 - (1 - p) ** n)).sum())
    return float(min(A_observed / detect, 1.0))


def simulate_counts(p, n_samples: int = 512, seed: int = 0) -> np.ndarray:
    """Draw k_i ~ Binomial(n, p_i): stand-in for base-model sampling in tests."""
    rng = np.random.default_rng(seed)
    return rng.binomial(n_samples, np.asarray(p, dtype=float))
