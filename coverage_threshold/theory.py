"""Core theory: the learnability threshold, the step read-out, the ScaleRL closed form,
and the relaxed (per-prompt logistic dynamics) model.

Compute is measured throughout in *rollouts per prompt* ``C = nG`` unless a
cost-per-rollout factor is folded into ``kappa``. With ``k0 = 1`` and compute in
rollouts per prompt, ``kappa = 1`` and ``tau(C) = 1/C`` (Section 8 convention).

Paper sections referenced in docstrings refer to
"The Coverage Threshold Theory of RL Scaling".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp



# ---------------------------------------------------------------------------
# Section 3: informative (mixed) groups
# ---------------------------------------------------------------------------

def mixed_group_prob(p, G: int):
    """m_i(G) = 1 - (1-p)^G - p^G: probability a group of G rollouts is mixed."""
    p = np.asarray(p, dtype=float)
    return 1.0 - (1.0 - p) ** G - p ** G


def expected_informative_updates(p, n: float, G: int):
    """Expected number of informative groups over n visits with groups of G (exact)."""
    return n * mixed_group_prob(p, G)


# ---------------------------------------------------------------------------
# Section 4: compute threshold
# ---------------------------------------------------------------------------

def threshold(C, kappa: float = 1.0):
    """tau(C) = kappa / C."""
    return kappa / np.asarray(C, dtype=float)


def kappa_from_config(k0: float, cost_per_token: float, n_prompts: int, mean_len: float) -> float:
    """kappa = k0 * c * N * L, for compute measured in cost units (Section 4)."""
    return k0 * cost_per_token * n_prompts * mean_len


# ---------------------------------------------------------------------------
# Sections 5-6: step model and exact read-out
# ---------------------------------------------------------------------------

def step_response(p, C, kappa: float = 1.0):
    """Per-prompt post-RL solve rate under the fast-dynamics step rule.

    Returns an array of shape (len(C), len(p)): 1 if p >= tau(C) and p > 0, else p.
    """
    p = np.asarray(p, dtype=float)[None, :]
    tau = threshold(np.atleast_1d(C), kappa)[:, None]
    reached = (p >= tau) & (p > 0)
    return np.where(reached, 1.0, p)


def exact_readout(p, C, kappa: float = 1.0, p_star=1.0):
    """R(C) = E[p 1{p<tau}] + E[p* 1{p>=tau}]: the primary (histogram) prediction.

    ``p`` are per-prompt base solve probabilities (true or estimated). ``p_star`` is the
    post-learning fixed point (1 in the pure model; < 1 with a KL anchor, Section 10).
    Memory-efficient: sorts p once and uses prefix sums, so it handles millions of prompts.
    """
    p = np.sort(np.asarray(p, dtype=float))
    C = np.atleast_1d(np.asarray(C, dtype=float))
    N = p.size
    tau = threshold(C, kappa)
    # index of first prompt with p >= tau (and p > 0)
    idx = np.searchsorted(p, np.maximum(tau, np.nextafter(0, 1)), side="left")
    csum = np.concatenate([[0.0], np.cumsum(p)])
    below = csum[idx]
    if np.isscalar(p_star) or np.ndim(p_star) == 0:
        above = (N - idx) * float(p_star)
    else:
        raise ValueError("Per-prompt p_star: use step_response / relaxed_readout instead.")
    return (below + above) / N


def posterior_readout(successes, n_samples, C, kappa: float = 1.0, p_star: float = 1.0,
                      prior=(0.5, 0.5)):
    """Exact read-out averaged over each prompt's Beta posterior on p, given k_i of n_i.

    Plugging p_hat = k/n into ``exact_readout`` gives a step function in C (and in kappa):
    every prompt with the same count flips at the same tau, and adjacent low counts differ
    by a factor of 2 in p. Averaging over p_i | k_i ~ Beta(k_i + a, n_i - k_i + b) gives a
    smooth curve, so kappa is identified from a few early checkpoints. Prompts with k_i = 0
    stay at 0, which keeps the asymptote at the measured coverage A.

        E[p 1{p<tau}] = E[p] I_tau(a'+1, b'),   Pr[p >= tau] = 1 - I_tau(a', b')
    """
    from scipy.special import betainc

    k = np.asarray(successes, dtype=float)
    n = np.asarray(n_samples, dtype=float)
    C = np.atleast_1d(np.asarray(C, dtype=float))
    solv = k > 0
    a = k[solv] + prior[0]
    b = n[solv] - k[solv] + prior[1]
    tau = np.clip(threshold(C, kappa), 0.0, 1.0)[:, None]
    below = a / (a + b) * betainc(a + 1, b, tau)
    above = p_star * (1.0 - betainc(a, b, tau))
    return (below + above).sum(axis=1) / k.size


def readout_decomposition(p, C, kappa: float = 1.0):
    """Return (unreached term, reached term) of Section 6 separately."""
    p = np.asarray(p, dtype=float)
    tau = threshold(np.atleast_1d(C), kappa)[:, None]
    reached = (p[None, :] >= tau) & (p[None, :] > 0)
    unreached = np.where(reached, 0.0, p[None, :]).mean(axis=1)
    return unreached, reached.mean(axis=1)


# ---------------------------------------------------------------------------
# Sections 6-7: ScaleRL sigmoid and the predicted constants
# ---------------------------------------------------------------------------

def scalerl_sigmoid(C, R0: float, A: float, C_mid: float, B: float):
    """R(C) = R0 + (A - R0) / (1 + (C_mid/C)^B)  (Khatri et al. 2025)."""
    C = np.asarray(C, dtype=float)
    return R0 + (A - R0) / (1.0 + (C_mid / C) ** B)


@dataclass
class ScaleRLConstants:
    R0: float
    A: float
    C_mid: float
    B: float
    mu: float  # location of log p over solvable prompts
    s: float   # scale of log p over solvable prompts

    def curve(self, C):
        return scalerl_sigmoid(C, self.R0, self.A, self.C_mid, self.B)


def constants_from_logistic(zero_frac: float, mu: float, s: float, kappa: float = 1.0,
                            R0: float | None = None) -> ScaleRLConstants:
    """Closed-form identification (Section 6): A = 1-F(0), C_mid = kappa e^{-mu}, B = 1/s."""
    A = 1.0 - zero_frac
    if R0 is None:
        R0 = A * logistic_logp_mean(mu, s)
    return ScaleRLConstants(R0=R0, A=A, C_mid=kappa * np.exp(-mu), B=1.0 / s, mu=mu, s=s)


def logistic_logp_mean(mu: float, s: float, n_grid: int = 200_001) -> float:
    """E[min(e^X, 1)] for X ~ Logistic(mu, s) (clip-at-1 truncation, as in Section 8)."""
    u = (np.arange(n_grid) + 0.5) / n_grid
    x = mu + s * np.log(u / (1 - u))
    return float(np.minimum(np.exp(x), 1.0).mean())


# ---------------------------------------------------------------------------
# Section 10: relaxed model (per-prompt logistic dynamics)
# ---------------------------------------------------------------------------

def per_prompt_rhs(p, G: int, eta_eff: float, p_star: float = 1.0):
    """dp/dC for one prompt, with compute C = nG rollouts per prompt.

    Section 10 gives dp/dt = (eta_eff/N) m(G) p (1-p) per step. With n = t*batch/N visits
    and C = nG, per-visit change is eta_eff * m(G) p (1-p); per unit C divide by G.
    A KL-limited fixed point p* < 1 is modelled by replacing (1-p) with (p*-p)/p*.
    """
    m = mixed_group_prob(p, G)
    return eta_eff * m * p * np.clip(p_star - p, 0.0, None) / (G * p_star)


def relaxed_response_curve(p0: float, C_grid, G: int = 8, eta_eff: float = 1.0,
                           p_star: float = 1.0):
    """Integrate a single prompt's trajectory p(C) on C_grid (Section 10)."""
    C_grid = np.asarray(C_grid, dtype=float)
    if p0 <= 0:
        return np.zeros_like(C_grid)
    sol = solve_ivp(lambda c, y: per_prompt_rhs(y, G, eta_eff, p_star), (0.0, C_grid[-1]),
                    [p0], t_eval=C_grid, method="LSODA", rtol=1e-6, atol=1e-10)
    return np.clip(sol.y[0], 0.0, 1.0)


def relaxed_readout(p, C_grid, G: int = 8, eta_eff: float = 1.0, p_star: float = 1.0,
                    n_bins: int = 400):
    """Mean reward under the relaxed model: R(C) = integral psi(C, p) f(p) dp.

    Prompts are binned in log p (n_bins) so that only n_bins ODEs are solved.
    """
    p = np.asarray(p, dtype=float)
    C_grid = np.asarray(C_grid, dtype=float)
    out = np.zeros_like(C_grid)
    pos = p[p > 0]
    if pos.size:
        edges = np.linspace(np.log(pos.min()), np.log(pos.max()) + 1e-12, n_bins + 1)
        which = np.clip(np.digitize(np.log(pos), edges) - 1, 0, n_bins - 1)
        counts = np.bincount(which, minlength=n_bins)
        for b in np.nonzero(counts)[0]:
            p0 = float(np.exp(np.log(pos[which == b]).mean()))
            out += counts[b] * relaxed_response_curve(p0, C_grid, G, eta_eff, p_star)
    return out / p.size


def s_eff(s: float, w: float) -> float:
    """Effective logistic scale after convolving with a response of width w (Section 10)."""
    return float(np.sqrt(s ** 2 + w ** 2))


def response_width(G: int = 8, eta_eff: float = 1.0, p0: float = 1e-3, lo: float = 0.1,
                   hi: float = 0.9) -> float:
    """Measure w: the per-prompt rise width in log C, converted to a logistic scale.

    For a logistic, the log-C distance between the 10% and 90% points equals 2 ln 9 * w.
    """
    C = np.geomspace(1e-2 / p0, 1e4 / p0, 4000)
    traj = relaxed_response_curve(p0, C, G, eta_eff)
    frac = (traj - p0) / (traj[-1] - p0)
    c_lo = np.interp(lo, frac, np.log(C))
    c_hi = np.interp(hi, frac, np.log(C))
    return float((c_hi - c_lo) / (2 * np.log((hi / (1 - hi)))))
