"""Synthetic prompt-difficulty distributions (Sections 6 and 8)."""
from __future__ import annotations

import numpy as np


def logistic_logp(N: int, zero_frac: float, mu: float, s: float, seed: int = 0) -> np.ndarray:
    """A fraction zero_frac of prompts with p = 0; the rest have log p ~ Logistic(mu, s),
    clipped at p <= 1 (the Section 8 construction)."""
    rng = np.random.default_rng(seed)
    n_zero = int(round(zero_frac * N))
    x = rng.logistic(mu, s, N - n_zero)
    p = np.concatenate([np.zeros(n_zero), np.minimum(np.exp(x), 1.0)])
    rng.shuffle(p)
    return p


def worked_example(N: int = 100_000, seed: int = 0) -> np.ndarray:
    """Section 8: 35% unsolvable, median p = 0.05, s = 0.8."""
    return logistic_logp(N, zero_frac=0.35, mu=np.log(0.05), s=0.8, seed=seed)


def beta_p(N: int, zero_frac: float, alpha: float, beta: float, seed: int = 0) -> np.ndarray:
    """Beta(alpha, beta) solve probabilities on the solvable set (Levi 2024 style)."""
    rng = np.random.default_rng(seed)
    n_zero = int(round(zero_frac * N))
    p = np.concatenate([np.zeros(n_zero), rng.beta(alpha, beta, N - n_zero)])
    rng.shuffle(p)
    return p


def power_law_p(N: int, zero_frac: float, b: float, p_max: float = 1.0, seed: int = 0) -> np.ndarray:
    """Density f(p) ∝ p^(b-1) on (0, p_max]: the power-law tail case of Section 6."""
    rng = np.random.default_rng(seed)
    n_zero = int(round(zero_frac * N))
    u = rng.random(N - n_zero)
    p = np.concatenate([np.zeros(n_zero), p_max * u ** (1.0 / b)])
    rng.shuffle(p)
    return p


def homogeneous_band(N: int, lo: float = 0.03, hi: float = 0.06, seed: int = 0) -> np.ndarray:
    """Prediction 3: all prompts with p in a narrow band (log-uniform)."""
    rng = np.random.default_rng(seed)
    return np.exp(rng.uniform(np.log(lo), np.log(hi), N))
