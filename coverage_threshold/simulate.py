"""A tabular GRPO simulator: a cheap, CPU-only testbed for the threshold theory.

Each prompt i has its own logit theta_i with p_i = sigmoid(theta_i) (no transfer between
prompts; the independent-prompt idealization of Sections 4-6). Rollouts are Bernoulli(p_i)
and the update is the exact GRPO policy gradient for a Bernoulli policy:

    d log pi(success)/d theta = 1 - p,    d log pi(failure)/d theta = -p
    A_j = (r_j - mean r) / (std r + eps)  (or without std: Dr. GRPO)

Uniform groups give A = 0 and no update. A KL anchor toward theta_0 is optional and
creates the p* < 1 fixed points of Section 10. DAPO dynamic sampling resamples prompts
until the batch is full of mixed groups, and every rollout drawn counts toward compute.

Compute is reported as C = total rollouts / N (rollouts per prompt, = nG).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


@dataclass
class SimConfig:
    G: int = 8
    batch_prompts: int = 256
    lr: float = 4.0
    std_norm: bool = True          # GRPO (True) vs Dr. GRPO (False)
    kl_coef: float = 0.0           # pull toward theta_0 (gives p* < 1)
    dynamic_sampling: bool = False  # DAPO
    max_resample_rounds: int = 16
    max_rollouts_per_prompt: float = 2048.0  # stop at this C
    log_every: int = 1
    seed: int = 0


@dataclass
class SimLog:
    C: list = field(default_factory=list)                 # rollouts per prompt so far
    step: list = field(default_factory=list)
    reward: list = field(default_factory=list)            # mean true p over the prompt set
    frac_all_correct: list = field(default_factory=list)  # of groups drawn this step
    frac_all_wrong: list = field(default_factory=list)
    rollouts_this_step: list = field(default_factory=list)
    snapshots: dict = field(default_factory=dict)         # C -> per-prompt p

    def arrays(self):
        return {k: np.asarray(v) for k, v in self.__dict__.items() if k != "snapshots"}


def _group_update(p, succ, G, std_norm):
    """Mean GRPO gradient on theta for a group with `succ` successes out of G (vectorised)."""
    r_bar = succ / G
    if std_norm:
        sd = np.sqrt(r_bar * (1 - r_bar))
        scale = np.where(sd > 0, 1.0 / (sd + 1e-6), 0.0)
    else:
        scale = np.where((succ > 0) & (succ < G), 1.0, 0.0)
    a_s = (1 - r_bar) * scale      # advantage of a success
    a_f = (0 - r_bar) * scale      # advantage of a failure
    grad = succ * a_s * (1 - p) + (G - succ) * a_f * (-p)
    return grad / G


def run(p0, cfg: SimConfig = SimConfig(), snapshot_C=None) -> SimLog:
    """Simulate one RL run from base solve rates ``p0`` (one entry per prompt)."""
    rng = np.random.default_rng(cfg.seed)
    p0 = np.asarray(p0, dtype=float)
    N = p0.size
    theta0 = np.where(p0 > 0, _logit(p0), -np.inf)
    theta = theta0.copy()
    total_rollouts = 0.0
    log = SimLog()
    snaps = sorted(snapshot_C) if snapshot_C is not None else []
    step = 0
    B = min(cfg.batch_prompts, N)
    while total_rollouts / N < cfg.max_rollouts_per_prompt:
        p = np.where(np.isfinite(theta), _sigmoid(theta), 0.0)
        drawn = 0
        n_all_c = n_all_w = n_groups = 0
        chosen_idx, chosen_succ = [], []
        need = B
        rounds = 0
        while need > 0:
            idx = rng.choice(N, B if cfg.dynamic_sampling else need, replace=False)
            succ = rng.binomial(cfg.G, p[idx])
            drawn += idx.size * cfg.G
            n_groups += idx.size
            all_c = succ == cfg.G
            all_w = succ == 0
            n_all_c += int(all_c.sum())
            n_all_w += int(all_w.sum())
            if cfg.dynamic_sampling:
                keep = ~(all_c | all_w)
                idx, succ = idx[keep][:need], succ[keep][:need]
            chosen_idx.append(idx)
            chosen_succ.append(succ)
            need -= idx.size
            rounds += 1
            if not cfg.dynamic_sampling or rounds >= cfg.max_resample_rounds:
                break
        idx = np.concatenate(chosen_idx)
        succ = np.concatenate(chosen_succ)
        g = _group_update(p[idx], succ, cfg.G, cfg.std_norm)
        if cfg.kl_coef > 0:
            fin = np.isfinite(theta0[idx])
            g = g - cfg.kl_coef * np.where(fin, theta[idx] - theta0[idx], 0.0)
        upd = np.isfinite(theta[idx])
        np.add.at(theta, idx[upd], cfg.lr * g[upd])
        total_rollouts += drawn
        step += 1
        C_now = total_rollouts / N
        if step % cfg.log_every == 0:
            pn = np.where(np.isfinite(theta), _sigmoid(theta), 0.0)
            log.C.append(C_now)
            log.step.append(step)
            log.reward.append(float(pn.mean()))
            log.frac_all_correct.append(n_all_c / n_groups)
            log.frac_all_wrong.append(n_all_w / n_groups)
            log.rollouts_this_step.append(drawn)
        while snaps and C_now >= snaps[0]:
            log.snapshots[snaps.pop(0)] = np.where(np.isfinite(theta), _sigmoid(theta), 0.0)
    return log


def dapo_speedup(log_grpo: SimLog, log_dapo: SimLog, n_points: int = 20, axis: str = "step"):
    """Prediction 5: ratio x_GRPO(R) / x_DAPO(R) at matched reward levels.

    ``axis="step"`` (default) gives the per-step speedup the paper asks for: DAPO fills
    every batch with mixed groups, so its advantage grows as more prompts saturate and
    GRPO's batches fill with all-correct groups. ``axis="C"`` compares rollouts drawn
    (DAPO's discarded rollouts count), where the theory predicts roughly no gain, since
    dynamic sampling does not change which prompts are reachable.
    Returns (reward_levels, speedup).
    """
    a, b = log_grpo.arrays(), log_dapo.arrays()
    lo = max(a["reward"][0], b["reward"][0])
    hi = min(a["reward"].max(), b["reward"].max())
    levels = np.linspace(lo + 0.05 * (hi - lo), hi - 0.02 * (hi - lo), n_points)

    def c_at(arr, r):
        mono = np.maximum.accumulate(arr["reward"])
        return np.interp(r, mono, arr[axis])

    return levels, np.array([c_at(a, r) / c_at(b, r) for r in levels])
