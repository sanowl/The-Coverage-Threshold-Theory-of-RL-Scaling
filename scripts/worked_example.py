"""Section 8 worked example and Figure 1 (CPU, a few seconds).

    python scripts/worked_example.py --out figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coverage_threshold import distributions as dist  # noqa: E402
from coverage_threshold.estimation import detection_probability, p_hat_halfwidth  # noqa: E402
from coverage_threshold.plotting import fig1_worked_example  # noqa: E402
from coverage_threshold.theory import constants_from_logistic, exact_readout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    ap.add_argument("--N", type=int, default=100_000)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)

    p = dist.worked_example(args.N)
    consts = constants_from_logistic(0.35, np.log(0.05), 0.8, kappa=1.0, R0=float(p.mean()))
    C = np.geomspace(0.5, 1e5, 200)
    R_exact = exact_readout(p, C)
    R_closed = consts.curve(C)
    print(f"R0={consts.R0:.3f}  A={consts.A:.2f}  C_mid={consts.C_mid:.1f}  B={consts.B:.2f}")

    gap = np.abs(R_closed - R_exact)
    below = C < consts.C_mid
    print(f"max |closed - exact| below C_mid: {gap[below].max():.3f}; "
          f"beyond C_mid: {gap[~below].max():.3f}")
    print(f"512-sample p_hat 1-sigma half-width at p=0.05: {p_hat_halfwidth(0.05):.4f}; "
          f"detection prob at p=0.005: {detection_probability(0.005):.3f}")
    fig1_worked_example(p, C, R_exact, R_closed, consts, Path(args.out) / "fig1_worked_example.png")
    print(f"wrote {Path(args.out) / 'fig1_worked_example.png'}")


if __name__ == "__main__":
    main()
