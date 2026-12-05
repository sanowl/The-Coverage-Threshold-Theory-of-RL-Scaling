"""The Coverage Threshold Theory of RL Scaling.

RL reward vs compute is the base model's histogram of log solve-probability read out as a
learnability threshold tau(C) = kappa / C sweeps downward.
"""
from .theory import (
    constants_from_logistic,
    exact_readout,
    mixed_group_prob,
    posterior_readout,
    readout_decomposition,
    relaxed_readout,
    response_width,
    s_eff,
    scalerl_sigmoid,
    step_response,
    threshold,
)

__all__ = [
    "ScaleRLConstants",
    "constants_from_logistic",
    "exact_readout",
    "mixed_group_prob",
    "posterior_readout",
    "readout_decomposition",
    "relaxed_readout",
    "response_width",
    "s_eff",
    "scalerl_sigmoid",
    "step_response",
    "threshold",
]
