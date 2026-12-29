"""Weibull wind-bin probabilities normalized to sum to one."""
import numpy as np

def wind_weights(speeds):
    speeds = np.asarray(speeds, dtype=float).reshape(-1)
    shape = 2.0
    scale = 2.5
    half_bin = 0.05

    # Weibull cumulative distribution at the upper and lower bin edges.
    upper = 1 - np.exp(-((speeds + half_bin)/scale)**shape)
    lower = 1 - np.exp(-((speeds - half_bin)/scale)**shape)
    p = upper - lower

    return p / np.sum(p)
