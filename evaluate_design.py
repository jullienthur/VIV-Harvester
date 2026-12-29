"""Evaluate one design at each wind speed."""
import numpy as np
from simulate_harvester import simulate_harvester

def evaluate_design(d_mm, length_mm, resistance_MOhm, a0, a1,
                    speeds, weights, tf, N, measurement_start):
    speeds = np.asarray(speeds, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    power = np.zeros(len(speeds))
    displacement = np.zeros(len(speeds))

    if len(weights) != len(speeds):
        raise ValueError('There must be one weight per speed.')
    if np.any(weights < 0) or abs(np.sum(weights) - 1) > 1e-6:
        raise ValueError('Weights must be nonnegative and sum to one.')

    for j in range(len(speeds)):
        P, ymax, time, states = simulate_harvester(
            d_mm, length_mm, resistance_MOhm, speeds[j],
            a0, a1, tf, N, measurement_start)
        power[j] = P
        displacement[j] = ymax

    # A non-finite run makes the whole candidate invalid.
    if not np.all(np.isfinite(power)) or not np.all(np.isfinite(displacement)):
        return np.nan, np.nan, power, displacement

    J = np.sum(weights * power)
    worst_y = np.max(displacement)
    return J, worst_y, power, displacement
