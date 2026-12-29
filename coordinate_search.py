"""Improve a feasible design by changing one variable at a time."""
import numpy as np
from evaluate_design import evaluate_design

def coordinate_search(start, a0, a1, speeds, weights, motion_limit, tf, N, measurement_start):
    # D and L are in mm; R is in MOhm; worst_y is in mm; J is in microwatts.
    # history rows: sweep, D, L, R, J, worst_y. The first row is the start.
    point = np.asarray(start, dtype=float).reshape(-1).copy()
    J, worst_y, _, _ = evaluate_design(point[0], point[1], point[2],
                                       a0, a1, speeds, weights, tf, N, measurement_start)
    if not np.isfinite(J) or not np.isfinite(worst_y) or worst_y > motion_limit:
        raise ValueError('The starting design must be valid and feasible.')

    steps = np.array([5.0, 10.0, 0.5])
    lower = np.array([30.0, 220.0, 1.0])
    upper = np.array([50.0, 267.0, 5.0])
    history = [[0, point[0], point[1], point[2], J, worst_y]]
    reason = 'maximum sweeps'
    saved = {tuple(np.round(point, 6)): (J, worst_y)}  # no design is run twice

    for sweep in range(1, 11):  # One sweep tests D, then L, then R.
        improved = False
        for axis_number in range(3):
            best_point = point.copy()
            best_J = J
            best_y = worst_y
            for direction in [-1, 1]:
                trial = point.copy()
                trial[axis_number] += direction * steps[axis_number]
                if np.any(trial < lower) or np.any(trial > upper):
                    continue
                key = tuple(np.round(trial, 6))
                if key not in saved:
                    saved[key] = evaluate_design(trial[0], trial[1], trial[2],
                                                 a0, a1, speeds, weights, tf, N,
                                                 measurement_start)[:2]
                trial_J, trial_y = saved[key]

                if (np.isfinite(trial_J) and np.isfinite(trial_y)
                        and trial_y <= motion_limit and trial_J > best_J):
                    best_point = trial.copy()
                    best_J = trial_J
                    best_y = trial_y

            if best_J > J:
                point = best_point
                J = best_J
                worst_y = best_y
                improved = True

        history.append([sweep, point[0], point[1], point[2], J, worst_y])
        if not improved:
            steps = steps / 2
            if np.all(steps < np.array([1.0, 2.0, 0.1])):
                reason = 'step sizes below the stopping limits'
                break

    return point, J, worst_y, np.asarray(history), reason
