"""General classical RK4 for scalar or vector first-order systems."""
import numpy as np

def rk4_method(fun, t0, tf, initial_state, N):
    """Return N+1 times and a state history with one complete state per row."""
    if N < 1 or int(N) != N or tf <= t0:
        raise ValueError('N must be a positive integer and tf must exceed t0.')
    N = int(N)
    initial_state = np.asarray(initial_state, dtype=float).reshape(-1)
    h = (tf - t0) / N
    time = np.linspace(t0, tf, N + 1)
    states = np.zeros((N + 1, len(initial_state)))
    states[0] = initial_state
    for n in range(N):
        t = time[n]
        x = states[n]
        k1 = np.asarray(fun(t, x), dtype=float).reshape(-1)
        k2 = np.asarray(fun(t + h/2, x + h*k1/2), dtype=float).reshape(-1)
        k3 = np.asarray(fun(t + h/2, x + h*k2/2), dtype=float).reshape(-1)
        k4 = np.asarray(fun(t + h, x + h*k3), dtype=float).reshape(-1)
        next_state = x + h*(k1 + 2*k2 + 2*k3 + k4)/6
        if not np.all(np.isfinite(next_state)) or np.any(np.abs(next_state) > 1e100):
            states[n+1:] = np.nan
            return time, states
        states[n+1] = next_state
    return time, states
