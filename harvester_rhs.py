"""Five rates for the state [y, velocity, voltage, wake, wake_rate]."""
import numpy as np

def harvester_rhs(t, state, p):
    y, velocity, voltage, wake, wake_rate = state
    # p is a dictionary with mass, stiffness, total_damping, theta,
    # capacitance, resistance, wake_frequency, force_scale, epsilon,
    # coupling, and diameter.

    # Acceleration from this trial state (used again in the wake equation).
    acceleration = (p['force_scale']*wake - p['total_damping']*velocity
                    - p['stiffness']*y + p['theta']*voltage) / p['mass']

    # Voltage rate: motion drives the voltage, the resistor drains it.
    voltage_rate = -(p['theta']*velocity + voltage/p['resistance']) / p['capacitance']

    # Wake oscillator acceleration.
    wf = p['wake_frequency']
    wake_acceleration = (-p['epsilon']*wf*(wake**2 - 1)*wake_rate
                         - wf**2*wake
                         + p['coupling']*acceleration/p['diameter'])

    return np.array([velocity, acceleration, voltage_rate, wake_rate,
                     wake_acceleration])
