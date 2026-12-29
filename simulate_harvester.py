"""Simulate one design at one constant wind speed."""
import numpy as np
from beam_properties import beam_properties
from harvester_rhs import harvester_rhs
from rk4_method import rk4_method

def simulate_harvester(d_mm, length_mm, resistance_MOhm, wind_speed,
                       a0, a1, tf, N, measurement_start):
    diameter = d_mm / 1000
    resistance = resistance_MOhm * 1e6
    initial_state = np.array([0, 0, 0, 0.1, 0], dtype=float)

    E = 73e9              # Pa, aluminum
    density = 2730        # kg/m^3
    width_mm = 32.5
    thickness_mm = 0.635
    cylinder_length = 0.203   # m
    rho_air = 1.194           # kg/m^3
    St = 0.10
    CL0 = 0.30
    CD_star = 2.0

    # Beam properties for this design.
    mc, stiffness, effective_mass, c_struct, fn, I, mbar = beam_properties(
        d_mm, length_mm, width_mm, thickness_mm, E, density, a0, a1)

    # Wind-dependent quantities.
    wake_frequency = 2*np.pi*St*wind_speed/diameter
    force_scale = 0.25*rho_air*wind_speed**2*diameter*cylinder_length*CL0
    c_fluid = 0.5*CD_star*rho_air*wind_speed*diameter*cylinder_length

    p = {'mass': effective_mass,
         'stiffness': stiffness,
         'total_damping': c_struct + c_fluid,
         'theta': 4.32e-5,
         'capacitance': 20.3e-9,
         'resistance': resistance,
         'wake_frequency': wake_frequency,
         'force_scale': force_scale,
         'epsilon': 0.30,
         'coupling': 12.0,
         'diameter': diameter}

    time, states = rk4_method(lambda t, x: harvester_rhs(t, x, p),
                              0, tf, initial_state, N)

    # An unstable run is reported as invalid (NaN).
    if not np.all(np.isfinite(states)):
        return np.nan, np.nan, time, states

    window = time >= measurement_start
    voltage = states[window, 2]
    y = states[window, 0]
    power_uW = np.mean(voltage**2 / resistance) * 1e6
    max_y_mm = np.max(np.abs(y)) * 1000
    return power_uW, max_y_mm, time, states
