"""inputs in mm; physical outputs in SI units."""
import numpy as np


def beam_properties(d_mm, length_mm, width_mm, thickness_mm, E, density, a0, a1):
    length_m = length_mm / 1000
    width = width_mm / 1000
    thickness = thickness_mm / 1000
    mc = (a0 + a1*d_mm) / 1000
    I = width*thickness**3 / 12
    stiffness = 3*E*I / length_m**3
    mass_per_length = density*width*thickness
    effective_mass = 0.236*mass_per_length*length_m + mc
    zeta = 0.0071
    structural_damping = 2*zeta*np.sqrt(stiffness*effective_mass)
    natural_frequency = np.sqrt(stiffness/effective_mass) / (2*np.pi)

    return (mc, stiffness, effective_mass, structural_damping,
            natural_frequency, I, mass_per_length)
