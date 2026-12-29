"""diameter in mm, mass in g; return intercept and slope."""
import numpy as np


def fit_cylinder_mass(diameter, mass):
    diameter = np.array(diameter, dtype=float)
    mass = np.array(mass, dtype=float)

    if diameter.ndim != 1 or mass.ndim != 1:
        raise ValueError('Diameter and mass must be one-dimensional arrays.')
    if len(diameter) != len(mass) or len(diameter) < 2:
        raise ValueError('Provide at least two paired diameters and masses.')
    if not np.all(np.isfinite(diameter)) or not np.all(np.isfinite(mass)):
        raise ValueError('Diameter and mass must contain finite numbers.')

    mean_diameter = np.mean(diameter)
    mean_mass = np.mean(mass)
    denominator = np.sum((diameter - mean_diameter)**2)
    if denominator == 0:
        raise ValueError('The diameters cannot all be identical.')

    a1 = np.sum((diameter - mean_diameter)*(mass - mean_mass)) / denominator
    a0 = mean_mass - a1*mean_diameter
    return a0, a1
