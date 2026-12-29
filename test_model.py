"""Numerical checks for the harvester model."""
import unittest

import numpy as np

from coordinate_search import coordinate_search
from cylinder_data import DIAMETERS_MM, MASSES_G
from fit_cylinder_mass import fit_cylinder_mass
from rk4_method import rk4_method
from simulate_harvester import simulate_harvester
from wind_weights import wind_weights


class ModelTests(unittest.TestCase):
    def test_mass_fit(self):
        expected = np.polynomial.polynomial.polyfit(DIAMETERS_MM, MASSES_G, 1)
        np.testing.assert_allclose(fit_cylinder_mass(DIAMETERS_MM, MASSES_G), expected)

    def test_rk4_harmonic_oscillator(self):
        _, states = rk4_method(lambda t, x: [x[1], -x[0]], 0, 2*np.pi, [1, 0], 100)
        np.testing.assert_allclose(states[-1], [1, 0], atol=1e-6)

    def test_wind_distribution(self):
        weights = wind_weights(0.5 + 0.1*np.arange(46))
        self.assertTrue(np.all(weights > 0))
        self.assertAlmostEqual(weights.sum(), 1)

    def test_case_b(self):
        fit = fit_cylinder_mass(DIAMETERS_MM, MASSES_G)
        power, motion, _, _ = simulate_harvester(30, 267, 2.46, 1, *fit, 60, 30000, 40)
        self.assertAlmostEqual(power, 17.266305, places=5)
        self.assertAlmostEqual(motion, 5.812270, places=5)

    def test_search_preserves_feasibility(self):
        fit = fit_cylinder_mass(DIAMETERS_MM, MASSES_G)
        _, _, _, history, _ = coordinate_search(
            [30, 267, 2.46], *fit, [1.0], [1.0], 22.5, 0.2, 100, 0.1)
        self.assertTrue(np.all(np.diff(history[:, 4]) >= 0))
        self.assertTrue(np.all(history[:, 5] <= 22.5))
