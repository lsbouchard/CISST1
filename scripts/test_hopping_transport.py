#!/usr/bin/env python3
"""Independent operator, quadrature, and random-clock checks for hopping."""

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm

from hopping_transport import active_kraus, exit_polarization, poisson_population

SZ = np.diag([1.0, -1.0])


class HoppingTests(unittest.TestCase):
    def test_trace_preserving_and_positive_choi(self):
        for a in (0, 0.02, 0.5, 0.999, 1):
            for target in (-1, -0.7, 0, 0.3, 1):
                operators = active_kraus(a, target)
                np.testing.assert_allclose(sum(k.conj().T @ k for k in operators), np.eye(2), atol=2e-15)
                vectors = [k.reshape(4, order="F") for k in operators]
                choi = sum(np.outer(v, v.conj()) for v in vectors)
                self.assertGreaterEqual(np.linalg.eigvalsh(choi).min(), -2e-15)

    def test_full_bloch_map(self):
        rho = np.array([[0.6, 0.1 - 0.2j], [0.1 + 0.2j, 0.4]])
        a, target = 0.72, -0.4
        mapped = sum(k @ rho @ k.conj().T for k in active_kraus(a, target))
        self.assertAlmostEqual(np.trace(SZ @ mapped).real, a * 0.2 + (1 - a) * target)
        self.assertAlmostEqual(abs(mapped[0, 1] - np.sqrt(a) * rho[0, 1]), 0)

    def test_exit_against_matrix_iteration(self):
        for a, target, r, gamma in ((0.98, 0.8, 4, 1), (0, -1, 2, 3), (1, 0.4, 2, 0)):
            q = quad(lambda t: r * np.exp(-(r + gamma) * t), 0, np.inf)[0]
            rho = np.eye(2) / 2
            operators = active_kraus(a, target)
            for m in range(21):
                self.assertAlmostEqual(np.trace(SZ @ rho).real,
                                       float(exit_polarization(m, a, target, r, gamma)), places=12)
                waited = q * rho + (1 - q) * np.eye(2) / 2
                rho = sum(k @ waited @ k.conj().T for k in operators)

    def test_loss_free_clock_independence(self):
        for r in (1e-12, 1, 1e15):
            self.assertAlmostEqual(float(exit_polarization(100, 0.98, 0.7, r)), 0.7 * (1 - 0.98**100))

    def test_poisson_against_population_generator(self):
        a, target, r, gamma = 0.73, -0.6, 4.2, 0.7
        up = r * (1 - a) * (1 + target) / 2 + gamma / 2
        down = r * (1 - a) * (1 - target) / 2 + gamma / 2
        generator = np.array([[-down, up], [down, -up]])
        for time in (0, 0.01, 0.4, 10):
            population = expm(time * generator) @ np.array([0.5, 0.5])
            self.assertAlmostEqual(population[0] - population[1],
                                   float(poisson_population(time, a, target, r, gamma)), places=13)

    def test_poisson_count_average(self):
        # Average the exact fixed-count result, not a deterministic mean count.
        from scipy.stats import poisson
        t, r, a, target = 0.6, 5, 0.65, 0.9
        count = np.arange(101)
        result = np.sum(poisson.pmf(count, r * t) * exit_polarization(count, a, target))
        self.assertAlmostEqual(result, float(poisson_population(t, a, target, r)), places=13)

    def test_bounds_symmetry_and_waiting_loss(self):
        rates = np.logspace(-4, 4, 100)
        positive = np.array([exit_polarization(30, 0.8, 0.6, r, 1) for r in rates])
        self.assertTrue(np.all(np.diff(positive) >= 0))
        self.assertTrue(np.all((positive >= 0) & (positive <= 0.6)))
        np.testing.assert_allclose(exit_polarization(np.arange(100), 0.8, -0.6),
                                   -exit_polarization(np.arange(100), 0.8, 0.6))
        self.assertEqual(float(exit_polarization(20, 1, 1)), 0)
        self.assertEqual(float(exit_polarization(0, 0, 1)), 0)

    def test_invalid_inputs(self):
        for args in ((2.1, 0.2, 1), (-1, 0.2, 1), (2, -0.2, 1), (2, 0.2, 2), (2, float("nan"), 1)):
            with self.assertRaises(ValueError):
                exit_polarization(*args)
        with self.assertRaises(ValueError):
            poisson_population(-1, 0.5, 0.3, 1)


if __name__ == "__main__":
    unittest.main()
