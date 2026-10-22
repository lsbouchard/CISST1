#!/usr/bin/env python3
"""Independent checks of field/transit bounds and spatial bath sampling."""
import unittest
import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm, eigh
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from alignment_bounds import maximum, response, thermal_budget, geometry
from spatial_bath import spectrum, affinity, log_branch_spectrum, sampled_dynamics, infer_affinity, inversion_threshold
from hahn_transport import Helix, SZ, dissipator


class AlignmentEnvelopeTests(unittest.TestCase):
    def test_global_optimizer(self):
        for c in np.geomspace(1e-5, 100, 30):
            x, peak = maximum(c)
            other = minimize_scalar(lambda y: -float(response(np.exp(y), c)),
                                    bounds=(-15, 12), method="bounded")
            self.assertAlmostEqual(peak, -other.fun, delta=2e-11)
            self.assertGreater(x, 0)
            self.assertLessEqual(peak, min(1, c))

    def test_random_pointwise_bound(self):
        rng = np.random.default_rng(4817)
        for _ in range(1000):
            zeta, r = rng.uniform(-3, 3), rng.uniform(.01, 10)
            c, d = geometry(zeta, r)
            budget, x = 10**rng.uniform(-6, 3), 10**rng.uniform(-5, 4)
            value = d/c*response(x, budget)
            self.assertLessEqual(value, min(d/c, d/c*budget)+1e-14)

    def test_unique_derivative_sign(self):
        for c in [.001, .1, 1, 10]:
            x, peak = maximum(c)
            for scale in [.1, .5, 2, 10]:
                self.assertLess(float(response(x*scale, c)), peak)

    def test_small_budget_asymptotics(self):
        for c in [1e-4, 1e-5, 1e-6]:
            x, peak = maximum(c)
            leading = (3*c/4)**(1/3)
            self.assertAlmostEqual(x/leading, 1, delta=2*c**(2/3))
            self.assertAlmostEqual((1-peak/c)/leading**2, 1, delta=2*c**(2/3))

    def test_si_budget(self):
        self.assertAlmostEqual(thermal_budget(10, 300, 70e-12), .0114267692152991, delta=2e-16)
        self.assertAlmostEqual(thermal_budget(20, 300, 70e-12),
                               2*thermal_budget(10, 300, 70e-12))

    def test_zero_longitudinal_axis(self):
        c, d = geometry(2, .5)
        self.assertEqual(d, 0)
        self.assertEqual(d/c*maximum(.1)[1], 0)

    def test_validation(self):
        for bad in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                maximum(bad)
            with self.assertRaises(ValueError):
                thermal_budget(10, 300, bad)

    def test_extreme_dimensionless_budgets(self):
        x, peak = maximum(1e-240)
        self.assertAlmostEqual(x/(.75e-240)**(1/3), 1, delta=1e-12)
        self.assertAlmostEqual(peak/1e-240, 1, delta=1e-12)
        x, peak = maximum(1e240)
        self.assertAlmostEqual(x/np.sqrt(.5e240), 1, delta=1e-12)
        self.assertEqual(peak, 1)


class SpatialBathTests(unittest.TestCase):
    def test_affinity_reconstruction(self):
        for mach in [.1, .5, 1.2, 3, 5]:
            model = Helix(omega=mach, g=.01*mach)
            data = sampled_dynamics(model, mach)
            inferred = infer_affinity(data["Pz_exit"], model.axis[2], data["Gamma1"], 20*np.pi/mach)
            self.assertAlmostEqual(inferred, data["affinity"], delta=2e-12)
        for args in [(.5, 0, 1, 1), (.8, .3, 1, 1), (.1, .5, 0, 1)]:
            with self.assertRaises(ValueError):
                infer_affinity(*args)

    def test_stationary_bath_matches_original(self):
        model = Helix(omega_c=3.1, theta=.7)
        for w in [-20, -1, -1e-8, 0, 1e-8, 1, 20]:
            self.assertAlmostEqual(spectrum(w, 0, model.theta, model.omega_c),
                                   model.spectrum(w), delta=2e-15)

    def test_velocity_symmetry_and_positivity(self):
        for mach in [0, .3, .85, 1.3, 3, 10]:
            for w in [-3, -.1, 0, .1, 3]:
                self.assertGreater(spectrum(w, mach), 0)
                self.assertAlmostEqual(spectrum(w, mach), spectrum(w, -mach))

    def test_generalized_kms_identity(self):
        for mach in [.1, .8, 1.2, 3, 5]:
            gap, theta = .91*mach, .2
            logs = log_branch_spectrum(gap, mach, theta)
            d = 1-np.array([1., -1.])*mach
            # Lab frequencies include their sign: a creation contribution
            # to S_v(+nu) has negative lab frequency when d<0.
            lab_frequency = gap/d
            up_from_kms = logsumexp(logs-lab_frequency/theta)
            self.assertAlmostEqual(up_from_kms,
                                   logsumexp(log_branch_spectrum(-gap, mach, theta)), places=12)
            a = affinity(gap, mach, theta)
            self.assertGreaterEqual(a, min(lab_frequency/theta)-1e-13)
            self.assertLessEqual(a, max(lab_frequency/theta)+1e-13)

    def test_independent_broadened_integral(self):
        width = 1e-5
        theta = .2
        def weight(u):
            if u == 0:
                return theta, theta
            thermal = -np.expm1(-u/theta)
            emission = u*np.exp(-u)/thermal
            return emission, emission*np.exp(-u/theta)
        for mach, frequency in [(0, .7), (.4, -.7), (2.1, .7)]:
            total = 0.
            for d in [1-mach, 1+mach]:
                # Resolve each Lorentzian peak by u=root+epsilon*tan(t).
                for component, sign in [(0, 1), (1, -1)]:
                    root, epsilon = sign*frequency/d, width/abs(d)
                    lo, hi = np.arctan(-root/epsilon), np.arctan((40-root)/epsilon)
                    def integrand(t):
                        return weight(root+epsilon*np.tan(t))[component]/(2*np.pi*abs(d))
                    total += quad(integrand, lo, hi, epsabs=1e-10, limit=500)[0]
            self.assertAlmostEqual(total, spectrum(frequency, mach), delta=3e-5)

    def test_population_inversion(self):
        self.assertGreater(affinity(.91*.5, .5), 0)
        self.assertLess(affinity(.91*3, 3), 0)

    def test_exact_inversion_threshold(self):
        for ratio in [.2, .9, 1.5, 1.9]:
            critical = inversion_threshold(ratio)
            for theta in [.05, .2, 1., 5.]:
                self.assertAlmostEqual(affinity(ratio*critical, critical, theta), 0, delta=3e-12)
                self.assertGreater(affinity(ratio*(1+critical)/2, (1+critical)/2, theta), 0)
                self.assertLess(affinity(ratio*critical*1.1, critical*1.1, theta), 0)
        for ratio in [2., 3.]:
            self.assertTrue(np.isinf(inversion_threshold(ratio)))
            for mach in [1.1, 3, 10]:
                self.assertGreater(affinity(ratio*mach, mach), 0)

    def test_gksl_matrix_evolution(self):
        model = Helix(omega=3, g=.03)
        result = sampled_dynamics(model, 3)
        _, vec = eigh(model.hamiltonian)
        lower, upper = vec[:, 0], vec[:, 1]
        dephase = model.g*np.sqrt(spectrum(0, 3))/2*(
                   vec@np.diag(np.diag(vec.conj().T@model.coupling@vec))@vec.conj().T)
        jumps = [np.sqrt(result["gamma_down"])*np.outer(lower, upper.conj()),
                 np.sqrt(result["gamma_up"])*np.outer(upper, lower.conj()), dephase]
        basis = np.eye(4).reshape(4, 2, 2)
        generator = np.column_stack([(-1j*(model.hamiltonian@b-b@model.hamiltonian)
                                      +dissipator(b, jumps)).ravel() for b in basis])
        rho = (expm(generator*(20*np.pi/model.omega))@np.eye(2).ravel()/2).reshape(2, 2)
        self.assertAlmostEqual(np.trace(rho).real, 1)
        self.assertGreater(np.linalg.eigvalsh(rho).min(), 0)
        self.assertAlmostEqual(np.trace(SZ@rho).real, result["Pz_exit"], delta=2e-12)

    def test_zero_coupling_and_reversals(self):
        for mach in [.5, 3]:
            model = Helix(omega=mach, g=0)
            self.assertEqual(sampled_dynamics(model, mach)["Pz_exit"], 0)
            base = sampled_dynamics(Helix(omega=mach, g=.01*mach), mach)
            for chi, flow in [(-1, 1), (1, -1)]:
                opposite = sampled_dynamics(Helix(omega=mach, g=.01*mach, chi=chi, flow=flow),
                                            mach*flow)
                self.assertAlmostEqual(base["Pz_exit"], -opposite["Pz_exit"])

    def test_sonic_and_invalid_inputs(self):
        for mach in [-1, 1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                spectrum(.2, mach)
        with self.assertRaises(ValueError):
            spectrum(.2, 0, theta=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
