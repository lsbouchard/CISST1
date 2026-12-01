import unittest
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy import sparse
from scipy.sparse.linalg import spsolve

from alignment_bounds import maximum, response
from alignment_memory import MemoryMode, vec
from alignment_protocols import (constrained_maximum, required_budget,
    paired_observables, memory_preparations, interacting_gibbs_alignment,
    coherent_thermal_alignment, variable_budget)


class AlignmentProtocols(unittest.TestCase):
    def test_variable_optimum_schedule(self):
        y=1.38
        p=np.tanh(y)-y/np.cosh(y)**2
        duration=2*np.log(np.cosh(y))
        def rhs(u,state):
            x=np.arccosh(np.exp(u/2))
            return [np.tanh(x)-state[0],x]
        measured=solve_ivp(rhs,(0,duration),[0.,0.],rtol=1e-10,atol=1e-12).y[:,-1]
        np.testing.assert_allclose(measured,[p,variable_budget(p)],rtol=1e-9)
        self.assertLess(measured[1],required_budget(p))

    def test_inverse_envelope(self):
        for target in (.01, .1, .5, .9, .99):
            budget = required_budget(target)
            self.assertAlmostEqual(maximum(budget)[1], target, places=12)

    def test_interval_optimum(self):
        for budget in (.001, .1, 1., 10.):
            optimum, _ = maximum(budget)
            for lo, hi in ((optimum/10, optimum/2),
                           (optimum/2, optimum*2), (optimum*2, optimum*10)):
                gap, value = constrained_maximum(budget, lo, hi)
                self.assertTrue(lo <= gap <= hi)
                self.assertGreaterEqual(value + 1e-14,
                                        np.max(response(np.linspace(lo, hi, 5001), budget)))

    def test_invalid_parameters(self):
        for target in (-.1, 0., 1., np.nan):
            with self.assertRaises(ValueError):
                required_budget(target)
        with self.assertRaises(ValueError):
            constrained_maximum(1., 2., 1.)

    def test_memory_fixed_point(self):
        for g in (.02, .2, 2.):
            mode = MemoryMode(g, levels=10)
            times = np.linspace(0, 8., 41)
            values = memory_preparations(mode, times, preparation=.7)
            source, survival = paired_observables(*values.T, preparation=.7)
            np.testing.assert_allclose(source, mode.target*(1-survival), atol=2e-12)

    def test_common_residence_distribution(self):
        mode = MemoryMode(2., levels=10)
        generator, alignment, initial, _ = mode.generator()
        bath = 2*initial[:mode.levels, :mode.levels]
        inputs = [np.kron(np.diag([(1-a)/2, (1+a)/2]), bath) for a in (1., -1.)]
        for escape in (.01, 1., 100.):
            operator = escape*sparse.eye(generator.shape[0], format='csc')-generator
            values = [float(np.dot(vec(alignment.T),
                                  spsolve(operator, escape*vec(r))).real) for r in inputs]
            source, survival = paired_observables(*values)
            self.assertAlmostEqual(source, mode.target*(1-survival), places=11)

    def test_interacting_gibbs_diagonalization(self):
        x, y, levels = 2., .04, 24
        a = np.diag(np.sqrt(np.arange(1, levels)), 1)
        lower = np.array([[0., 0.], [1., 0.]])
        sz = np.diag([1., -1.])
        h = x*(np.kron(sz/2, np.eye(levels))
               + np.kron(np.eye(2), a.T@a))
        h += y*(np.kron(lower.T, a)+np.kron(lower, a.T))
        rho = expm(-h)
        rho /= np.trace(rho)
        measured = -np.trace(np.kron(sz, np.eye(levels))@rho)
        self.assertAlmostEqual(measured, interacting_gibbs_alignment(x, y), places=13)

    def test_gibbs_expansion(self):
        for x in (.2, 1., 2., 5.):
            y = .001*x
            r = np.exp(-x)
            expected = np.tanh(x/2)-y*y*r/(1+r)**2
            self.assertLess(abs(interacting_gibbs_alignment(x,y)-expected), 2e-12)

    def test_thermal_short_time_coefficient(self):
        g, t = .2, .01
        for x in (.1, .5, 2., 10.):
            nbar = 1/np.expm1(x)
            expected = g*g*t*t-g**4*(2*nbar+1)*t**4/3
            self.assertLess(abs(coherent_thermal_alignment(t,g,x)-expected), 2e-15)

    def test_variable_speed_exposure_bound(self):
        for amplitude in (.02, .5, 3.):
            for motion in ('forward', 'reversing', 'pausing'):
                def rhs(t, state):
                    omega = amplitude*(1+.8*np.sin(2*t))
                    if motion == 'reversing':
                        omega = amplitude*np.sin(2*t)
                    elif motion == 'pausing':
                        omega = amplitude*max(0., np.sin(2*t))**2
                    rate_b = .05+.8*np.sin(t)**2
                    rate_u = .2*np.cos(3*t)**2
                    return [rate_b*np.tanh(omega/2)-(rate_b+rate_u)*state[0],
                            abs(omega)]
                sol = solve_ivp(rhs, (0, 20), [0., 0.], rtol=1e-10, atol=1e-12,
                                dense_output=True)
                values = sol.sol(np.linspace(0,20,1001))
                # hbar/(kBT)=1 and Gamma_B <= .85 in these units.
                bound = np.minimum(1., .85*values[1]/2)
                self.assertTrue(np.all(np.abs(values[0]) <= bound+1e-10))


if __name__ == '__main__':
    unittest.main()
