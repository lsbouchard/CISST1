#!/usr/bin/env python3
import unittest
import numpy as np
from scipy.linalg import expm
from kramers_hopping import TAU, kernel, polarization, quaternion


class KramersTests(unittest.TestCase):
    def test_quaternion_identity_and_unitality(self):
        rng = np.random.default_rng(21)
        for _ in range(100):
            t, d = rng.normal(), rng.normal(size=3)
            hop = quaternion(t, d)
            norm = t*t+d@d
            np.testing.assert_allclose(hop.conj().T@hop, norm*np.eye(2), atol=1e-13)
            np.testing.assert_allclose(hop@hop.conj().T, norm*np.eye(2), atol=1e-13)
            np.testing.assert_allclose(TAU[1]@hop.conj()@TAU[1], hop, atol=1e-13)

    def make_model(self):
        energies = np.array([0., .7])
        blocks = np.zeros((2, 2, 2, 2), dtype=complex)
        blocks[1, 0] = quaternion(.3, [.2, -.1, .4])
        blocks[0, 1] = blocks[1, 0].conj().T
        return energies, blocks, kernel(energies, blocks, 2.)

    def test_equilibrium_detailed_balance_and_trace(self):
        energies, _, generator = self.make_model()
        p = np.exp(-2*energies)
        p /= p.sum()
        rho = np.kron(np.diag(p), np.eye(2)/2)
        np.testing.assert_allclose(generator@rho.reshape(-1, order='F'), 0, atol=1e-14)
        trace = np.eye(4).reshape(-1, order='F')
        np.testing.assert_allclose(trace@generator, 0, atol=1e-14)

    def test_out_of_equilibrium_site_bias_is_not_spin_bias(self):
        _, _, generator = self.make_model()
        rho = np.diag([.5, .5, 0., 0.]).astype(complex)
        for time in (.1, 1., 20.):
            result = (expm(time*generator)@rho.reshape(-1, order='F')).reshape(4, 4, order='F')
            np.testing.assert_allclose(polarization(result), 0, atol=1e-14)
            self.assertGreaterEqual(np.linalg.eigvalsh(result).min(), -1e-14)

    def test_spin_independent_escape_preserves_zero_output(self):
        _, _, generator = self.make_model()
        rho = np.diag([.5, .5, 0., 0.]).astype(complex)
        result = (expm(generator)@rho.reshape(-1, order='F')).reshape(4, 4, order='F')
        exit_block = result[2:, 2:]
        for s in TAU:
            self.assertAlmostEqual(np.trace(s@exit_block).real/np.trace(exit_block).real, 0)

    def test_biased_open_steady_state_and_physical_spin(self):
        _, _, generator = self.make_model()
        # Spin-independent escape and injection give a non-equilibrium steady current.
        loss = np.diag([.1, .1, .8, .8])
        generator -= (np.kron(np.eye(4), loss)+np.kron(loss.T, np.eye(4)))/2
        injection = np.diag([.5, .5, 0., 0.])
        rho = np.linalg.solve(-generator, injection.reshape(-1, order='F')).reshape(4, 4, order='F')
        self.assertGreater(np.trace(loss[2:, 2:]@rho[2:, 2:]).real, 0)
        for block in (rho[:2, :2], rho[2:, 2:]):
            np.testing.assert_allclose(block, np.trace(block)*np.eye(2)/2, atol=1e-14)
            # Any projected physical-spin component is traceless and TR-odd.
            physical_spin = .17*TAU[0]-.23*TAU[1]+.41*TAU[2]
            self.assertAlmostEqual(np.trace(physical_spin@block).real, 0)

    def test_invalid_time_reversal_and_reverse_hops(self):
        e, blocks, _ = self.make_model()
        blocks[1, 0] += .1*TAU[2]
        with self.assertRaises(ValueError):
            kernel(e, blocks, 2.)
        with self.assertRaises(ValueError):
            quaternion(0., [1., 2.])


if __name__ == '__main__':
    unittest.main()
