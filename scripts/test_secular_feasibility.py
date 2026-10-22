#!/usr/bin/env python3
import unittest
import numpy as np
from secular_feasibility import construct
from matched_hopping_feasibility import matched_map


class SecularTests(unittest.TestCase):
    def test_projected_thermal_generator(self):
        row,rates,weights=construct(65,'compact',noise=.001)
        self.assertLess(row['unital_block_error'],1e-15)
        self.assertLess(row['detailed_balance_error'],1e-14)
        self.assertLess(row['symmetry_error'],1e-14)
        self.assertGreater(min(rates),-1e-12)
        self.assertGreaterEqual(min(weights),0.)
        self.assertAlmostEqual(sum(weights),1.,places=12)
        other,rates2,weights2=construct(65,'compact',noise=.002)
        np.testing.assert_allclose(rates2,4*rates,atol=1e-14)
        self.assertAlmostEqual(other['integrated_time_ps']/row['integrated_time_ps'],.25,places=7)

    def test_contact_scaling_with_gapped_acoustic_bath(self):
        one,_,_=construct(17,'polymer_geometry',noise=.001,contact=.05)
        two,_,_=construct(17,'polymer_geometry',noise=.001,contact=.025)
        self.assertEqual(one['active_directed_transitions'],0)
        self.assertAlmostEqual(two['integrated_time_ps']/one['integrated_time_ps'],4.,places=10)
        self.assertEqual(one['predicted_dc_polarization'],0.)

    def test_rate_matched_kraus_channel(self):
        fit=matched_map(1.55127,.5,70.,400.)
        identity=np.eye(2)
        operators=fit['operators']
        np.testing.assert_allclose(sum(k@k.conj().T for k in operators),identity,atol=1e-14)
        np.testing.assert_allclose(sum(k.conj().T@k for k in operators),identity,atol=1e-14)
        rates=np.sort(-np.linalg.eigvals(fit['generator']).real)
        np.testing.assert_allclose(rates,[0.,1/400,1/70,1/70],atol=1e-14)


if __name__=='__main__':
    unittest.main(verbosity=2)
