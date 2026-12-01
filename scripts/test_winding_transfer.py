import unittest
from dataclasses import replace
import numpy as np
from junction_transport import Junction
from momentum_scattering import scattering
from winding_transfer import ScatteringMap, summary


class WindingTransfer(unittest.TestCase):
    def test_dense_vacuum(self):
        for w in (True,False):
            m=Junction(sites=5,winding=w)
            p,q,error=ScatteringMap(m,3,temperature=0).evaluate(1.2)
            old=scattering(m,states=3)
            r=summary(p)
            self.assertAlmostEqual(r["T"],old["transmission"],places=12)
            self.assertAlmostEqual(r["P0"],old["polarization"],places=12)
            self.assertLess(error,1e-12)
            self.assertTrue((p>=q-1e-15).all())

    def test_elastic_matching(self):
        m=Junction(sites=5,eta=0)
        flat=replace(m,winding=False)
        for j in range(m.sites-1):
            sl=slice(2*j,2*j+2),slice(2*j+2,2*j+4)
            mats=[v.operators()[0][sl] for v in (m,flat)]
            np.testing.assert_allclose(mats[0].conj().T@mats[0],mats[1].conj().T@mats[1],atol=1e-14)
        res=[summary(ScatteringMap(v).evaluate(.9)[0]) for v in (m,flat)]
        self.assertAlmostEqual(res[0]["T"],res[1]["T"],places=13)
        for r in res:
            self.assertAlmostEqual(r["P0"],0.,places=13)
            self.assertAlmostEqual(r["T_plus"],r["T_minus"],places=13)

    def test_thermal_columns_and_mirror(self):
        m=Junction(sites=5)
        p,_,e=ScatteringMap(m).evaluate(1.)
        pm,_,em=ScatteringMap(replace(m,chi=-1)).evaluate(1.)
        self.assertLess(max(e,em),3e-13)
        np.testing.assert_allclose(p.sum(axis=(0,1)),1,atol=1e-13)
        np.testing.assert_allclose(p,pm[:,::-1,::-1],atol=1e-13)
        r=summary(p)
        self.assertAlmostEqual(r["P0"],r["charge_asymmetry"]+r["flip_asymmetry"],places=13)
        # Spin-selective exit makes the mixed beam a charge-weighted mean.
        self.assertAlmostEqual(r["P0"],(r["T_plus"]*r["P_plus"]+r["T_minus"]*r["P_minus"])/(2*r["T"]),places=13)
