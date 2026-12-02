import unittest
import numpy as np
from scipy import sparse
from long_helix import Chain, Params, HB, replace


class LongHelixTests(unittest.TestCase):
    def test_strain_derivatives(self):
        from long_helix_sweep import strain_vertex
        p=Params()
        sl,eps,g,st,g0=strain_vertex(p)
        chord=2*p.radius_nm*np.sin(np.pi/p.turns_bp)
        def amplitudes(e):
            x=(chord*(1-.5*e))**2
            y=(p.rise_nm*(1+e))**2
            return np.array([(1-.5*e)*(1+e)/(x+y)**2,(-.81+4.05*y/(x+y))/(x+y)])
        a=1.e-6
        slopes=(amplitudes(a)-amplitudes(-a))/(2*a*amplitudes(0))
        np.testing.assert_allclose([sl,st],slopes,rtol=1.e-8)
        np.testing.assert_allclose([g,g0],eps*slopes*[p.soc,p.t],rtol=1.e-8)

    def test_couplings_and_mirror(self):
        ref=Params(g=1.5)
        c=Chain(ref,160)
        d=Chain(replace(ref,g=3.),160)
        np.testing.assert_allclose(d.W.data,4*c.W.data)
        np.testing.assert_allclose(c.W@np.ones(len(c.v)),c.r)
        f=sparse.diags(c.pi)@c.W
        self.assertLess(max(abs((f-f.T).data)),1.e-14)
        a=c.transmitted(50,20)
        b=Chain(replace(ref,chi=-1),160).transmitted(50,20)
        self.assertAlmostEqual(a["P0"],-b["P0"],places=11)
        self.assertAlmostEqual(a["P_plus"],-b["P_minus"],places=11)
        self.assertAlmostEqual(a["T_plus"],b["T_minus"],places=11)
        self.assertAlmostEqual(a["transit_R_ps"],b["transit_R_ps"],places=11)
        self.assertAlmostEqual(c.clocks()["T1_beam_e_ps"],4*d.clocks()["T1_beam_e_ps"],places=9)

    def test_collisionless_flight(self):
        c=Chain(Params(g=0.),64)
        a=c.transmitted(78,6)
        self.assertAlmostEqual(a["T"],1.)
        self.assertAlmostEqual(a["P0"],0.)
        self.assertAlmostEqual(a["D"],c.nz**2)
        self.assertAlmostEqual(a["transit_R_ps"],a["ballistic_ps"])
        self.assertTrue(np.isinf(c.clocks()["T1_beam_e_ps"]))

    def test_lab_bond_spectrum_and_vertex(self):
        from junction_transport import Junction
        from hahn_transport import SZ
        p=Params()
        c=Chain(p,100)
        delta=2*np.pi/p.turns_bp
        r=p.radius_nm*delta/p.rise_nm
        norm=np.hypot(np.cos(delta/2),r)
        m=Junction(t=p.t,step=delta,pitch_ratio=r,sites=3,
                   zeta=2*p.soc/(p.t*delta*norm),eta=2*p.g/(p.t*delta*norm))
        H,V=m.operators()
        rot=np.diag(np.exp(.5j*delta*SZ.diagonal()))
        B=rot.conj().T@H[:2,2:4]
        U=rot.conj().T@V[:2,2:4]
        for k in (.31,1.12,2.3):
            hk=np.exp(1j*k)*B+np.exp(-1j*k)*B.conj().T
            _,v=np.linalg.eigh(hk)
            self.assertAlmostEqual((v[:,0].conj()@SZ@v[:,0]).real,c.nz)
            self.assertAlmostEqual(np.linalg.norm(U,2),p.g)
            # The two split cosine bands have equal right-going speeds at a given E.
            rad=np.hypot(p.t,p.soc)
            self.assertLess(max(abs(HB*abs(c.v)-np.sqrt(4*rad**2-(c.E-2*p.t)**2))),1.e-9)

    def test_first_passage_and_two_state_alignment(self):
        c=object.__new__(Chain)
        c.h=np.array([1.,-1.,1.,-1.])
        c.v=np.array([50.,50.,-50.,-50.])
        c.nz=1.
        c.beam=np.array([.5,.5,0.,0.])
        c.W=sparse.csr_matrix([[0,1,0,0],[3,0,0,0],[0,0,0,1],[0,0,3,0.]])
        c.r=np.asarray(c.W.sum(axis=1)).ravel()
        a=c.transmitted(26,160)
        self.assertAlmostEqual(a["P0"],.5*(-np.expm1(-2)),places=5)
        self.assertAlmostEqual(a["D"],np.exp(-2),places=5)
        self.assertLess(abs(a["transit_R_ps"]-.5),1.e-6)
        # Persistent random walk with equal reversal rates at both velocities.
        c.W=sparse.csr_matrix(2*np.eye(4)[[2,3,0,1]])
        c.r=np.ones(4)*2
        a=c.transmitted(26,128)
        self.assertAlmostEqual(a["T"],.5,places=5)
        self.assertAlmostEqual(a["transit_R_ps"],.5*(1+1+1/3)/2,places=5)


if __name__=="__main__":
    unittest.main()
