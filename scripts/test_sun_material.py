#!/usr/bin/env python3
import unittest
import numpy as np
from scipy.linalg import expm, polar
from sun_hanle import slab_response,resonance_geometry,isotropic_shape,GAMMA_E,GAMMA_FM
from spin_phonon_vertices import compose,decompose,quantize,HBAR,PAULI
from sun_detector_dynamics import detector_decay,flux_integrated_time


class HanleTests(unittest.TestCase):
    def test_robin_balance(self):
        B=np.array([.02,.1,.3]);G=np.diag([1/70,1/100,1/100])
        from sun_hanle import cross_matrix
        r=slab_response(B,G,1.55,30.,[0,1,0],.1,.02)
        np.testing.assert_allclose(r['j0']+.1*r['s0'],[0,1,0],atol=1e-12)
        np.testing.assert_allclose(r['jd'],.02*r['sd'],atol=1e-12)
        np.testing.assert_allclose((G-cross_matrix(GAMMA_E*B))@r['integral_s'],r['j0']-r['jd'],atol=1e-12)

    def test_zero_field_reflecting(self):
        D,tau,d=1.55,70.,30.
        r=slab_response([0,0,0],np.eye(3)/tau,D,d,[0,1,0])
        ell=np.sqrt(D*tau)
        np.testing.assert_allclose(r['integral_j'],[0,ell*np.tanh(d/2/ell),0],atol=1e-12)
        np.testing.assert_allclose(r['integral_s'],[0,tau,0],atol=1e-12)

    def test_field_reversal(self):
        args=(np.eye(3)/70,1.55,30.,[0,1,0])
        plus=slab_response([0,0,.2],*args)
        minus=slab_response([0,0,-.2],*args)
        self.assertAlmostEqual(plus['integral_j'][1],minus['integral_j'][1],places=12)
        self.assertAlmostEqual(plus['integral_j'][0],-minus['integral_j'][0],places=12)

    def test_electron_precession_sign(self):
        # H_Z=+hbar*|gamma_e|*B*sigma_z/2 rotates an initial +x spin toward +y.
        rho=(PAULI[0]+PAULI[1])/2
        h=GAMMA_E*.2*PAULI[3]/2
        derivative=-1j*(h@rho-rho@h)
        self.assertAlmostEqual(np.trace(PAULI[2]@derivative).real,GAMMA_E*.2,places=14)
        r=slab_response([0,0,.2],np.eye(3)/70,1.55,30.,[1,0,0])
        self.assertGreater(r['integral_s'][1],0.)

    def test_resonance_equations(self):
        angles=np.linspace(0,180,37);theta=np.deg2rad(angles);M=.9
        B,m=resonance_geometry(angles,M)
        np.testing.assert_allclose(2*B*np.sin(theta-m),M*np.sin(2*m),atol=1e-10)
        a=B*np.cos(theta-m)
        np.testing.assert_allclose((a+M*np.cos(2*m))*(a-M*np.sin(m)**2),(2*np.pi*.006/GAMMA_FM)**2,atol=1e-10)

    def test_reflecting_analytic_against_matrix_solver(self):
        angles=np.array([0.,30.,70.,90.,110.,150.,180.]);tau=70.;D=1.55;d=30.
        B,m=resonance_geometry(angles,.9)
        y=[]
        for theta,field,mag in zip(np.deg2rad(angles),B,m):
            r=slab_response([0,field*np.cos(theta),field*np.sin(theta)],np.eye(3)/tau,D,d,[0,np.cos(mag),np.sin(mag)])
            y.append(r['integral_j'][1])
        np.testing.assert_allclose(np.asarray(y)/y[0],isotropic_shape(angles,tau,.9,d,D,'reflecting'),atol=1e-10)

    def test_normalized_detector_identity(self):
        G=np.diag([.008,.003,.01]);outputs=[]
        for field in np.linspace(0,.8,12):
            outputs.append(slab_response([0,0,field],G,1.,20.,[0,1,0])['integral_j'][1])
        outputs=np.asarray(outputs)
        a,b=2*outputs,-.13*outputs
        np.testing.assert_allclose(a/a[0],b/b[0],atol=1e-14)

    def test_density_analytic_against_matrix_solver(self):
        angles=np.array([0.,30.,70.,90.,110.,150.,180.]);tau=70.;D=1.55
        B,m=resonance_geometry(angles,.9)
        for d in [10.,100.]:
            y=[]
            for theta,field,mag in zip(np.deg2rad(angles),B,m):
                r=slab_response([0,field*np.cos(theta),field*np.sin(theta)],np.eye(3)/tau,D,d,[0,np.cos(mag),np.sin(mag)])
                y.append(r['integral_s'][1])
            np.testing.assert_allclose(np.asarray(y)/y[0],isotropic_shape(angles,tau,.9,d,D,'density'),atol=1e-10)

    def test_overlap_polar_gauge_alignment(self):
        rng=np.random.default_rng(20261010)
        raw=rng.normal(size=(8,8));h=raw+raw.T
        raw=rng.normal(size=(8,8));u=expm(.1*(raw-raw.T))
        rotation,_=polar(u)
        np.testing.assert_allclose(rotation@(u.T@h@u)@rotation.T,h,atol=1e-12)

    def test_pauli_decomposition(self):
        rng=np.random.default_rng(7)
        h=rng.normal(size=(12,12))+1j*rng.normal(size=(12,12));h=h+h.conj().T
        np.testing.assert_allclose(compose(decompose(h)),h,atol=1e-14)

    def test_moving_spectral_projector(self):
        a=np.array([[0.,.2,.3],[-.2,0.,0.],[-.3,0.,0.]])
        h0=np.diag([0.,1.,5.]);slopes=np.diag([.1,.2,.3])
        soc=np.array([[0.,0.,0.],[0.,0.,1j],[0.,-1j,0.]])
        c0=np.eye(3)[:,:2]
        def projected(q):
            u=expm(q*a);c=u[:,:2];w,_=polar(c0.T@c)
            h=u@(h0+q*slopes)@u.T
            hs=c.T@soc@c
            # Arbitrary internal orbital gauge cancels in the transported block.
            v=expm(q*np.array([[0.,.7],[-.7,0.]]));wv,_=polar(c0.T@c@v)
            np.testing.assert_allclose(w@hs@w.T,wv@v.T@hs@v@wv.T,atol=1e-14)
            return np.array([w@(c.T@h@c)@w.T,w@hs@w.T])
        step=1e-5
        derivative=(projected(step)-projected(-step))/(2*step)
        np.testing.assert_allclose(derivative[0],(a@h0-h0@a+slopes)[:2,:2],atol=1e-9)
        np.testing.assert_allclose(derivative[1],(soc@a-a@soc)[:2,:2],atol=1e-9)
        self.assertGreater(np.linalg.norm(derivative[1]),.1)

    def test_normal_mode_units_and_scaling(self):
        masses=np.array([2e-26]);modes=np.eye(3)[:,[0]];omega=np.array([1e13])
        d=np.zeros((3,2,2));d[0]=np.eye(2)*1e-9
        expected=1e-9*np.sqrt(HBAR/(2*masses[0]*omega[0]))
        np.testing.assert_allclose(quantize(d,masses,modes,omega)[0],np.eye(2)*expected,atol=1e-40)
        np.testing.assert_allclose(quantize(d,4*masses,modes,omega),quantize(d,masses,modes,omega)/2,atol=1e-40)
        with self.assertRaises(ValueError):
            quantize(d,masses,modes,np.array([0.]))
        with self.assertRaises(ValueError):
            quantize(d,masses,modes,np.array([np.nan]))

    def test_scalar_soc_same_mode_kramers_identity(self):
        M=.4*np.eye(2)+1j*(.1*PAULI[1]-.2*PAULI[2]+.3*PAULI[3])
        norm=.4**2+.1**2+.2**2+.3**2
        np.testing.assert_allclose(M@M.conj().T,norm*np.eye(2),atol=1e-15)
        # Spin input cannot change the scalar transfer probability in this limit.
        for s in PAULI[1:]:
            self.assertAlmostEqual(abs(np.trace(M@s@M.conj().T)),0.,places=14)
        # Splitting a single mode into independent scalar/SOC noise discards
        # interference: the full spin map differs even though the trace does not.
        spin=PAULI[1]
        scalar=.4*np.eye(2);soc=M-scalar
        self.assertGreater(np.linalg.norm(M@spin@M.conj().T-scalar@spin@scalar.conj().T-soc@spin@soc.conj().T),.1)

    def test_detector_transient_integrated_time(self):
        for d in [1.,10.,100.]:
            tau,D=70.,1.55
            n=2*np.arange(10000)+1
            rates=1/tau+D*(n*np.pi/d)**2
            ell=np.sqrt(D*tau)
            spectral=4*D/d*np.sum(1/rates**2)/(ell*np.tanh(d/(2*ell)))
            self.assertAlmostEqual(spectral,flux_integrated_time(tau,D,d),places=8)

    def test_detector_transient_limits(self):
        density,flux=detector_decay([0.,1.,10.,100.],70.,1.55,10.)
        self.assertEqual(density[0],1.)
        self.assertEqual(flux[0],1.)
        self.assertTrue(np.all(flux[1:]<density[1:]))
        self.assertTrue(np.all(flux[1:]>0))
        self.assertAlmostEqual(flux_integrated_time(1e9,1.55,10.),10.**2/(12*1.55),places=6)
        self.assertEqual(flux_integrated_time(1.,1.,1e6),.5)
        with self.assertRaises(ValueError):
            detector_decay([np.nan],70.,1.55,10.)
        with self.assertRaises(ValueError):
            flux_integrated_time(-1.,1.,10.)


if __name__=='__main__':
    unittest.main(verbosity=2)
