import unittest
import numpy as np
from scipy.linalg import expm
from sun_intersite_transport import (SIGMA,transfer,rotation,matched_uniform,
                                    marcus_kernel,alternating_charge_spin,block_rhs)
from sun_anharmonic_md import ACCEL,backbone_torsions
from sun_oligomer_modes import oligomer
from sun_coherent_control import transmission
from sun_intersite_downfold import dressed_projection
from sun_localization_check import threshold_localize


class AnharmonicTransportTests(unittest.TestCase):
    def test_acceleration_units(self):
        expected=1.602176634e-19/1e-10/1.66053906660e-27*1e-20
        self.assertAlmostEqual(ACCEL/expected,1,places=9)

    def test_quaternion_and_rotation(self):
        t=.2;b=np.array([.001,-.002,.003]);m=transfer(t,b);r=rotation(t,b)
        np.testing.assert_allclose(m.conj().T@m,(t*t+b@b)*np.eye(2),atol=1e-15)
        np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-14)
        self.assertAlmostEqual(np.linalg.det(r),1)

    def test_matched_ratio_and_conserved_axis(self):
        t=.02;b=np.array([.001,.003,-.002]);a=.6
        d,g=matched_uniform(t,b,a,1300)
        expected=4/a**2*((b@b)*np.eye(3)-np.outer(b,b))/(t*t+b@b)
        np.testing.assert_allclose(g/d,expected,atol=1e-14)
        np.testing.assert_allclose(g@b,0,atol=1e-14)

    def test_single_spin_channel_matches_generator(self):
        t=.1;b=np.array([.003,0,.01]);k=25
        _,g=matched_uniform(t,b,1,k)
        rho=(np.eye(2)+SIGMA[0])/2;m=transfer(t,b)
        result=k*(m@rho@m.conj().T+m.conj().T@rho@m-2*(t*t+b@b)*rho)
        ds=np.array([np.trace(s@result).real for s in SIGMA])
        np.testing.assert_allclose(ds,-g[:,0],atol=1e-14)

    def test_arbitrary_channels_no_generation_or_inverse(self):
        rng=np.random.default_rng(734);p=np.array([.2,.3,.5])
        rho=np.array([q*np.eye(2)/2 for q in p])
        spin=np.array([p[i]*(np.eye(2)+.8*SIGMA[i])/2 for i in range(3)])
        for _ in range(20):
            links=[(i,j,float(rng.uniform(.1,3)),transfer(rng.normal(),rng.normal(size=3)))
                   for i in range(3) for j in range(3) if i!=j]
            rhs=block_rhs(rho,links);other=block_rhs(spin,links)
            for r in rhs:np.testing.assert_allclose(r,np.trace(r)*np.eye(2)/2,atol=1e-13)
            np.testing.assert_allclose(np.trace(rhs,axis1=1,axis2=2),np.trace(other,axis1=1,axis2=2),atol=1e-13)
            self.assertAlmostEqual(np.trace(rhs,axis1=1,axis2=2).sum().real,0)

    def test_detailed_balance(self):
        delta=.02;kt=8.617333262145e-5*300
        self.assertAlmostEqual(marcus_kernel(delta,.15,300)/marcus_kernel(-delta,.15,300),np.exp(-delta/kt))

    def test_alternating_equal_site_limit(self):
        t=.1;b=np.array([.001,.002,.003]);a=.7;k=100
        d,g=matched_uniform(t,b,a,k);da,rates=alternating_charge_spin(t,b,a,k,k)
        self.assertAlmostEqual(d,da)
        np.testing.assert_allclose(rates[:3],np.linalg.eigvalsh(g),atol=1e-14)

    def test_backbone_torsions(self):
        torsions=backbone_torsions(oligomer(2))
        self.assertGreaterEqual(len(torsions),3)
        for inds in torsions:self.assertEqual(len(set(inds)),4)

    def test_elastic_spin_free_control(self):
        h=np.kron(np.eye(2),np.array([[.1,.02],[.02,-.03]]))
        left=np.kron(np.eye(2),np.diag([.05,.01]));right=.06*np.eye(4)-left
        total,spin,reverse=transmission(h,left,right,.02)
        np.testing.assert_allclose(spin,0,atol=1e-14)
        self.assertAlmostEqual(total,reverse)
        self.assertGreater(total,0)

    def test_elastic_time_reversal_and_positivity(self):
        rng=np.random.default_rng(12);n=4
        a=rng.normal(size=(n,n));h=np.kron(np.eye(2),(a+a.T)*.01).astype(complex)
        for s in SIGMA:
            b=rng.normal(size=(n,n));h+=np.kron(s,1j*(b-b.T)*.001)
        left=np.kron(np.eye(2),np.diag([.04,.03,.02,.01]));right=.05*np.eye(2*n)-left
        reversal=np.kron(SIGMA[1],np.eye(n))
        np.testing.assert_allclose(h,reversal@h.conj()@reversal,atol=1e-14)
        for e in [-.1,0,.1]:
            total,spin,reverse=transmission(h,left,right,e)
            self.assertLessEqual(np.linalg.norm(spin),total+1e-13)
            self.assertAlmostEqual(total,reverse)

    def test_dressed_isometry(self):
        h=np.array([[0.,.1,.02],[.1,.2,.01],[.02,.01,1.]])
        p=np.eye(3)[:,:2];energy=.05
        eff,distance,metric,orth=dressed_projection(h,p,energy)
        self.assertAlmostEqual(distance,.95)
        self.assertGreater(metric,0)
        self.assertLess(orth,1e-13)
        w=np.vstack([np.eye(2),h[2,:2]/(energy-h[2,2])])
        norm=w.T@w;heff=h[:2,:2]+np.outer(h[:2,2],h[2,:2])/(energy-h[2,2])
        np.testing.assert_allclose(w.T@h@w,heff+energy*(norm-np.eye(2)),atol=1e-14)

    def test_population_partition_does_not_force_equal_ranks(self):
        v,purity,ranks,gap=threshold_localize(np.eye(4),np.arange(-4.,0),np.eye(4),np.eye(4),np.array([0,0,0,1]),4,4)
        self.assertEqual(ranks,[3,1]);self.assertEqual(purity,[0.,1.])
        np.testing.assert_allclose(abs(v),np.eye(4)[:,[2,3]],atol=1e-14)
        self.assertAlmostEqual(gap,.5)

    def test_alternating_diffusion_against_bloch_curvature(self):
        alpha=.3;beta=2.;a=.6;k=1e-4
        generator=np.array([[-2*alpha,2*beta*np.cos(k*a)],[2*alpha*np.cos(k*a),-2*beta]])
        rate=max(np.linalg.eigvals(generator).real)
        self.assertAlmostEqual(-rate/k**2,2*a*a*alpha*beta/(alpha+beta),places=7)

    def test_static_chain_spin_helix_is_conserved(self):
        t=.1;b=np.array([.01,-.02,.005]);u=transfer(t,b)/np.sqrt(t*t+b@b)
        rho0=(np.eye(2)+SIGMA[2])/2
        states=[]
        for n in range(7):
            un=np.linalg.matrix_power(u,n);states.append(un@rho0@un.conj().T)
        for n in range(1,6):
            rhs=u@states[n-1]@u.conj().T+u.conj().T@states[n+1]@u-2*states[n]
            np.testing.assert_allclose(rhs,0,atol=1e-14)
            spin=np.array([np.trace(s@states[n]).real for s in SIGMA])
            self.assertAlmostEqual(np.linalg.norm(spin),1)

    def test_complex_path_amplitude_identity(self):
        rng=np.random.default_rng(208)
        for _ in range(20):
            a=rng.normal()+1j*rng.normal()
            b=rng.normal(size=3)+1j*rng.normal(size=3)
            m=a*np.eye(2)+1j*np.einsum('a,aij->ij',b,SIGMA)
            scalar=abs(a)**2+np.vdot(b,b)
            vector=1j*(a.conjugate()*b-a*b.conj()+np.cross(b,b.conj()))
            np.testing.assert_allclose(m@m.conj().T,scalar*np.eye(2)+np.einsum('a,aij->ij',vector,SIGMA),atol=1e-13)
            self.assertLessEqual(np.linalg.norm(vector),scalar.real+1e-13)


if __name__=='__main__':unittest.main()
