import unittest
import numpy as np
from sun_driven_scba import VibronicBath,solve,spin_response,dc_response
from sun_intersite_transport import SIGMA
from sun_intersite_transport import KB, ROOT
from junction_transport import shifted


class DrivenTests(unittest.TestCase):
    def test_convolution_matches_shifted_definition(self):
        rng=np.random.default_rng(4);a=rng.normal(size=(101,4,4))+1j*rng.normal(size=(101,4,4))
        gn=a@a.conj().transpose(0,2,1);gp=.7*gn
        q=np.array([np.diag([1.,0.,1.,0.]),np.diag([0.,1.,0.,1.])])
        bath=VibronicBath([3,7],[.01,.02],.01);number=np.array([[.3,.4],[.2,.1]])
        actual_i,actual_o,_=bath.self_energy(gn,gp,q,number)
        expected_i=np.zeros_like(gn);expected_o=np.zeros_like(gp)
        for operator,occ in zip(q,number):
            for off,w,n in zip(bath.offsets,bath.weights_eV2,occ):
                expected_i+=w*operator@((n+1)*shifted(gn,int(off))+n*shifted(gn,-int(off)))@operator
                expected_o+=w*operator@((n+1)*shifted(gp,-int(off))+n*shifted(gp,int(off)))@operator
        np.testing.assert_allclose(actual_i,expected_i,atol=1e-13)
        np.testing.assert_allclose(actual_o,expected_o,atol=1e-13)

    def test_equilibrium_events_obey_bose_balance(self):
        energy=np.linspace(-1,1,1001);f=1/(1+np.exp(energy/(KB*300)))
        spectrum=np.exp(-energy**2/.1)[:,None,None]*np.eye(2)
        bath=VibronicBath([25,50],[.01,.02],.002)
        a,b=bath.events(f[:,None,None]*spectrum,(1-f)[:,None,None]*spectrum,np.array([np.eye(2)]),energy)
        np.testing.assert_allclose(a/b,np.exp(-bath.energies/(KB*300))[None,:],rtol=1e-12)
        np.testing.assert_allclose((bath.bose+1)*a-bath.bose*b,0,atol=1e-13)

    def test_spin_free_equilibrium_and_charge_balance(self):
        h=np.kron(np.eye(2),np.array([[0.,.03],[.03,.02]]))
        q=np.array([np.diag([1.,0.,1.,0.]),np.diag([0.,1.,0.,1.])])
        energy=np.linspace(-1,1,1001);bath=VibronicBath([20],[.0001],.002)
        equilibrium=solve(h,q,bath,energy,gamma=.05,mu=(0.,0.),tolerance=1e-11)
        np.testing.assert_allclose(equilibrium['report']['particle_into_device_per_ps'],0,atol=1e-9)
        driven=solve(h,q,bath,energy,gamma=.05,mu=(.03,-.03),tolerance=1e-11)
        np.testing.assert_allclose(driven['report']['lead_pauli_spin_into_device_per_ps'],0,atol=1e-12)
        self.assertLess(abs(driven['report']['charge_balance_per_ps']),1e-8)

    def test_response_complex_linearity(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(101,4,4))+1j*rng.normal(size=(101,4,4))
        q=np.array([np.diag([1.,0.,1.,0.]),np.diag([0.,1.,0.,1.])])
        bath=VibronicBath([3],[.01],.01);n=np.tile(bath.bose,(2,1))
        a=bath.linear_self_energy(x,.7*x,q,n);b=bath.linear_self_energy(1j*x,.7j*x,q,n)
        for aa,bb in zip(a,b):np.testing.assert_allclose(bb,1j*aa,atol=1e-13)

    def test_static_vertex_response_matches_finite_difference(self):
        h=np.kron(np.eye(2),np.array([[0.,.03],[.03,.02]]))
        q=np.array([np.diag([1.,0.,1.,0.]),np.diag([0.,1.,0.,1.])])
        spin=np.diag([1.,1.,-1.,-1.]);energy=np.linspace(-2,2,2001)
        bath=VibronicBath([20],[.0001],.002);kwargs=dict(gamma=.05,mu=(0.,0.),tolerance=1e-12)
        equilibrium=solve(h,q,bath,energy,**kwargs)
        response=spin_response(equilibrium,h,q,spin,bath,.05,(0.,0.),0.,tolerance=1e-12)
        step=1e-5
        plus=solve(h-step*spin/2,q,bath,energy,**kwargs);minus=solve(h+step*spin/2,q,bath,energy,**kwargs)
        derivative=np.trace(spin@(plus['density']-minus['density'])).real/(2*step)
        self.assertAlmostEqual(response['susceptibility_real_per_eV']/derivative,1,places=6)
        self.assertLess(response['continuity_norm'],1e-8)

    def test_feedback_dc_vertex_matches_finite_difference(self):
        h=np.kron(np.eye(2),np.array([[0.,.03],[.03,.02]]))
        q=np.array([np.diag([1.,0.,1.,0.]),np.diag([0.,1.,0.,1.])])
        energy=np.linspace(-1,1,1001);bath=VibronicBath([20],[.0001],.002)
        kwargs=dict(gamma=.05,tolerance=1e-12,occupation_tolerance=1e-10)
        equilibrium=solve(h,q,bath,energy,mu=(0.,0.),**kwargs)
        response=dc_response(equilibrium,h,q,bath,.05,(0.,0.),feedback=True,tolerance=1e-12)
        step=1e-4
        plus=solve(h,q,bath,energy,mu=(step/2,-step/2),feedback=True,**kwargs)
        minus=solve(h,q,bath,energy,mu=(-step/2,step/2),feedback=True,**kwargs)
        derivative=(plus['report']['particle_into_device_per_ps'][0]-minus['report']['particle_into_device_per_ps'][0])/(2*step)
        self.assertAlmostEqual(response['current_per_ps_eV'][0]/derivative,1,places=5)
        self.assertLess(abs(sum(response['current_per_ps_eV'])),1e-8)

    def test_spin_charge_onsager_with_phonons(self):
        rng=np.random.default_rng(18);n=4;a=rng.normal(size=(n,n));h=np.kron(np.eye(2),.02*(a+a.T)).astype(complex)
        for s in SIGMA:
            b=rng.normal(size=(n,n));h+=np.kron(s,.003j*(b-b.T))
        q0=np.kron(np.eye(2),np.diag([1.,.8,.2,0.]));q=np.array([q0,np.eye(2*n)-q0])
        energy=np.linspace(-1,1,1001);bath=VibronicBath([20],[.000025],.002)
        equilibrium=solve(h,q,bath,energy,gamma=.05,mu=(0.,0.),tolerance=1e-12)
        charge=dc_response(equilibrium,h,q,bath,.05,(0.,0.),tolerance=1e-12)
        spin=dc_response(equilibrium,h,q,bath,.05,(0.,0.),charge_direction=(0,0),spin_direction=(1,0),tolerance=1e-12)
        self.assertLess(abs(2*spin['current_per_ps_eV'][0]+charge['spin_current_per_ps_eV'][0][2]),1e-8)

    def test_material_operator_types_and_symmetries(self):
        for tag in ['equilibrium', 'stack3p6']:
            for n in [4, 8, 16, 32]:
                z=np.load(ROOT/'data/sun_material/driven'/tag/f'operators_{n}.npz')
                h,q,spin=z['h'],z['q'],z['spin'];r=np.kron(SIGMA[1],np.eye(n))
                self.assertEqual(h.shape,(2*n,2*n))
                np.testing.assert_allclose(h,h.conj().T,atol=1e-12)
                np.testing.assert_allclose(h,r@h.conj()@r,atol=1e-12)
                np.testing.assert_allclose(q.sum(0),np.eye(2*n),atol=1e-12)
                self.assertGreater(np.linalg.eigvalsh(q).min(),-1e-10)
                for s in spin:
                    np.testing.assert_allclose(s,s.conj().T,atol=1e-12)
                    np.testing.assert_allclose(s,-r@s.conj()@r,atol=1e-12)

    def test_sliding_derivatives_are_nested_and_time_reversal_even(self):
        folder=ROOT/'data/sun_material/driven/sliding'
        full=np.load(folder/'force_operators_32.npz')['derivative_components_eV_A']
        for n in [4, 8, 16, 32]:
            d=np.load(folder/f'force_operators_{n}.npz')['derivative_components_eV_A']
            indices=slice(16-n//2,16+n//2)
            np.testing.assert_allclose(d,full[:,:,indices,indices],atol=1e-13)
            r=np.kron(SIGMA[1],np.eye(n))
            for components in d:
                h=np.kron(np.eye(2),components[0])+sum(np.kron(s,c) for s,c in zip(SIGMA,components[1:]))
                np.testing.assert_allclose(h,h.conj().T,atol=1e-9)
                np.testing.assert_allclose(h,r@h.conj()@r,atol=1e-9)

    def test_orbital_operator_is_hermitian_and_time_reversal_odd(self):
        for tag in ['equilibrium', 'stack3p6']:
            for n in [4, 8, 16, 32]:
                z=np.load(ROOT/'data/sun_material/driven'/tag/f'operators_orbital_{n}.npz')
                r=np.kron(SIGMA[1],np.eye(n))
                for name in ['orbital_L_over_hbar','momentum_atomic_units']:
                    for operator in z[name]:
                        np.testing.assert_allclose(operator,operator.conj().T,atol=1e-10)
                        np.testing.assert_allclose(operator,-r@operator.conj()@r,atol=1e-10)

    def test_explicit_retarded_fock_spin_ward_and_vertex(self):
        rng=np.random.default_rng(18);n=4;a=rng.normal(size=(n,n));h=np.kron(np.eye(2),.02*(a+a.T)).astype(complex)
        for s in SIGMA:
            b=rng.normal(size=(n,n));h+=np.kron(s,.003j*(b-b.T))
        q0=np.kron(np.eye(2),np.diag([1.,.8,.2,0.]));q=np.array([q0,np.eye(2*n)-q0])
        energy=np.linspace(-1,1,1001);bath=VibronicBath([20],[.000025],.002,retarded_form='explicit')
        eq=solve(h,q,bath,energy,gamma=.05,mu=(0.,0.),tolerance=1e-12)
        charge=dc_response(eq,h,q,bath,.05,(0.,0.),tolerance=1e-12)
        spin=dc_response(eq,h,q,bath,.05,(0.,0.),charge_direction=(0,0),spin_direction=(1,0),tolerance=1e-12)
        self.assertLess(abs(2*spin['current_per_ps_eV'][0]+charge['spin_current_per_ps_eV'][0][2]),1e-8)
        driven=solve(h,q,bath,energy,gamma=.05,mu=(.025,-.025),tolerance=1e-12)
        gr,gn,sr,si=(driven[k] for k in ['gr','gn','sr','si'])
        adj=lambda a:a.conj().transpose(0,2,1)
        collision=-1j*(sr@gn-gn@adj(sr)+si@adj(gr)-gr@si)
        total=collision.sum(0)*.002/(2*np.pi)
        for s in SIGMA:self.assertLess(abs(np.trace(np.kron(s,np.eye(n))@total)),1e-13)
        step=1e-4
        plus=solve(h,q,bath,energy,gamma=.05,mu=(step/2,-step/2),tolerance=1e-12)
        minus=solve(h,q,bath,energy,gamma=.05,mu=(-step/2,step/2),tolerance=1e-12)
        derivative=(plus['report']['particle_into_device_per_ps'][0]-minus['report']['particle_into_device_per_ps'][0])/(2*step)
        self.assertAlmostEqual(charge['current_per_ps_eV'][0]/derivative,1,places=5)

    def test_explicit_feedback_derivative(self):
        h=np.kron(np.eye(2),np.array([[0.,.03],[.03,.02]]))
        q=np.array([np.diag([1.,0.,1.,0.]),np.diag([0.,1.,0.,1.])])
        energy=np.linspace(-1,1,1001);bath=VibronicBath([20],[.0001],.002,retarded_form='explicit')
        kw=dict(gamma=.05,tolerance=1e-12,occupation_tolerance=1e-10,occupation_mixing=.8)
        eq=solve(h,q,bath,energy,mu=(0.,0.),**kw)
        response=dc_response(eq,h,q,bath,.05,(0.,0.),feedback=True,tolerance=1e-12)
        step=1e-4
        plus=solve(h,q,bath,energy,mu=(step/2,-step/2),feedback=True,**kw)
        minus=solve(h,q,bath,energy,mu=(-step/2,step/2),feedback=True,**kw)
        derivative=(plus['report']['particle_into_device_per_ps'][0]-minus['report']['particle_into_device_per_ps'][0])/(2*step)
        self.assertAlmostEqual(response['current_per_ps_eV'][0]/derivative,1,places=5)

    def test_explicit_static_spin_vertex(self):
        h=np.kron(np.eye(2),np.array([[0.,.03],[.03,.02]]))
        q=np.array([np.diag([1.,0.,1.,0.]),np.diag([0.,1.,0.,1.])])
        spin=np.diag([1.,1.,-1.,-1.]);energy=np.linspace(-2,2,2001)
        bath=VibronicBath([20],[.0001],.002,retarded_form='explicit');kw=dict(gamma=.05,mu=(0.,0.),tolerance=1e-12)
        eq=solve(h,q,bath,energy,**kw)
        response=spin_response(eq,h,q,spin,bath,.05,(0.,0.),0.,tolerance=1e-12)
        step=1e-5
        plus=solve(h-step*spin/2,q,bath,energy,**kw);minus=solve(h+step*spin/2,q,bath,energy,**kw)
        derivative=np.trace(spin@(plus['density']-minus['density'])).real/(2*step)
        self.assertAlmostEqual(response['susceptibility_real_per_eV']/derivative,1,places=6)
        self.assertLess(response['continuity_norm'],1e-8)


if __name__=='__main__':unittest.main()
