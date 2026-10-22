"""Independent checks of finite-memory alignment, not material validation."""
import unittest
import numpy as np
from scipy.linalg import expm
from alignment_memory import MemoryMode,alignment_budget,vec,lindblad


class AlignmentMemoryTests(unittest.TestCase):
    def test_trace_and_stationary_product(self):
        for g in [.02,.2,2.]:
            l,_,initial,equilibrium=MemoryMode(g,levels=8).generator()
            self.assertLess(np.linalg.norm(vec(np.eye(len(initial)))@l),1e-12)
            self.assertLess(np.linalg.norm(l@vec(equilibrium)),1e-12)

    def test_zero_coupling(self):
        mode=MemoryMode(0.,levels=4)
        values,_=mode.trajectory(np.linspace(0,10,31))
        np.testing.assert_allclose(values,0,atol=1e-13)
        self.assertAlmostEqual(mode.exit_state(.3)[0],0.,places=12)

    def test_exact_vacuum_amplitude(self):
        for g in [.05,.5]:
            times=np.linspace(0,20,201)
            values,_=MemoryMode(g,levels=2,thermal_gap=40).trajectory(times)
            d=np.lib.scimath.sqrt(1-16*g*g)
            amplitude=np.exp(-times/4)*(np.cosh(d*times/4)+np.sinh(d*times/4)/d)
            np.testing.assert_allclose(values,1-abs(amplitude)**2,atol=3e-12)

    def test_short_time_quadratic(self):
        g=.3;mode=MemoryMode(g,levels=12)
        l,a,initial,_=mode.generator()
        slope=np.dot(vec(a.T),l@vec(initial))
        curvature=np.dot(vec(a.T),l@(l@vec(initial)))
        self.assertLess(abs(slope),1e-12)
        self.assertAlmostEqual(curvature.real,2*g*g,places=8)

    def test_exponential_exit_resolvent(self):
        mode=MemoryMode(.2,levels=6)
        times=np.linspace(0,30,3001);values,_=mode.trajectory(times)
        exact,state=mode.exit_state(1.)
        numerical=np.trapezoid(np.exp(-times)*values,times)
        self.assertAlmostEqual(exact,numerical,places=9)
        self.assertAlmostEqual(np.trace(state).real,1.,places=12)
        self.assertGreater(np.linalg.eigvalsh(state).min(),-1e-12)

    def test_bath_cutoff(self):
        for g in [.2,2.]:
            for escape in [.01,1.,100.]:
                self.assertLess(abs(MemoryMode(g,levels=12).exit_state(escape)[0]-MemoryMode(g,levels=16).exit_state(escape)[0]),2e-8)

    def test_integral_resolvent_limit(self):
        mode=MemoryMode(.2,levels=8)
        integral=mode.integrated_deficit()
        escape=1e-6
        observed=(1-mode.exit_state(escape)[0]/mode.target)/escape
        self.assertLess(abs(observed/integral-1),1e-4)

    def test_completely_positive_augmented_map(self):
        l,_,initial,_=MemoryMode(.2,levels=2).generator();d=len(initial)
        channel=expm(l.toarray()*.7)
        choi=channel.reshape(d,d,d,d,order='F').transpose(0,2,1,3).reshape(d*d,d*d,order='F')
        self.assertGreater(np.linalg.eigvalsh(choi).min(),-1e-12)

    def test_projection_and_memory_resolvent(self):
        mode=MemoryMode(.3,levels=3);l,_,initial,_=mode.generator()
        l=l.toarray();d=len(initial);n=mode.levels
        bath=np.diag(np.exp(-mode.thermal_gap*np.arange(n)));bath/=np.trace(bath)
        projection=np.empty_like(l)
        for j in range(d*d):
            basis=np.eye(d*d)[:,j].reshape(d,d,order='F')
            reduced=np.einsum('aibi->ab',basis.reshape(2,n,2,n))
            projection[:,j]=vec(np.kron(reduced,bath))
        identity=np.eye(d*d);q=identity-projection
        np.testing.assert_allclose(projection@projection,projection,atol=1e-14)
        np.testing.assert_allclose(projection@l@projection,0,atol=1e-14)
        np.testing.assert_allclose(q@vec(initial),0,atol=1e-14)
        s=.7+.2j
        memory=projection@l@q@np.linalg.solve(s*identity-q@l@q,q@l@projection)
        exact=projection@np.linalg.solve(s*identity-l,projection)
        eliminated=projection@np.linalg.solve(s*identity-projection@l@projection-memory,projection)
        np.testing.assert_allclose(exact,eliminated,atol=1e-13)

    def test_budget_same_lifetime(self):
        time=np.linspace(0,6,31)
        for fraction in [0.,.1,.8,1.]:
            values=alignment_budget(fraction,1-fraction,.9,time)
            np.testing.assert_allclose(values,.9*fraction*(1-np.exp(-time)))
            self.assertLessEqual(np.max(values),.9*fraction)

    def test_thermal_channel_bound_and_overshoot(self):
        r=np.exp(-2.)
        for stay in np.linspace(0,1,51):
            transition=np.array([[stay,(1-stay)*r],[1-stay,1-(1-stay)*r]])
            thermal=np.array([r,1])/(1+r)
            np.testing.assert_allclose(transition@thermal,thermal)
            output=transition@np.array([.5,.5])
            alignment=output[1]-output[0]
            self.assertGreaterEqual(alignment,-1e-14)
            self.assertLessEqual(alignment,1-r+1e-14)
        mode=MemoryMode(2.,levels=12)
        values,_=mode.trajectory(np.linspace(0,2,151))
        self.assertGreater(values.max(),mode.target)
        self.assertLess(values.max(),1-r)

    def test_kossakowski_source_and_bound(self):
        rng=np.random.default_rng(20261017)
        sigma=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
        for _ in range(15):
            coefficients=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
            c=coefficients.T@coefficients.conj()
            jumps=np.einsum('ai,ijk->ajk',coefficients,sigma)
            l=lindblad(np.zeros((2,2)),jumps)
            source=(l@vec(np.eye(2)/2)).reshape(2,2,order='F')
            b=np.array([np.trace(s@source).real for s in sigma])
            predicted=-4*np.array([c[1,2].imag,c[2,0].imag,c[0,1].imag])
            np.testing.assert_allclose(b,predicted,atol=1e-13)
            direction=rng.normal(size=3);direction/=np.linalg.norm(direction)
            gamma=2*(np.trace(c).real-direction@c.real@direction)
            self.assertLessEqual(abs(direction@b),gamma+1e-13)


if __name__=='__main__':
    unittest.main()
