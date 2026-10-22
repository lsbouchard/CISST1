#!/usr/bin/env python3
"""Independent checks of FFT contractions and off-grid interpolation."""
import unittest
import numpy as np
from dataclasses import replace
from feasibility_transport import SpatialFFTKernel,fft_backend,continuum_bath,observables
from momentum_transport import MomentumKernel,solve_momentum,spin_response
from junction_transport import Junction,ThermalBath,energy_grid,adjoint,shifted


class FeasibilityTests(unittest.TestCase):
    def test_exact_matrix_kernel(self):
        rng=np.random.default_rng(773)
        for n in [3,5,9]:
            m=Junction(sites=n)
            b=ThermalBath((.1,.3),(.03,.07),.25)
            slow=MomentumKernel(m,b,.05,.07)
            fast=SpatialFFTKernel(m,b,.05,.07)
            a=rng.normal(size=(73,2*n,2*n))+1j*rng.normal(size=(73,2*n,2*n))
            for x,y in zip(slow.self_energies(a,.3*a),fast.self_energies(a,.3*a)):
                np.testing.assert_allclose(x,y,atol=3e-16)
            e=np.arange(73)*.05
            self.assertAlmostEqual(slow.heat(a,.3*a,e),fast.heat(a,.3*a,e),delta=2e-15)

    def test_offgrid_detailed_balance_and_positivity(self):
        m=Junction(sites=5)
        b=ThermalBath((.13,.27),(.04,.02),.25)
        fast=SpatialFFTKernel(m,b,.05,.2)
        rng=np.random.default_rng(719)
        a=rng.normal(size=(83,10,10))+1j*rng.normal(size=(83,10,10))
        spectral=a@adjoint(a)
        from scipy.special import expit
        f=expit((1.-np.arange(83)*.05)/.25)[:,None,None]
        inside,outside,_,_=fast.self_energies(f*spectral,(1-f)*spectral)
        np.testing.assert_allclose(inside,f*(inside+outside),atol=2e-14)
        self.assertGreater(np.linalg.eigvalsh(inside).min(),-1e-13)

    def test_steady_response_equivalence(self):
        m=Junction(sites=5,contact_left=1.4,contact_right=1.4)
        b=ThermalBath((.2,.4),(.03,.04),.25)
        grid=energy_grid(-4,8,.04)
        original=solve_momentum(m,b,grid,.2)
        with fft_backend():
            fast=solve_momentum(m,b,grid,.2)
        np.testing.assert_allclose(fast.density,original.density,atol=1e-13)
        np.testing.assert_allclose(spin_response(fast,.08)['density'],spin_response(original,.08)['density'],atol=1e-12)
        self.assertAlmostEqual(observables(fast)['net_P'],original.observables()['net_spin_per_particle_right'],delta=1e-12)

    def test_offgrid_conservation_and_enantiomer(self):
        m=Junction(sites=5,eta=.2)
        b=continuum_bath(.02,.04,.25,.05,m.step*4)
        grid=energy_grid(-4,8,.02)
        with fft_backend():
            first=solve_momentum(m,b,grid,.05)
            other=solve_momentum(replace(m,chi=-1),b,grid,.05)
        one,two=observables(first),observables(other)
        self.assertLess(one['charge_balance'],1e-8)
        self.assertAlmostEqual(one['net_P'],-two['net_P'],delta=1e-12)
        self.assertLess(spin_response(first,.02)['continuity_norm'],1e-8)

    def test_offgrid_equilibrium_has_no_lead_spin_current(self):
        m=Junction(sites=5,eta=.2)
        b=continuum_bath(.02,.04,.25,.05,m.step*4)
        grid=energy_grid(-4,8,.02)
        with fft_backend():
            s=solve_momentum(m,b,grid,.05,chemical_potentials=(1.,1.))
        from hahn_transport import SZ
        spin=np.kron(np.eye(5),SZ)
        inflow=np.einsum('ij,pejk,eki->pe',spin,s.lead_in,s.empty).real
        outflow=np.einsum('ij,pejk,eki->pe',spin,s.lead_out,s.occupied).real
        currents=np.trapezoid(inflow-outflow,grid,axis=-1)/(2*np.pi)
        self.assertLess(max(abs(currents)),1e-12)


if __name__=='__main__':
    unittest.main(verbosity=2)
