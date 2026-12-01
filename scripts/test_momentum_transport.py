#!/usr/bin/env python3
"""Checks of finite-q vertices and matched two-energy response."""
from dataclasses import replace
import unittest
import numpy as np
from scipy.special import expit
from momentum_transport import MomentumKernel, solve_momentum, spin_response, pv
from junction_transport import (Junction, ThermalBath, energy_grid, solve,
                                adjoint, principal_value)
from hahn_transport import SZ, SY


class MomentumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Junction(sites=5, contact_left=1.4, contact_right=1.4)
        cls.bath = ThermalBath((.2, .4, .6), (.03, .05, .02), .25)
        cls.grid = energy_grid(-5, 9, .05)
        cls.s = solve_momentum(cls.model, cls.bath, cls.grid)

    def test_wave_and_standing_vertices(self):
        kernel = self.s.kernel
        rng = np.random.default_rng(718)
        a = rng.normal(size=(10,10))+1j*rng.normal(size=(10,10))
        a = a@a.conj().T
        T = np.kron(np.eye(5), 1j*SY)
        for i, (c,s) in enumerate(kernel.vertices):
            v = c+1j*s
            np.testing.assert_allclose(kernel.apply(a,i), (v@a@adjoint(v)+adjoint(v)@a@v)/2, atol=1e-14)
            self.assertGreater(np.linalg.eigvalsh(kernel.apply(a,i)).min(), -1e-14)
            for vertex in (c,s):
                np.testing.assert_allclose(T@vertex.conj()@adjoint(T), vertex, atol=1e-14)

    def test_collective_limit_against_original_solver(self):
        new = solve_momentum(self.model, self.bath, self.grid, sound_energy=np.inf)
        old = solve(self.model, self.bath, self.grid, include_hartree=False, tolerance=1e-11)
        np.testing.assert_allclose(new.density, old.density, atol=2e-10)

    def test_complex_linearity_and_hilbert_transform(self):
        rng = np.random.default_rng(817)
        a = rng.normal(size=(101,4,4))+1j*rng.normal(size=(101,4,4))
        h = a+adjoint(a)
        np.testing.assert_allclose(pv(h), principal_value(h), atol=2e-14)
        np.testing.assert_allclose(pv(1j*a), 1j*pv(a), atol=2e-14)
        np.testing.assert_allclose(pv(adjoint(a)), adjoint(pv(a)), atol=2e-14)

    def test_wavevector_resolved_kms(self):
        rng = np.random.default_rng(131)
        a = rng.normal(size=(len(self.grid),10,10))+1j*rng.normal(size=(len(self.grid),10,10))
        spectral = a@adjoint(a)
        f = expit((.8-self.grid)/self.bath.temperature)[:,None,None]
        si,so,sr,sa = self.s.kernel.self_energies(f*spectral,(1-f)*spectral)
        np.testing.assert_allclose(si, f*(si+so), atol=3e-13)
        np.testing.assert_allclose(1j*(sr-sa),si+so,atol=1e-13)

    def test_steady_conservation_and_density(self):
        obs = self.s.observables()
        for key in ['charge_balance_relative','event_energy_balance','spin_balance']:
            self.assertLess(abs(obs[key]),1e-9)
        self.assertGreaterEqual(obs['density_min_eigenvalue'],0)
        self.assertLessEqual(obs['density_max_eigenvalue'],1)
        self.assertLess(obs['occupied_empty_identity_error'],1e-12)

    def test_equilibrium_and_elastic_controls(self):
        equilibrium = solve_momentum(self.model,self.bath,self.grid,chemical_potentials=(1.,1.))
        obs = equilibrium.observables()
        self.assertLess(abs(obs['particle_into_right']),1e-10)
        self.assertLess(abs(obs['spin_sigma_into_right']),1e-10)
        elastic = solve_momentum(replace(self.model,eta=0),self.bath,self.grid)
        self.assertLess(abs(elastic.observables()['net_spin_per_particle_right']),1e-12)

    def test_dc_response_is_finite_difference_of_same_solver(self):
        h = 1e-4
        plus = solve_momentum(self.model,self.bath,self.grid,field=h)
        minus = solve_momentum(self.model,self.bath,self.grid,field=-h)
        response = spin_response(self.s,0)
        np.testing.assert_allclose(response['density'],(plus.density-minus.density)/(2*h),atol=2e-8)
        expected = -(plus.observables()['spin_sigma_into_right']-minus.observables()['spin_sigma_into_right'])/(2*h)
        self.assertAlmostEqual(response['drain_spin_response'].real, expected, delta=2e-8)

    def test_finite_field_response(self):
        h = 1e-4
        for field in (.3,.6):
            solve = lambda b: solve_momentum(self.model,self.bath,self.grid,field=b)
            s = solve(field)
            plus,minus = solve(field+h),solve(field-h)
            dc = spin_response(s,0)
            np.testing.assert_allclose(dc['density'],(plus.density-minus.density)/(2*h),atol=2e-8)
            drain = -(plus.observables()['spin_sigma_into_right']-minus.observables()['spin_sigma_into_right'])/(2*h)
            self.assertAlmostEqual(dc['drain_spin_response'].real,drain,delta=2e-8)
            self.assertLess(spin_response(s,.1)['continuity_norm'],2e-8)
        basis = np.kron(np.eye(self.model.sites),np.array([[1,1],[1,-1]])/np.sqrt(2))
        rotated = solve_momentum(self.model,self.bath,self.grid,field=field,basis=basis)
        np.testing.assert_allclose(spin_response(rotated,.1)['density'],spin_response(s,.1)['density'],atol=2e-10)

    def test_ac_continuity_and_vertex_linearity(self):
        for omega in [.1,.5,2.,8.]:
            response = spin_response(self.s,omega)
            self.assertLess(response['continuity_norm'],2e-9)
            self.assertLess(abs(response['particle_bath_response']),2e-6)

    def test_enantiomer_and_particle_flow(self):
        opposite = solve_momentum(replace(self.model,chi=-1),self.bath,self.grid)
        reversed_flow = solve_momentum(self.model,self.bath,self.grid,chemical_potentials=(.6,1.4))
        obs = self.s.observables()
        self.assertAlmostEqual(opposite.observables()['net_spin_per_particle_right'],-obs['net_spin_per_particle_right'],delta=2e-12)
        self.assertAlmostEqual(reversed_flow.observables()['net_spin_per_particle_left'],-obs['net_spin_per_particle_right'],delta=2e-12)
        self.assertAlmostEqual(spin_response(opposite,.1)['susceptibility'],spin_response(self.s,.1)['susceptibility'],delta=2e-10)

    def test_physical_spin_frame_covariance(self):
        phi = (np.arange(5)-2)*self.model.step
        basis = np.diag(np.column_stack([np.exp(-.5j*phi),np.exp(.5j*phi)]).ravel())
        rotated = solve_momentum(self.model,self.bath,self.grid,basis=basis)
        np.testing.assert_allclose(rotated.density,self.s.density,atol=2e-12)

    def test_units(self):
        scale = 2.3
        model = replace(self.model,t=scale,lead_hopping=2*scale,contact_left=1.4*scale,contact_right=1.4*scale)
        bath = ThermalBath(tuple(scale*np.array(self.bath.energies)),self.bath.weights,.25*scale)
        solution = solve_momentum(model,bath,self.grid*scale,sound_energy=scale,chemical_potentials=(1.4*scale,.6*scale))
        np.testing.assert_allclose(solution.density,self.s.density,atol=2e-11)
        response = spin_response(solution,.1*scale)
        reference = spin_response(self.s,.1)
        self.assertAlmostEqual(response['susceptibility']*scale,reference['susceptibility'],delta=2e-10)
        self.assertAlmostEqual(response['drain_spin_response'],reference['drain_spin_response'],delta=2e-10)

    def test_bad_inputs(self):
        for sound in [0.,-1.,np.nan]:
            with self.assertRaises(ValueError):
                MomentumKernel(self.model,self.bath,.05,sound)
        with self.assertRaises(ValueError):
            spin_response(self.s,.013)
        with self.assertRaises(ValueError):
            MomentumKernel(self.model,self.bath,.07)

    def test_independent_two_oscillator_scattering(self):
        from momentum_scattering import scattering,born_ground
        errors = []
        for eta in [.08,.04,.02]:
            model = replace(self.model,sites=3,eta=eta)
            exact = scattering(model,states=4)
            self.assertLess(exact['unitarity_error'],2e-13)
            errors.append(np.linalg.norm(exact['ground_retarded']-born_ground(model)))
            coarse = scattering(model,states=3)
            self.assertAlmostEqual(exact['transmission'],coarse['transmission'],delta=2e-8)
        self.assertGreater(errors[0]/errors[1],14)
        self.assertGreater(errors[1]/errors[2],14)

    def test_elastic_time_response_against_finite_leads(self):
        from momentum_scattering import elastic_box_decay
        from scipy.integrate import simpson
        model = replace(self.model,sites=3,eta=0.)
        s = solve_momentum(model,self.bath,self.grid,chemical_potentials=(1.,1.))
        w = np.arange(0,8.0001,.1)
        chi = np.array([spin_response(s,float(x))['susceptibility'] for x in w])
        low = spin_response(s,.05)['susceptibility'].imag/.05
        spectral = np.divide(chi.imag,w,out=np.full_like(w,low),where=w>0)
        times = np.array([0.,1.,2.,5.,10.])
        recovered = 2/np.pi*simpson(spectral[:,None]*np.cos(w[:,None]*times),x=w,axis=0)
        exact = elastic_box_decay(model,times)
        np.testing.assert_allclose(recovered,exact,atol=.003)

    def test_regular_small_noise_limit(self):
        elastic = solve_momentum(replace(self.model,eta=0.),self.bath,self.grid)
        chi0 = spin_response(elastic,.1)['susceptibility']
        values = []
        for eta in [.04,.02]:
            s = solve_momentum(replace(self.model,eta=eta),self.bath,self.grid)
            values.append((s.observables()['net_spin_per_particle_right'],
                           spin_response(s,.1)['susceptibility']-chi0))
        self.assertAlmostEqual(values[0][0]/values[1][0],4.,delta=.01)
        self.assertAlmostEqual(values[0][1]/values[1][1],4.,delta=.01)


if __name__ == '__main__':
    unittest.main(verbosity=2)
