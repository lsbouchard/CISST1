#!/usr/bin/env python3
"""Finite-q Fock SCBA and its two-energy, vertex-consistent spin response.

Energy unit t, time hbar/t. The lattice has D=2*N physical-spin states.
The phonon covariance is fixed and its coherent displacement is clamped to
zero. Self-energies contain the Fock contribution. Response arrays are general
complex matrices.
"""
from dataclasses import dataclass
import numpy as np
from scipy.signal import fftconvolve
from scipy.special import expit
from junction_transport import (Junction, ThermalBath, Solution, adjoint,
                                hermitian, shifted, energy_grid)
from hahn_transport import SZ


def pv(a):
    """Relative-energy Hilbert transform, linear on general complex matrices."""
    size = len(a)
    x = np.arange(-size+1, size, dtype=float)
    def xl(y):
        out = np.zeros_like(y)
        mask = y != 0
        out[mask] = y[mask]*np.log(abs(y[mask]))
        return out
    kernel = (xl(x+1)-2*xl(x)+xl(x-1))/(2*np.pi)
    return fftconvolve(a, kernel[:, None, None], mode="same", axes=0)


class MomentumKernel:
    """Reciprocal modes +/-q represented by real cosine/sine vertices.

    q_a = epsilon_a/sound_energy in dimensionless axial coordinate u=z/b.
    sound_energy = hbar*c_s/b [energy]; infinity gives the collective bath.
    The weight convention is identical to ThermalBath at every bond.
    """
    def __init__(self, model, bath, spacing, sound_energy=1., basis=None):
        if not (sound_energy > 0) or np.isnan(sound_energy):
            raise ValueError("positive sound energy or infinity required")
        self.model, self.bath, self.spacing = model, bath, spacing
        self.sound_energy = sound_energy
        offsets = np.rint(np.asarray(bath.energies)/spacing).astype(int)
        if spacing <= 0 or (offsets < 1).any() or not np.allclose(offsets*spacing, bath.energies, rtol=1e-11, atol=1e-12):
            raise ValueError("phonon energies must be positive grid multiples")
        self.offsets = offsets
        _, vertex = model.operators()
        bonds = []
        for j in range(model.sites-1):
            bond = np.zeros_like(vertex)
            a, b = slice(2*j, 2*j+2), slice(2*j+2, 2*j+4)
            bond[a, b], bond[b, a] = vertex[a, b], vertex[b, a]
            bonds.append(bond)
        bonds = np.asarray(bonds)
        positions = (np.arange(model.sites-1)-(model.sites-2)/2)*model.step
        phase = np.asarray(bath.energies)[:, None]/sound_energy*positions
        self.vertices = np.stack([np.einsum('ab,bij->aij', np.cos(phase), bonds),
                                  np.einsum('ab,bij->aij', np.sin(phase), bonds)], axis=1)
        if basis is not None:
            if not np.allclose(adjoint(basis)@basis, np.eye(len(vertex)), atol=1e-12):
                raise ValueError("unitary basis required")
            self.vertices = adjoint(basis)@self.vertices@basis

    def apply(self, a, index):
        c, s = self.vertices[index]
        return c@a@c+s@a@s

    def self_energies(self, occupied, empty):
        inside, outside = np.zeros_like(occupied), np.zeros_like(empty)
        for i, (offset, weight, n) in enumerate(zip(self.offsets, self.bath.weights, self.bath.occupations)):
            inside += weight*self.apply((n+1)*shifted(occupied, offset)+n*shifted(occupied, -offset), i)
            outside += weight*self.apply((n+1)*shifted(empty, -offset)+n*shifted(empty, offset), i)
        gamma = inside+outside
        hilbert = pv(gamma)
        return inside, outside, hilbert-.5j*gamma, hilbert+.5j*gamma

    def heat(self, occupied, empty, energies):
        heat = 0.
        for i, (offset, energy, weight, n) in enumerate(zip(self.offsets, self.bath.energies, self.bath.weights, self.bath.occupations)):
            emission = np.einsum('eij,eji->e', self.apply(shifted(empty, -offset), i), occupied).real
            absorption = np.einsum('eij,eji->e', self.apply(shifted(empty, offset), i), occupied).real
            heat += energy*weight*np.trapezoid((n+1)*emission-n*absorption, energies)/(2*np.pi)
        return float(heat)


@dataclass
class MomentumSolution(Solution):
    kernel: MomentumKernel
    stationary_hamiltonian: np.ndarray

    def observables(self):
        obs = super().observables()
        heat = self.kernel.heat(self.occupied, self.empty, self.energies)
        obs['heat_from_events'] = heat
        obs['event_energy_balance'] = obs['energy_into_left']+obs['energy_into_right']-heat
        covariance = sum(w*(2*n+1)*(c@c+s@s) for (c, s), w, n in
                         zip(self.kernel.vertices, self.bath.weights, self.bath.occupations))
        obs['noise_vertex_rms_over_t'] = float(np.sqrt(np.linalg.norm(covariance, 2))/self.model.t)
        return obs


def solve_momentum(model=None, bath=None, energies=None, sound_energy=1.,
                   chemical_potentials=(1.4, .6), tolerance=2e-11,
                   max_iterations=200, mixing=.7, field=0., basis=None):
    model = Junction(sites=5) if model is None else model
    bath = ThermalBath.ohmic(.1, .5, 30, .15) if bath is None else bath
    energies = energy_grid(-5, 9, .02) if energies is None else np.asarray(energies)
    spacing = energies[1]-energies[0]
    if spacing <= 0 or not np.allclose(np.diff(energies), spacing):
        raise ValueError("uniform increasing energy grid required")
    if not np.isfinite([*chemical_potentials, field, tolerance, mixing]).all() or tolerance <= 0 or not 0 < mixing <= 1:
        raise ValueError("finite chemical potentials/field and positive solver controls required")
    H, _ = model.operators()
    spin = np.kron(np.eye(model.sites), SZ)
    H = H-field*spin/2
    physical_hamiltonian = H
    lead_R, gamma = model.embeddings(energies)
    if basis is not None:
        H, lead_R, gamma = (adjoint(basis)@a@basis for a in [H, lead_R, gamma])
    kernel = MomentumKernel(model, bath, spacing, sound_energy, basis)
    temperature = bath.temperature
    f = np.array([expit((mu-energies)/temperature) if temperature > 0 else
                  np.where(energies < mu, 1., np.where(energies == mu, .5, 0.)) for mu in chemical_potentials])
    lead_in, lead_out = f[:, :, None, None]*gamma, (1-f[:, :, None, None])*gamma
    shape = (len(energies), len(H), len(H))
    si, so, sr = (np.zeros(shape, complex) for _ in range(3))
    for iteration in range(1, max_iterations+1):
        gr = np.linalg.inv(energies[:, None, None]*np.eye(len(H))-H-lead_R.sum(axis=0)-sr)
        ga = adjoint(gr)
        gn = hermitian(gr@(lead_in.sum(axis=0)+si)@ga)
        gp = hermitian(gr@(lead_out.sum(axis=0)+so)@ga)
        ni, no, nr, _ = kernel.self_energies(gn, gp)
        residual = max(np.max(abs(ni-si)), np.max(abs(no-so)), np.max(abs(nr-sr)))/model.t
        if residual < tolerance:
            break
        si, so, sr = (old+mixing*(new-old) for old, new in [(si, ni), (so, no), (sr, nr)])
    else:
        raise RuntimeError(f"finite-q SCBA failed: {residual:g}")
    if basis is not None:
        gr, gn, gp, lead_R, lead_in, lead_out, sr, si, so = (
            basis@a@adjoint(basis) for a in [gr, gn, gp, lead_R, lead_in, lead_out, sr, si, so])
        kernel = MomentumKernel(model, bath, spacing, sound_energy)
    return MomentumSolution(model, bath, energies, chemical_potentials, temperature,
                            'fermi', gr, gn, gp, lead_R, lead_in, lead_out,
                            sr, si, so, np.zeros_like(H), iteration, float(residual), kernel,
                            physical_hamiltonian)


def spin_response(solution, omega, vertex=True, tolerance=1e-10, max_iterations=200, mixing=.8):
    """Response to delta H=-h*sigma_z/2 * exp(-i*omega*t), h in energy units.

    Returns d<sigma_z>/dh and drain d(sigma_z flux)/dh from the same Fock
    functional. `vertex=False` gives the frozen-self-energy bubble.
    Two-energy objects have arguments (E+omega,E). Frequencies are grid multiples.
    """
    s = solution
    spacing = s.energies[1]-s.energies[0]
    offset = int(round(omega/spacing))
    if omega < 0 or not np.isclose(offset*spacing, omega, atol=1e-12, rtol=1e-11):
        raise ValueError("nonnegative response frequency must be a grid multiple")
    spin = np.kron(np.eye(s.model.sites), SZ)
    drive = -spin/2
    # Both energy legs include the occupied spectrum near mu-omega;
    # padding includes the causal real self-energy tails.
    pad = lambda a: np.pad(a, ((offset, offset), (0, 0), (0, 0)))
    grid = s.energies[0]+spacing*np.arange(-offset, len(s.energies)+offset)
    gn, gp = pad(s.occupied), pad(s.empty)
    si, so = pad(s.phonon_in), pad(s.phonon_out)
    sr = pv(si+so)-.5j*(si+so)
    lead_R, lead_gamma = s.model.embeddings(grid)
    f = np.array([expit((mu-grid)/s.lead_temperature) if s.lead_temperature > 0
                  else np.where(grid < mu, 1., np.where(grid == mu, .5, 0.))
                  for mu in s.chemical_potentials])
    lead_in = f[:, :, None, None]*lead_gamma
    H = s.stationary_hamiltonian
    gr = np.linalg.inv(grid[:, None, None]*np.eye(len(spin))-H-lead_R.sum(axis=0)-sr)
    ga = adjoint(gr)
    # The shifted Green function is evaluated from Dyson, including outside
    # the stored spectral window. Lead embeddings there still have real tails.
    lead_plus, _ = s.model.embeddings(grid+omega)
    gr_plus = np.linalg.inv((grid+omega)[:, None, None]*np.eye(len(spin))-
                            H-lead_plus.sum(axis=0)-shifted(sr, offset))
    ga_plus = adjoint(gr_plus)
    gn_plus, gp_plus = shifted(gn, offset), shifted(gp, offset)
    di, do, dr, da = (np.zeros_like(gn) for _ in range(4))
    for iteration in range(1, max_iterations+1):
        vr, va = drive+dr, drive+da
        dgr = gr_plus@vr@gr
        dga = ga_plus@va@ga
        dgn = gr_plus@vr@gn+gn_plus@va@ga+gr_plus@di@ga
        dgp = gr_plus@vr@gp+gp_plus@va@ga+gr_plus@do@ga
        if not vertex:
            residual = 0.
            break
        ni, no, nr, na = s.kernel.self_energies(dgn, dgp)
        residual = max(np.max(abs(new-old)) for new, old in zip((ni,no,nr,na),(di,do,dr,da)))
        if residual < tolerance:
            break
        di, do, dr, da = (old+mixing*(new-old) for old,new in zip((di,do,dr,da),(ni,no,nr,na)))
    else:
        raise RuntimeError(f"response vertex failed at omega={omega:g}: {residual:g}")
    integrate = lambda a: np.trapezoid(a, grid, axis=0)/(2*np.pi)
    density = integrate(dgn)
    lead_collision = []
    for port in (0, 1):
        value = -1j*(lead_plus[port]@dgn-dgn@adjoint(lead_R[port])+
                      shifted(lead_in[port], offset)@dga-dgr@lead_in[port])
        lead_collision.append(integrate(value))
    bath_collision = -1j*(shifted(sr, offset)@dgn+dr@gn-
                          dgn@adjoint(sr)-gn_plus@da+
                          shifted(si, offset)@dga+di@ga-
                          dgr@si-gr_plus@di)
    bath_collision = integrate(bath_collision)
    commutator = -1j*(H@density-density@H+drive@s.density-s.density@drive)
    continuity = -1j*omega*density-commutator-sum(lead_collision)-bath_collision
    return dict(omega=float(omega), susceptibility=complex(np.trace(spin@density)),
                drain_spin_response=complex(-np.trace(spin@lead_collision[1])),
                charge_response=complex(np.trace(density)),
                continuity_norm=float(np.linalg.norm(continuity)),
                particle_bath_response=complex(np.trace(bath_collision)),
                iterations=iteration, residual=float(residual), density=density)
