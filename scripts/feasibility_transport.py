#!/usr/bin/env python3
"""Finite-channel feasibility with FFT-accelerated spatial Fock contractions.

The phonon covariance is unchanged. Real-space matrices are never diagonalized
or truncated. Off-grid spectral mass is binned positively while preserving its
symmetrized covariance and exact detailed balance at the discrete energy
transfer. Refinement controls the energy/momentum discretization error.
The existing published benchmark solver and its fingerprints are untouched.
"""
from contextlib import contextmanager
import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from numpy.polynomial.legendre import leggauss
import momentum_transport as mt
from junction_transport import adjoint, hermitian, ThermalBath


class SpatialFFTKernel:
    def __init__(self, model, bath, spacing, sound_energy=1., basis=None):
        if basis is not None:
            raise ValueError("FFT backend requires the site basis")
        if spacing <= 0 or sound_energy <= 0:
            raise ValueError("positive spacing and sound energy required")
        self.model, self.bath, self.spacing = model, bath, spacing
        self.sound_energy = sound_energy
        self.n = model.sites
        self.center = int(np.ceil(max(bath.energies)/spacing-1e-10))
        self.fft_cache = {}
        _, self.vertex = model.operators()
        self.parts = []
        # Four combinations of the left/right nearest-neighbor bond blocks.
        for dl in [-1, 1]:
            a = np.arange(max(0, -dl), min(self.n, self.n-dl))
            j = a+dl
            left = np.array([self.vertex[2*x:2*x+2, 2*y:2*y+2] for x,y in zip(a,j)])
            for dr in [-1, 1]:
                b = np.arange(max(0, -dr), min(self.n, self.n-dr))
                k = b+dr
                right = np.array([self.vertex[2*y:2*y+2, 2*x:2*x+2] for x,y in zip(b,k)])
                distances = (np.arange(self.n)[:,None]-np.arange(self.n)[None,:]-(dl-dr)/2)*model.step
                kernels = np.zeros((3, 2*self.center+1, self.n, self.n))
                for energy, weight, occupation in zip(bath.energies, bath.weights, bath.occupations):
                    offset = energy/spacing
                    lower = int(np.floor(offset+1e-10))
                    frac = max(0., offset-lower)
                    covariance = weight*np.cos(energy/sound_energy*distances)
                    for shift, fraction in [(lower, 1-frac), (lower+1, frac)]:
                        if fraction < 1e-12:
                            continue
                        symmetric = fraction*covariance*(2*occupation+1)
                        discrete_energy=shift*spacing
                        if shift==0:
                            kernels[0,self.center]+=symmetric
                            kernels[1,self.center]+=symmetric
                            continue
                        boltzmann=np.exp(-discrete_energy/bath.temperature) if bath.temperature>0 else 0.
                        emission=symmetric/(1+boltzmann)
                        absorption=emission*boltzmann
                        kernels[0,self.center-shift] += emission
                        kernels[0,self.center+shift] += absorption
                        kernels[1,self.center+shift] += emission
                        kernels[1,self.center-shift] += absorption
                        kernels[2,self.center+shift] += discrete_energy*emission
                        kernels[2,self.center-shift] -= discrete_energy*absorption
                self.parts.append((a,j,b,k,left,right,kernels))

    def contract(self, array, kind):
        count = len(array)
        size = next_fast_len(count+2*self.center)
        key = (count, kind)
        if key not in self.fft_cache:
            self.fft_cache[key] = [fft(p[-1][kind], n=size, axis=0) for p in self.parts]
        transformed = fft(array.reshape(count,self.n,2,self.n,2), n=size, axis=0)
        out = np.zeros((count,self.n,2,self.n,2),complex)
        for part, kernel in zip(self.parts,self.fft_cache[key]):
            a,j,b,k,left,right,_ = part
            conv = ifft(transformed*kernel[:,:,None,:,None],axis=0)[self.center:self.center+count]
            sub = conv[:,j,:,:,:][:,:,:,k,:]
            block = np.einsum('aij,eajbk,bkl->eaibl',left,sub,right,optimize=True)
            out[:,a[:,None],:,b[None,:],:] += block.transpose(1,3,0,2,4)
        return out.reshape(array.shape)

    def self_energies(self, occupied, empty):
        inside, outside = self.contract(occupied,0), self.contract(empty,1)
        gamma = inside+outside
        hilbert = mt.pv(gamma)
        return inside,outside,hilbert-.5j*gamma,hilbert+.5j*gamma

    def heat(self, occupied, empty, energies):
        heat_kernel = self.contract(empty,2)
        return float(np.trapezoid(np.einsum('eij,eji->e',occupied,heat_kernel).real,energies)/(2*np.pi))


@contextmanager
def fft_backend():
    """Serial scoped replacement of an algebraically identical contraction."""
    old = mt.MomentumKernel
    mt.MomentumKernel = SpatialFFTKernel
    try:
        yield
    finally:
        mt.MomentumKernel = old


def continuum_bath(spacing, cutoff, temperature, sound_energy, length_angle,
                   tail=6., quadrature=4):
    """Positive Gauss quadrature, resolving rapid spatial phases independently.

    Node spacing resolves both thermal weights and the phase across the entire
    channel. Spectral mass is conservatively binned to the energy grid later.
    """
    cell = min(spacing, cutoff/8, sound_energy/max(length_angle,1.))
    edges = np.linspace(0,tail*cutoff,int(np.ceil(tail*cutoff/cell))+1)
    x,w = leggauss(quadrature)
    mid = (edges[1:]+edges[:-1])/2
    half = (edges[1:]-edges[:-1])/2
    e = (mid[:,None]+half[:,None]*x).ravel()
    weights = (half[:,None]*w).ravel()*e*np.exp(-e/cutoff)/(2*np.pi*cutoff**2)
    return ThermalBath(tuple(e),tuple(weights),temperature)


def observables(s):
    spin = np.kron(np.eye(s.model.sites),mt.SZ)
    integrate = lambda a: np.trapezoid(a,s.energies,axis=-1)/(2*np.pi)
    incoming = np.einsum('peij,eji->pe',s.lead_in,s.empty).real
    outgoing = np.einsum('peij,eji->pe',s.lead_out,s.occupied).real
    spin_in = np.einsum('ij,pejk,eki->pe',spin,s.lead_in,s.empty).real
    spin_out = np.einsum('ij,pejk,eki->pe',spin,s.lead_out,s.occupied).real
    particle,spinrate = integrate(incoming-outgoing),integrate(spin_in-spin_out)
    extraction = integrate(outgoing)
    collision = np.einsum('eij,eji->e',s.phonon_in,s.empty).real-np.einsum('eij,eji->e',s.phonon_out,s.occupied).real
    heat = s.kernel.heat(s.occupied,s.empty,s.energies)
    rho = s.density
    spectral = hermitian(1j*(s.retarded-adjoint(s.retarded)))
    sumrule = np.trapezoid(spectral,s.energies,axis=0)/(2*np.pi)
    roots = np.linalg.eigvalsh(rho)
    return dict(net_P=float(spinrate[1]/particle[1]),extraction_P=float(integrate(spin_out)[1]/extraction[1]),
                drain_rate=float(-particle[1]),electron_number=float(np.trace(rho).real),
                charge_balance=float(abs(particle.sum())/max(abs(particle))),
                energy_balance=float(abs(integrate((incoming-outgoing)*s.energies).sum()-heat)),
                spectral_error=float(np.linalg.norm(sumrule-np.eye(len(spin)),2)),
                density_min=float(roots[0]),density_max=float(roots[-1]),
                self_energy_over_t=float(max(np.linalg.norm(v,2) for v in s.phonon_retarded)/s.model.t),
                bath_variance=float(np.dot(s.bath.weights,2*s.bath.occupations+1)),
                iterations=s.iterations,residual=s.residual)
