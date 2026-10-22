#!/usr/bin/env python3
"""Independent dilute two-oscillator scattering control for the finite-q vertex."""
import numpy as np
from momentum_transport import MomentumKernel
from junction_transport import ThermalBath,adjoint
from hahn_transport import SZ,IDENTITY


def scattering(model,energy=1.2,phonon_energy=.4,sound_energy=1.,states=3):
    """Exact finite phonon-number resolvent; incoming phonon vacuum, no Fermi sea."""
    if states < 2 or int(states) != states:
        raise ValueError("at least two phonon states per oscillator required")
    H,_ = model.operators()
    d = len(H)
    c,s = MomentumKernel(model,ThermalBath((phonon_energy,),(1.,),0.),phonon_energy,sound_energy).vertices[0]
    b = np.diag(np.sqrt(np.arange(1,states)),1)
    b0,b1 = np.kron(b,np.eye(states)),np.kron(np.eye(states),b)
    occupations = np.add.outer(np.arange(states),np.arange(states)).ravel()
    total = np.kron(np.eye(states**2),H)+np.kron(np.diag(phonon_energy*occupations),np.eye(d))
    total += np.kron(b0+b0.T,c)+np.kron(b1+b1.T,s)
    lead,gamma = model.embeddings(energy-phonon_energy*occupations)
    for n in range(states**2):
        sl = slice(n*d,(n+1)*d)
        total[sl,sl] += lead[:,n].sum(axis=0)
    gr = np.linalg.inv(energy*np.eye(len(total))-total)
    charge,spin,unitarity = 0.,0.,np.zeros((2,2),complex)
    for port in (0,1):
        for n in range(states**2):
            j = n*d+(0 if port==0 else d-2)
            width = gamma[port,n,0 if port==0 else -1,0 if port==0 else -1].real
            amp = -1j*np.sqrt(width*gamma[0,0,0,0].real)*gr[j:j+2,:2]
            if port==0 and n==0:
                amp += IDENTITY
            unitarity += adjoint(amp)@amp
            if port==1:
                outgoing = amp@adjoint(amp)
                charge += np.trace(outgoing).real/2
                spin += np.trace(SZ@outgoing).real/2
    return dict(transmission=charge,spin_numerator=spin,polarization=spin/charge,
                unitarity_error=float(np.linalg.norm(unitarity-IDENTITY)),
                ground_retarded=gr[:d,:d])


def born_ground(model,energy=1.2,phonon_energy=.4,sound_energy=1.):
    H,_ = model.operators()
    c,s = MomentumKernel(model,ThermalBath((phonon_energy,),(1.,),0.),phonon_energy,sound_energy).vertices[0]
    lead,_ = model.embeddings(np.array([energy,energy-phonon_energy]))
    g0 = np.linalg.inv(energy*np.eye(len(H))-H-lead[:,0].sum(axis=0))
    g1 = np.linalg.inv((energy-phonon_energy)*np.eye(len(H))-H-lead[:,1].sum(axis=0))
    return g0+g0@(c@g1@c+s@g1@s)@g0


def elastic_box_decay(model,times,lead_sites=100,temperature=.25,mu=1.):
    """Independent equilibrium field-removal dynamics in long finite leads.

    Exact thermal matrix derivative and unitary propagation; useful before
    reflections return from the lead ends, not a biased phonon calculation.
    """
    from scipy.linalg import eigh
    from scipy.special import expit
    n = model.sites+2*lead_sites
    H = 2*model.t*np.eye(2*n,dtype=complex)
    for j in range(n-1):
        hopping = model.lead_hopping
        if j==lead_sites-1:
            hopping = model.contact_left
        elif j==lead_sites+model.sites-1:
            hopping = model.contact_right
        a,b = slice(2*j,2*j+2),slice(2*j+2,2*j+4)
        H[a,b]=H[b,a]=-hopping*IDENTITY
    channel = slice(2*lead_sites,2*(lead_sites+model.sites))
    H[channel,channel]=model.operators()[0]
    Z = np.zeros_like(H)
    Z[channel,channel]=np.kron(np.eye(model.sites),SZ)
    energies,vectors = eigh(H)
    ze = adjoint(vectors)@Z@vectors
    f = expit((mu-energies)/temperature)
    delta = energies[:,None]-energies[None,:]
    divided = np.divide(f[:,None]-f[None,:],delta,out=np.zeros_like(delta),where=abs(delta)>1e-11)
    equal = abs(delta)<=1e-11
    divided[equal] = np.broadcast_to((-f*(1-f)/temperature)[:,None],delta.shape)[equal]
    weights = -.5*abs(ze)**2*divided
    return np.array([np.sum(weights*np.cos(delta*t)) for t in times])
