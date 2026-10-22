#!/usr/bin/env python3
"""Array-level scalar/SOC decomposition and real normal-mode quantization.

These utilities require caller-supplied Cartesian Hamiltonian derivatives and
mass-weighted normal modes. They do not infer missing modes from a lifetime.
"""
import numpy as np

HBAR=1.054571817e-34
PAULI=np.array([np.eye(2),[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)


def decompose(h):
    h=np.asarray(h)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or h.shape[0]<2 or h.shape[0]%2 or not np.isfinite(h).all():
        raise ValueError('expected square 2N x 2N spin-orbital matrix')
    n=h.shape[0]//2
    aa,ab,ba,bb=h[:n,:n],h[:n,n:],h[n:,:n],h[n:,n:]
    return np.array([(aa+bb)/2,(ab+ba)/2,(ba-ab)/(2j),(aa-bb)/2])


def compose(components):
    components=np.asarray(components)
    if components.ndim!=3 or components.shape[0]!=4 or components.shape[1]!=components.shape[2] or components.shape[1]<1 or not np.isfinite(components).all():
        raise ValueError('expected four N x N matrices')
    return sum(np.kron(s,g) for s,g in zip(PAULI,components))


def quantize(derivatives_J_per_m,masses_kg,modes,omega_rad_s):
    """Return g_nu in J for H_ep=sum_nu g_nu*(b_nu+b_nu^dagger).

    derivatives: (3A,2N,2N), Hermitian, common orthonormal electronic frame.
    masses: (A,), positive. modes: real (3A,V), orthonormal columns in
    mass-weighted coordinates. omega: (V,), strictly positive angular frequency.
    Exclude translations, rotations and imaginary modes explicitly before use.
    """
    derivatives=np.asarray(derivatives_J_per_m)
    masses=np.asarray(masses_kg,float);modes=np.asarray(modes);omega=np.asarray(omega_rad_s,float)
    if masses.ndim!=1 or omega.ndim!=1 or len(masses)==0 or len(omega)==0:
        raise ValueError('mass and frequency vectors must be nonempty')
    if not all(np.isfinite(a).all() for a in [derivatives,masses,modes,omega]):
        raise ValueError('nonfinite input')
    if derivatives.ndim!=3 or derivatives.shape[0]!=3*len(masses) or derivatives.shape[1]!=derivatives.shape[2] or derivatives.shape[1]<2 or derivatives.shape[1]%2:
        raise ValueError('invalid derivative dimensions')
    if modes.shape!=(3*len(masses),len(omega)) or np.iscomplexobj(modes):
        raise ValueError('real molecular normal modes required')
    if np.any(masses<=0) or np.any(omega<=0):
        raise ValueError('positive masses and stable nonzero frequencies required')
    if not np.allclose(modes.T@modes,np.eye(len(omega)),atol=1e-10,rtol=1e-10):
        raise ValueError('normal modes are not orthonormal')
    residual=np.linalg.norm(derivatives-derivatives.conj().transpose(0,2,1))
    if residual>1e-10*max(np.linalg.norm(derivatives),1e-300):
        raise ValueError('Hamiltonian derivatives are not Hermitian')
    amplitudes=modes/np.sqrt(np.repeat(masses,3))[:,None]*np.sqrt(HBAR/(2*omega))[None,:]
    return np.einsum('av,aij->vij',amplitudes,derivatives)
