"""Energy-dependent Feshbach check of omitted orbitals in the dimer transfer.

The dressed isometry includes the norm metric. Sensitivity to the reference
energy and a nearby eliminated-space pole must not be called convergence.
"""
import csv
import json
import numpy as np
from scipy.linalg import eigh,null_space
from sun_intersite_transport import ROOT,SIGMA


def dressed_projection(h,p,energy):
    h=np.asarray(h,complex);p=np.asarray(p,complex)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or p.ndim!=2 or p.shape[0]!=len(h) or not 0<p.shape[1]<len(h):
        raise ValueError('square Hamiltonian and a proper rectangular isometry required')
    if not np.isfinite(energy) or not np.all(np.isfinite(h)) or not np.all(np.isfinite(p)):
        raise ValueError('finite matrices and reference energy required')
    if np.linalg.norm(h-h.conj().T)>1e-8*max(1,np.linalg.norm(h)) or np.linalg.norm(p.conj().T@p-np.eye(p.shape[1]))>1e-8:
        raise ValueError('Hermitian Hamiltonian and orthonormal projection required')
    q=null_space(p.conj().T)
    hqq=q.conj().T@h@q;hqp=q.conj().T@h@p
    distance=float(np.min(abs(eigh(hqq,eigvals_only=True)-energy)))
    if distance<1e-8:raise ValueError('eliminated-space pole')
    w=p+q@np.linalg.solve(energy*np.eye(len(hqq))-hqq,hqp)
    metric=w.conj().T@w;ev,u=eigh(metric)
    isometry=w@(u/np.sqrt(ev))@u.conj().T
    effective=isometry.conj().T@h@isometry
    return effective,distance,float(np.linalg.norm(metric-np.eye(p.shape[1]))),float(np.linalg.norm(isometry.conj().T@isometry-np.eye(p.shape[1])))


def main():
    out=ROOT/'data/sun_material/intersite/equilibrium'
    z=np.load(out/'electronic.npz');meta=json.loads((out/'electronic.json').read_text())
    c=z['coeff'];s=z['overlap'];v=np.load(out/'projector_window2.npy');nocc=meta['electrons']//2
    center=float(np.trace(v.T@z['components'][0]@v).real/2)*27.211386245981
    rows=[]
    for half in [4,8,16,32,64]:
        c0=c[:,nocc-half:nocc+half]
        comp=np.array([c0.T@a@c0 for a in z['components']])*27.211386245981
        h=np.kron(np.eye(2),comp[0])+sum(np.kron(a,b) for a,b in zip(SIGMA,comp[1:]))
        p=np.kron(np.eye(2),c0.T@s@v)
        np.testing.assert_allclose(p.conj().T@p,np.eye(4),atol=1e-10)
        for offset in [-.025,0,.025]:
            eff,distance,metric_error,orth_error=dressed_projection(h,p,center+offset)
            m=eff[np.ix_([0,2],[1,3])]
            t=float(np.trace(m).real/2);b=np.array([np.trace(a@m).imag/2 for a in SIGMA])
            residual=np.linalg.norm(m-(t*np.eye(2)+1j*np.einsum('a,aij->ij',b,SIGMA)))
            rows.append(dict(scalar_orbitals=2*half,reference_offset_eV=offset,scalar_transfer_eV=t,
                             soc_x_eV=b[0],soc_y_eV=b[1],soc_z_eV=b[2],soc_norm_eV=float(np.linalg.norm(b)),
                             eliminated_pole_distance_eV=distance,metric_correction_norm=metric_error,
                             isometry_error=orth_error,quaternion_residual_eV=float(residual)))
    with (out/'downfold.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    report=dict(records=rows,reference_energy_eV=center,
                definition='p: N-by-4 isometry of spin copies of two repeat-localized orbitals from the top-two occupied scalar space. q: N-by-(N-4) complement isometry within the frontier window. H_qq=q^dagger H q; H_qp=q^dagger H p; W=p+q(E I-H_qq)^(-1)H_qp; U=W(W^dagger W)^(-1/2); H_dressed=U^dagger H U.',
                scope='Static electronic downfolding check, not a phonon transition operator. Nuclear derivatives and observables require the same dressed, geometry-dependent isometry and its connection. Energy sensitivity or small eliminated poles invalidate an energy-independent reduction.')
    (out/'downfold_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
