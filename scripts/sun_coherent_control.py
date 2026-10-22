"""Elastic multiorbital junction control using the computed dimer Hamiltonian.

Contacts are declared wide-band, spin-conserving model contacts. No measured
contact alignment, phonon self-energy, mobility or material T1 is inferred.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
from scipy.linalg import eigh
from rdkit import Chem
from sun_intersite_transport import ROOT,SIGMA


def transmission(h,left,right,energy):
    n=h.shape[0];g=np.linalg.inv(energy*np.eye(n)-h+.5j*(left+right))
    ev,u=eigh(right);sqrt_right=(u*np.sqrt(np.maximum(ev,0)))@u.conj().T
    density=sqrt_right@g@left@g.conj().T@sqrt_right
    total=float(np.trace(density).real)
    spin=np.array([np.trace(np.kron(s,np.eye(n//2))@density).real for s in SIGMA])
    reverse=float(np.trace(left@g@right@g.conj().T).real)
    return total,spin,reverse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',default='equilibrium')
    parser.add_argument('--sdf',default='data/sun_material/oligomer_modes/gfn2/2_internal/optimized.sdf')
    args=parser.parse_args()
    base=ROOT/'data/sun_material/intersite'/args.tag
    cache=np.load(base/'electronic.npz');metadata=json.loads((base/'electronic.json').read_text())
    geometry_hash=hashlib.sha256((ROOT/args.sdf).read_bytes()).hexdigest()
    if geometry_hash!=metadata['geometry_sha256']:raise ValueError('geometry does not match electronic cache')
    nocc=metadata['electrons']//2
    # Recover the AO partition from the same geometry and basis, never AO counts guessed from elements.
    from pyscf import gto,lib
    from sun_intersite import atom_sites
    lib.num_threads(1)
    sdf=Chem.SDMolSupplier(str(ROOT/args.sdf),removeHs=False)[0]
    coords=sdf.GetConformer().GetPositions();sites=atom_sites(sdf)
    mol=gto.M(atom=[(a.GetSymbol(),coords[a.GetIdx()]) for a in sdf.GetAtoms()],basis=metadata['basis'],verbose=0)
    labels=np.empty(mol.nao_nr(),int)
    for i,(_,_,lo,hi) in enumerate(mol.aoslice_by_atom()):labels[lo:hi]=sites[i]
    np.save(base/'ao_sites.npy',labels)
    out=ROOT/'data/sun_material/intersite/coherent_control';out.mkdir(parents=True,exist_ok=True)
    if args.tag!='equilibrium':out=out/args.tag;out.mkdir(parents=True,exist_ok=True)
    rows=[];symmetry_checks=[]
    windows=[4,8,16,32,64,128]
    for n in windows:
        half=n//2
        v=cache['coeff'][:,nocc-half:nocc+half];n=2*half
        orth=cache['X'].T@cache['overlap']@v
        q=orth[labels==0].T@orth[labels==0]
        comp=np.array([v.T@a@v for a in cache['components']])*27.211386245981
        h=np.kron(np.eye(2),comp[0])+sum(np.kron(s,c) for s,c in zip(SIGMA,comp[1:]))
        origin=cache['energies'][nocc-1]*27.211386245981
        h-=origin*np.eye(2*n)
        reversal=np.kron(SIGMA[1],np.eye(n))
        residual=np.linalg.norm(h-reversal@h.conj()@reversal)
        if residual>1e-8*max(1.,np.linalg.norm(h)):raise RuntimeError('time-reversal symmetry lost beyond relative numerical tolerance')
        hermiticity_error=float(np.linalg.norm(h-h.conj().T))
        original=h.copy()
        h=(h+h.conj().T)/2
        h=(h+reversal@h.conj()@reversal)/2
        symmetry_checks.append(dict(orbitals=n,raw_time_reversal_residual_eV=float(residual),raw_hermiticity_residual_eV=hermiticity_error,
                                    removed_roundoff_norm_eV=float(np.linalg.norm(h-original)),enforced_time_reversal_residual_eV=float(np.linalg.norm(h-reversal@h.conj()@reversal))))
        for gamma in [.001,.01,.1]:
            left=gamma*np.kron(np.eye(2),q);right=gamma*np.kron(np.eye(2),np.eye(n)-q)
            for offset in np.linspace(-.15,.15,301):
                total,spin,reverse=transmission(h,left,right,offset)
                if abs(total-reverse)>1e-8:raise RuntimeError('two-terminal charge reciprocity failed')
                if np.linalg.norm(spin)>total+1e-10:raise RuntimeError('unphysical spin transmission')
                rows.append(dict(orbitals=n,contact_broadening_eV=gamma,energy_from_scalar_HOMO_eV=offset,
                    transmission=total,spin_transmission_x=spin[0],spin_transmission_y=spin[1],spin_transmission_z=spin[2],
                    polarization_norm=float(np.linalg.norm(spin)/total) if total>1e-14 else 0.,charge_reciprocity_error=abs(total-reverse)))
    with (out/'transmission.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    maxima=[]
    for n in windows:
        for gamma in [.001,.01,.1]:
            subset=[r for r in rows if r['orbitals']==n and r['contact_broadening_eV']==gamma and r['transmission']>=1e-5]
            maxima.append(max(subset,key=lambda r:r['polarization_norm']))
    report=dict(maxima=maxima,symmetry_checks=symmetry_checks,geometry=args.sdf,geometry_tag=args.tag,geometry_sha256=geometry_hash,
                contacts='Gamma_L=gamma I_spin tensor Q_L, Gamma_R=gamma I_spin tensor (I-Q_L), where Q_L is the projected Lowdin atom population on repeat 0.',
                method='Elastic retarded Green function; ideal unpolarized spin-conserving wide-band leads; outgoing Pauli-channel spin polarization.',
                scope='Sensitivity control, not a material prediction. Contact gamma and chemical potential are scanned, not determined. No phonon dynamics, current-induced nuclear torque, two-electron SOC or macroscopic mobility. This tests a different, coherence-retaining approximation from independent hopping.',
                numerical_limits='A 1 meV energy grid does not certify maxima of narrow resonances; the finite frontier window and lead mapping require further convergence.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
