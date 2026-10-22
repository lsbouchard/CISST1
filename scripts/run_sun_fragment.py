#!/usr/bin/env python3
"""Screened scalar PBE and one-electron X2C SOC torsional matrix derivatives.

This capped-repeat calculation is not an assembly model or a normal-mode T1.
Spin-orbital order is (all alpha AOs, all beta AOs). Covariant finite differences
use polar overlap alignment into the reference orthonormal AO frame.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
import numpy as np
from scipy.linalg import eigh, polar
from pyscf import gto, dft, lib
from pyscf.x2c.x2c import SpinOrbitalX2CHelper

ROOT=Path(__file__).resolve().parents[1]
GEOM=ROOT/'data/sun_material/fragment'
HARTREE_EV=27.211386245981


def pauli_blocks(h):
    n=h.shape[0]//2
    aa,ab,ba,bb=h[:n,:n],h[:n,n:],h[n:,:n],h[n:,n:]
    return np.array([(aa+bb)/2,(ab+ba)/2,(ba-ab)/(2j),(aa-bb)/2])


def invsqrt(s):
    e,u=eigh(s)
    if e[0]<1e-8:
        raise ValueError('near-singular AO overlap')
    return (u/np.sqrt(e))@u.T


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis',default='def2-svp')
    parser.add_argument('--grid',type=int,default=2)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    lib.num_threads(args.threads)
    out=ROOT/'data/sun_material/electronic'/f'{args.basis}_grid{args.grid}'
    out.mkdir(parents=True,exist_ok=True)
    source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # The archived producer differs only in restart/log handling.
    legacy_hash='1b2630ee69f9fb01f0598fba31595a57f800720aade84114b16d2df60e0ce465'
    producer=out.parent/'producer_run_sun_fragment.py'
    cache_hashes={source_hash}
    if producer.exists() and hashlib.sha256(producer.read_bytes()).hexdigest()==legacy_hash:
        cache_hashes.add(legacy_hash)
    records=[];results={}
    reference=None
    for angle in [0.,-1.,1.,-.5,.5]:
        tag=f'torsion_{angle:+.1f}'.replace('+','p').replace('-','m')
        xyz=GEOM/(tag+'.xyz')
        atoms='\n'.join(xyz.read_text().splitlines()[2:])
        cache=out/(tag+'.npz')
        meta=out/(tag+'.json')
        xyz_hash=hashlib.sha256(xyz.read_bytes()).hexdigest()
        reuse=args.resume and cache.exists() and meta.exists()
        if reuse:
            rec=json.loads(meta.read_text())
            if rec['script_sha256'] not in cache_hashes or rec['xyz_sha256']!=xyz_hash:
                raise ValueError('stale electronic cache')
        mol=gto.M(atom=atoms,basis=args.basis,unit='Angstrom',verbose=0 if reuse else 4,
                  output=None if reuse else str(out/(tag+'.log')),max_memory=4000)
        if reuse:
            arrays=dict(np.load(cache));records.append(rec)
        else:
            started=time.monotonic()
            mf=dft.RKS(mol).sfx2c1e().density_fit()
            mf.xc='PBE';mf.grids.level=args.grid
            mf.conv_tol=1e-10;mf.conv_tol_grad=1e-6;mf.max_cycle=100
            mf.chkfile=str(out/(tag+'.chk'))
            energy=mf.kernel()
            if not mf.converged:
                raise RuntimeError('SCF not converged: '+tag)
            s=mol.intor_symmetric('int1e_ovlp')
            x=invsqrt(s)
            f=mf.get_fock(dm=mf.make_rdm1())
            # SOC is the traceless-spin part of the full one-electron X2C core.
            # Scalar screening follows the converged spin-free PBE density.
            helper=SpinOrbitalX2CHelper(mol)
            helper.xuncontract=False
            core=helper.get_hcore()
            components=pauli_blocks(core)
            components[0]=f
            aligned=np.array([x.T@h@x for h in components])
            arrays=dict(components=aligned,overlap=s,X=x,coeff=mf.mo_coeff,
                        orbital_energies=mf.mo_energy)
            np.savez_compressed(cache,**arrays)
            rec=dict(angle_offset_deg=angle,energy_Eh=energy,nao=mol.nao_nr(),
                     electrons=mol.nelectron,converged=bool(mf.converged),
                     gradient_norm=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ))),
                     elapsed_s=time.monotonic()-started,xyz_sha256=xyz_hash,
                     script_sha256=source_hash,pyscf_version=__import__('pyscf').__version__,
                     basis=args.basis,PBE_grid_level=args.grid,
                     scalar_method='density-fitted spin-free X2C PBE',
                     soc_method='contracted-basis one-electron X2C, on spin-free density')
            meta.write_text(json.dumps(rec,indent=2)+'\n');records.append(rec)
            print(json.dumps(rec),flush=True)
        if angle==0:
            reference=mol
            ref=arrays
            nocc=mol.nelectron//2
            indices=np.arange(nocc-4,nocc+4)
            # Coordinates of reference frontier scalar orbitals in orthogonal AOs.
            C=ref['X'].T@ref['overlap']@ref['coeff'][:,indices]
        cross=gto.intor_cross('int1e_ovlp',reference,mol)
        overlap=ref['X'].T@cross@arrays['X']
        rotation,_=polar(overlap)
        results[angle]=np.array([C.conj().T@rotation@h@rotation.conj().T@C for h in arrays['components']])
        rec['minimum_cross_overlap_singular_value']=float(np.linalg.svd(overlap,compute_uv=False).min())
    rows=[];derivatives={}
    for step in [1.,.5]:
        derivative=(results[step]-results[-step])/(2*np.deg2rad(step))*HARTREE_EV
        derivatives[step]=derivative
        for a,name in enumerate(['scalar','sigma_x','sigma_y','sigma_z']):
            rows.extend(dict(step_deg=step,component=name,row=int(i),column=int(j),
                             real_eV_per_rad=float(derivative[a,i,j].real),
                             imag_eV_per_rad=float(derivative[a,i,j].imag))
                        for i in range(8) for j in range(8))
    with (out/'coupling_matrices.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    summary=dict(scope='Torsional derivatives of an isolated generated capped repeat, NOT material phonon couplings or a transport prediction.',
                 components='four 8x8 matrices in a fixed reference frontier orbital frame; resulting spin-orbital dimension 16',
                 orbital_indices_zero_based=indices.tolist(),records=records,
                 basis_transport='unitary polar factor of reference-displaced orthonormal AO overlap',
                 physical_spin='Pauli coefficients in the X2C spin-orbital representation; physical observables require consistent picture change.',
                 omitted=['two-electron SOC','SOC-induced density response','packing','full sidechains','normal modes','thermal ensemble','electrodes'],
                 scalar_derivative_frobenius_eV_per_rad=float(np.linalg.norm(derivatives[.5][0])),
                 SOC_derivative_frobenius_eV_per_rad=float(np.linalg.norm(derivatives[.5][1:])),
                 scalar_step_relative_change=float(np.linalg.norm(derivatives[.5][0]-derivatives[1.][0])/np.linalg.norm(derivatives[.5][0])),
                 SOC_step_relative_change=float(np.linalg.norm(derivatives[.5][1:]-derivatives[1.][1:])/np.linalg.norm(derivatives[.5][1:])),
                 hermiticity_error=float(max(np.linalg.norm(h-h.conj().T) for h in derivatives[.5])),
                 scalar_imaginary_norm=float(np.linalg.norm(derivatives[.5][0].imag)),
                 SOC_real_norm=float(np.linalg.norm(derivatives[.5][1:].real)),
                 script_sha256=source_hash)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
