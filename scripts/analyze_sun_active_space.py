#!/usr/bin/env python3
"""Adiabatic active-space transport, separate from the full-AO-frame pilot.

No new SCF calculation. Projectors vary with geometry; this is a specified
eight-orbital effective Hamiltonian, not the same fixed projector as the pilot.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
from scipy.linalg import polar
from pyscf import gto,lib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/sun_material/electronic/def2-svp_grid2'
GEOM=ROOT/'data/sun_material/fragment'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orbitals',type=int,default=8)
    args=parser.parse_args()
    n=args.orbitals
    if n<8 or n%2:
        raise ValueError('use an even window of at least eight orbitals')
    lib.num_threads(2)
    inputs=json.loads((OUT/'summary.json').read_text())
    nocc=inputs['records'][0]['electrons']//2
    indices=list(range(nocc-n//2,nocc+n//2))
    results={};singular=[];energies={};source_hashes={}
    for angle in [0.,-1.,1.,-.5,.5]:
        tag=f'torsion_{angle:+.1f}'.replace('+','p').replace('-','m')
        xyz=GEOM/(tag+'.xyz')
        mol=gto.M(atom='\n'.join(xyz.read_text().splitlines()[2:]),basis='def2-svp',unit='Angstrom',verbose=0)
        with np.load(OUT/(tag+'.npz')) as cache:
            coeff=cache['coeff'][:,indices]
            u=cache['X'].T@cache['overlap']@coeff
            np.testing.assert_allclose(u.T@u,np.eye(n),atol=1e-10)
            h=np.array([u.T@a@u for a in cache['components']])
            energies[angle]=cache['orbital_energies'][indices]
            np.testing.assert_allclose(h[0],np.diag(energies[angle]),atol=2e-6)
        if angle==0:
            reference=mol;reference_coeff=coeff
        cross=gto.intor_cross('int1e_ovlp',reference,mol)
        overlap=reference_coeff.T@cross@coeff
        w,_=polar(overlap)
        results[angle]=np.array([w@a@w.T for a in h])
        singular.append(dict(offset_deg=angle,minimum_singular_value=float(np.linalg.svd(overlap,compute_uv=False).min())))
        source_hashes[tag+'.npz']=hashlib.sha256((OUT/(tag+'.npz')).read_bytes()).hexdigest()
    derivatives={};rows=[]
    for step in [1.,.5]:
        derivative=(results[step]-results[-step])/(2*np.deg2rad(step))*27.211386245981
        derivatives[step]=derivative
        for a,name in enumerate(['scalar','sigma_x','sigma_y','sigma_z']):
            rows.extend(dict(step_deg=step,component=name,row=i,column=j,
                             real_eV_per_rad=float(derivative[a,i,j].real),
                             imag_eV_per_rad=float(derivative[a,i,j].imag)) for i in range(n) for j in range(n))
    suffix='' if n==8 else f'_N{n}'
    with (OUT/('active_space_coupling_matrices'+suffix+'.csv')).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    result=dict(scope='Derivative of a geometry-dependent spectral active-space Hamiltonian, separate from the fixed full-AO-frame pilot.',
                orbitals=n,orbital_indices_zero_based=indices,
                projector='P(q)=C(q)C(q)^dagger on the specified scalar frontier orbitals times spin; moving projectors, not a fixed full-space projector',
                connection=f'polar factor of C(0)^dagger S(0,q) C(q), {n}x{n} per spin',
                scalar_norm_eV_per_rad=float(np.linalg.norm(derivatives[.5][0])),
                SOC_norm_eV_per_rad=float(np.linalg.norm(derivatives[.5][1:])),
                scalar_step_relative_change=float(np.linalg.norm(derivatives[.5][0]-derivatives[1.][0])/np.linalg.norm(derivatives[.5][0])),
                SOC_step_relative_change=float(np.linalg.norm(derivatives[.5][1:]-derivatives[1.][1:])/np.linalg.norm(derivatives[.5][1:])),
                hermiticity_error=float(np.linalg.norm(derivatives[.5]-derivatives[.5].conj().swapaxes(-1,-2))),
                overlaps=singular,cache_sha256=source_hashes,
                scalar_diagonal_derivatives_eV_per_rad=np.diag(derivatives[.5][0]).real.tolist(),
                eigenvalue_derivatives_eV_per_rad=((energies[.5]-energies[-.5])/np.deg2rad(1.)*27.211386245981).tolist(),
                caveat='Moving-projector SOC derivatives include orbital-subspace response; no eliminated-state dynamical correction, normal modes, two-electron SOC or physical-spin picture change.',
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    # Compare the SAME central eight reference orbitals, not norms that grow
    # trivially with the number of retained states.
    central=slice(n//2-4,n//2+4)
    for name,components in [('scalar',slice(0,1)),('SOC',slice(1,4))]:
        result['central8_'+name+'_norm_eV_per_rad']=float(np.linalg.norm(derivatives[.5][components,central,central]))
    (OUT/('active_space_summary'+suffix+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
