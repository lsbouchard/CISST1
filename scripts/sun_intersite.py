"""Scalar and nuclear one-electron X2C SOC transfer between repeat-local orbitals.

The two sites are localized within a stated occupied frontier window using a
Lowdin atomic partition. This finite, isolated dimer is not a film network.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
import numpy as np
from scipy.linalg import eigh
from pyscf import gto,dft,lib
from pyscf.x2c.x2c import SpinOrbitalX2CHelper
from rdkit import Chem
from run_sun_fragment import pauli_blocks,invsqrt,HARTREE_EV
from sun_physical_spin import spin_blocks

ROOT=Path(__file__).resolve().parents[1]


def atom_sites(mol):
    heavy=[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1]
    if len(heavy)%2:raise ValueError('two identical heavy-atom repeats required')
    labels=np.zeros(mol.GetNumAtoms(),int)
    labels[heavy[len(heavy)//2:]]=1
    for a in mol.GetAtoms():
        if a.GetAtomicNum()==1:labels[a.GetIdx()]=labels[a.GetNeighbors()[0].GetIdx()]
    return labels


def localize_frontier(coeff,energy,s,x,ao_sites,nocc,window):
    c=coeff[:,nocc-window:nocc]
    orth=x.T@s@c
    pop=orth[ao_sites==1].T@orth[ao_sites==1]
    weights,u=eigh(pop)
    local=[];purity=[]
    for indices in [np.arange(window//2),np.arange(window//2,window)]:
        v=u[:,indices]
        e,r=eigh(v.T@np.diag(energy[nocc-window:nocc])@v)
        state=v@r[:,-1]
        local.append(c@state)
        purity.append(float(state@pop@state))
    return np.array(local).T,purity


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdf',type=Path,default=ROOT/'data/sun_material/oligomer_modes/gfn2/2_internal/optimized.sdf')
    parser.add_argument('--tag',default='equilibrium')
    parser.add_argument('--basis',default='def2-svp')
    parser.add_argument('--grid',type=int,default=2)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();lib.num_threads(args.threads)
    out=ROOT/'data/sun_material/intersite'/args.tag;out.mkdir(parents=True,exist_ok=True)
    sdf=Chem.SDMolSupplier(str(args.sdf),removeHs=False)[0]
    sites=atom_sites(sdf);coords=sdf.GetConformer().GetPositions()
    atoms=[(a.GetSymbol(),coords[a.GetIdx()]) for a in sdf.GetAtoms()]
    log_name='projection_resume.log' if args.resume else 'electronic.log'
    mol=gto.M(atom=atoms,basis=args.basis,verbose=4,output=str(out/log_name),max_memory=6000)
    source_hash=hashlib.sha256(args.sdf.read_bytes()).hexdigest()
    cache=out/'electronic.npz';start=time.monotonic()
    if args.resume and cache.exists():
        metadata=json.loads((out/'electronic.json').read_text())
        if not metadata.get('converged'):raise ValueError('cache is not a converged electronic result')
        if metadata['geometry_sha256']!=source_hash or metadata['basis']!=args.basis or metadata['grid']!=args.grid:raise ValueError('stale cache')
        arrays=dict(np.load(cache));s=arrays['overlap'];x=arrays['X'];c=arrays['coeff'];energies=arrays['energies'];components=arrays['components']
    else:
        mf=dft.RKS(mol).sfx2c1e().density_fit();mf.xc='PBE';mf.grids.level=args.grid
        mf.conv_tol=1e-10;mf.conv_tol_grad=1e-6;mf.max_cycle=150;mf.chkfile=str(out/'scf.chk')
        energy=mf.kernel()
        if not mf.converged:raise RuntimeError('unconverged SCF')
        print('scalar SCF completed',energy,flush=True)
        s=mol.intor_symmetric('int1e_ovlp');x=invsqrt(s);c=mf.mo_coeff;energies=mf.mo_energy
        helper=SpinOrbitalX2CHelper(mol);helper.xuncontract=False
        components=pauli_blocks(helper.get_hcore());components[0]=mf.get_fock(dm=mf.make_rdm1())
        np.savez_compressed(cache,overlap=s,X=x,coeff=c,energies=energies,components=components)
        metadata=dict(geometry_sha256=source_hash,basis=args.basis,grid=args.grid,energy_Eh=energy,converged=True,nao=mol.nao_nr(),electrons=mol.nelectron)
        (out/'electronic.json').write_text(json.dumps(metadata,indent=2)+'\n')
    ao_sites=np.empty(mol.nao_nr(),int)
    for i,(_,_,lo,hi) in enumerate(mol.aoslice_by_atom()):ao_sites[lo:hi]=sites[i]
    nocc=mol.nelectron//2;rows=[];projectors={}
    for window in [2,4,8,16]:
        v,purity=localize_frontier(c,energies,s,x,ao_sites,nocc,window)
        h=np.array([v.T@a@v for a in components])*HARTREE_EV
        np.save(out/f'components_window{window}.npy',h)
        np.save(out/f'projector_window{window}.npy',v)
        projectors[window]=v
        t=float(h[0,0,1].real);b=h[1:,0,1].imag
        center=np.array([np.mean(coords[(sites==i)&np.array([a.GetAtomicNum()>1 for a in sdf.GetAtoms()])],axis=0) for i in [0,1]])
        row=dict(window=window,site0_population_on_repeat1=purity[0],site1_population_on_repeat1=purity[1],
                 scalar_transfer_eV=t,soc_x_eV=float(b[0]),soc_y_eV=float(b[1]),soc_z_eV=float(b[2]),soc_norm_eV=float(np.linalg.norm(b)),
                 site_energy_difference_eV=float((h[0,1,1]-h[0,0,0]).real),
                 repeat_center_distance_nm=float(np.linalg.norm(center[1]-center[0])/10),
                 quaternion_residual_eV=float(np.linalg.norm(h[1:,0,1].real)+abs(h[0,0,1].imag)),
                 projector_orthogonality_error=float(np.linalg.norm(v.T@s@v-np.eye(2))))
        rows.append(row);print(json.dumps(row),flush=True)
    with (out/'transfer.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('picture-changing physical spin',flush=True)
    helper=SpinOrbitalX2CHelper(mol);helper.xuncontract=False
    large,small=spin_blocks(mol)
    operators=helper.picture_change((large,small))
    for window,v in projectors.items():
        vv=np.kron(np.eye(2),v)
        np.save(out/f'physical_spin_window{window}.npy',np.array([vv.T@a@vv for a in operators]))
    report=dict(records=rows,elapsed_s=time.monotonic()-start,geometry=str(args.sdf),geometry_sha256=source_hash,
                method='PBE density-fitted spin-free X2C scalar Fock plus contracted nuclear one-electron X2C SOC; positive-energy picture-changed Dirac spin',
                projection='Two orthonormal real spatial orbitals, one highest-energy orbital from each half of a repeat-population localized occupied frontier window; four spin orbitals ordered all alpha then all beta.',
                limitations='Not self-consistent spinor DFT, two-electron SOC, polaron states, a packed film, complete basis convergence or a validated hopping-rate approximation.',
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
