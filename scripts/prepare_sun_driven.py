"""Export multiorbital Hamiltonians, population operators and physical X2C spin."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from rdkit import Chem
from pyscf import gto,lib
from pyscf.x2c.x2c import SpinOrbitalX2CHelper
from sun_intersite import atom_sites
from sun_physical_spin import spin_blocks
from sun_intersite_transport import ROOT,SIGMA


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',choices=['equilibrium','stack3p6'],required=True)
    args=parser.parse_args();lib.num_threads(2)
    relative={'equilibrium':'oligomer_modes/gfn2/2_internal/optimized.sdf',
              'stack3p6':'stack/stack_3.6.sdf'}[args.tag]
    base=ROOT/'data/sun_material';source=base/'intersite'/args.tag
    out=base/'driven'/args.tag;out.mkdir(parents=True,exist_ok=True)
    z=np.load(source/'electronic.npz');meta=json.loads((source/'electronic.json').read_text())
    geometry_hash=hashlib.sha256((base/relative).read_bytes()).hexdigest()
    if geometry_hash!=meta['geometry_sha256'] or not meta['converged']:raise ValueError('invalid electronic cache')
    sdf=Chem.SDMolSupplier(str(base/relative),removeHs=False)[0];x=sdf.GetConformer().GetPositions()
    mol=gto.M(atom=[(a.GetSymbol(),x[a.GetIdx()]) for a in sdf.GetAtoms()],basis=meta['basis'],verbose=0)
    sites=atom_sites(sdf);labels=np.empty(mol.nao_nr(),int)
    for i,(_,_,lo,hi) in enumerate(mol.aoslice_by_atom()):labels[lo:hi]=sites[i]
    helper=SpinOrbitalX2CHelper(mol);helper.xuncontract=False
    large,small=spin_blocks(mol)
    spin_ao=helper.picture_change((large,small))
    nocc=meta['electrons']//2;origin=z['energies'][nocc-1]*27.211386245981
    records=[]
    for n in [4,8,16,32]:
        v=z['coeff'][:,nocc-n//2:nocc+n//2];vv=np.kron(np.eye(2),v)
        comp=np.array([v.T@a@v for a in z['components']])*27.211386245981
        h=np.kron(np.eye(2),comp[0])+sum(np.kron(s,c) for s,c in zip(SIGMA,comp[1:]))-origin*np.eye(2*n)
        reversal=np.kron(SIGMA[1],np.eye(n));raw=h.copy()
        h=(h+h.conj().T)/2;h=(h+reversal@h.conj()@reversal)/2
        orth=z['X'].T@z['overlap']@v;q0=orth[labels==0].T@orth[labels==0]
        q=np.array([np.kron(np.eye(2),q0),np.kron(np.eye(2),np.eye(n)-q0)])
        spin=np.array([vv.T@s@vv for s in spin_ao])
        for i,s in enumerate(spin):
            s=(s+s.conj().T)/2;spin[i]=(s-reversal@s.conj()@reversal)/2
        neutral=np.kron(np.eye(2),np.diag([1.]*(n//2)+[0.]*(n//2)))
        np.savez_compressed(out/f'operators_{n}.npz',h=h,q=q,spin=spin,neutral=neutral)
        records.append(dict(orbitals=n,dimension=2*n,removed_H_symmetry_error_eV=float(np.linalg.norm(h-raw)),
                            max_spin_pauli_difference=float(max(np.linalg.norm(s-np.kron(p,np.eye(n)),2) for s,p in zip(spin,SIGMA))),
                            population_sum_error=float(np.linalg.norm(q.sum(axis=0)-np.eye(2*n)))))
    result=dict(geometry=relative,geometry_sha256=geometry_hash,scalar_HOMO_eV=origin,records=records,
                physical_spin='Three 2N-by-2N operators 2S/hbar, picture-changed with the same contracted nuclear X2C decoupling.',
                limitation='Finite generated pair, PBE/def2-SVP scalar density with nuclear one-electron SOC; not a film network or full two-electron relativistic response.',
                producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'operators.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
