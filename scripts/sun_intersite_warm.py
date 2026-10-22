"""Warm-start an electronic cache at a saved thermal geometry, then project it."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time
import numpy as np
from rdkit import Chem
from pyscf import gto,dft,scf,lib
from pyscf.x2c.x2c import SpinOrbitalX2CHelper
from run_sun_fragment import ROOT,pauli_blocks,invsqrt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sdf',type=Path,default=ROOT/'data/sun_material/anharmonic/dimer_0.5fs_seed20261012/final.sdf')
    p.add_argument('--tag',default='thermal_final')
    p.add_argument('--guess',type=Path,default=ROOT/'data/sun_material/intersite/equilibrium/scf.chk')
    p.add_argument('--gradient',type=float,default=1e-6)
    p.add_argument('--cache-only',action='store_true')
    args=p.parse_args();lib.num_threads(2)
    out=ROOT/'data/sun_material/intersite'/args.tag;out.mkdir(parents=True,exist_ok=True)
    producer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();started=time.monotonic()
    sdf=Chem.SDMolSupplier(str(args.sdf),removeHs=False)[0];x=sdf.GetConformer().GetPositions()
    mol=gto.M(atom=[(a.GetSymbol(),x[a.GetIdx()]) for a in sdf.GetAtoms()],basis='def2-svp',verbose=4,output=str(out/'warm_scf.log'),max_memory=4000)
    mf=dft.RKS(mol).sfx2c1e().density_fit();mf.xc='PBE';mf.grids.level=2
    mf.conv_tol=1e-10;mf.conv_tol_grad=args.gradient;mf.max_cycle=150;mf.chkfile=str(out/'scf.chk')
    if args.gradient<1e-6:mf.conv_check=False
    old_mol,old=scf.chkfile.load_scf(str(args.guess))
    if not gto.same_basis_set(old_mol,mol):raise ValueError('AO-attached restart requires identical atom ordering and basis')
    if [old_mol.atom_symbol(i) for i in range(old_mol.natm)]!=[mol.atom_symbol(i) for i in range(mol.natm)]:raise ValueError('atom ordering differs')
    occupied=old['mo_coeff'][:,old['mo_occ']>0]
    if not np.all(old['mo_occ'][old['mo_occ']>0]==2):raise ValueError('closed-shell restart required')
    overlap=mol.intor_symmetric('int1e_ovlp')
    occupied=occupied@invsqrt(occupied.T@overlap@occupied)
    guess=2*occupied@occupied.T
    guess_electrons=float(np.trace(guess@overlap))
    if abs(guess_electrons-mol.nelectron)>1e-7:raise ValueError('restart electron number mismatch')
    energy=mf.kernel(dm0=guess)
    if not mf.converged:raise RuntimeError('unconverged thermal SCF')
    print('thermal scalar SCF complete',energy,flush=True)
    s=mol.intor_symmetric('int1e_ovlp');x=invsqrt(s)
    helper=SpinOrbitalX2CHelper(mol);helper.xuncontract=False
    components=pauli_blocks(helper.get_hcore());components[0]=mf.get_fock(dm=mf.make_rdm1())
    np.savez_compressed(out/'electronic.npz',overlap=s,X=x,coeff=mf.mo_coeff,energies=mf.mo_energy,components=components)
    metadata=dict(geometry_sha256=hashlib.sha256(args.sdf.read_bytes()).hexdigest(),basis='def2-svp',grid=2,
        energy_Eh=energy,converged=True,nao=mol.nao_nr(),electrons=mol.nelectron,producer_sha256=producer,
        guess_checkpoint=str(args.guess),guess_type='AO-attached occupied space, orthonormalized in new AO metric; no real-space orbital projection',guess_electrons=guess_electrons,gradient_tolerance=args.gradient,extra_cycle_check=mf.conv_check,elapsed_s=time.monotonic()-started)
    (out/'electronic.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata),flush=True)
    if not args.cache_only:
        subprocess.run([sys.executable,str(Path(__file__).with_name('sun_intersite.py')),'--sdf',str(args.sdf),'--tag',args.tag,'--resume'],check=True)


if __name__=='__main__':main()
