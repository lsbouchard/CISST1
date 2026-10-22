"""Smaller-step SCF calculations; preserve the original five-point pilot."""
from pathlib import Path
import hashlib
import json
import time
import argparse
import numpy as np
from scipy.linalg import polar
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from pyscf import gto,dft,lib
from pyscf.x2c.x2c import SpinOrbitalX2CHelper
from run_sun_fragment import invsqrt,pauli_blocks

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/sun_material/electronic/def2-svp_grid2'
OUT=BASE/'refined_steps'
GEOM=ROOT/'data/sun_material/fragment'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extra',action='store_true',help='calculate only +/-0.0625 degree')
    args=parser.parse_args()
    lib.num_threads(2);OUT.mkdir(exist_ok=True)
    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # SDF stores only four decimals; use the original XYZ coordinates exactly.
    original=Chem.SDMolSupplier(str(GEOM/'reference.sdf'),removeHs=False)[0]
    xyz=Chem.MolFromXYZFile(str(GEOM/'torsion_p0.0.xyz'))
    for i,p in enumerate(xyz.GetConformer().GetPositions()):
        original.GetConformer().SetAtomPosition(i,p)
    torsion=json.loads((GEOM/'provenance.json').read_text())['torsion_atom_indices_zero_based']
    ref=dict(np.load(BASE/'torsion_p0.0.npz'))
    refmol=gto.M(atom='\n'.join((GEOM/'torsion_p0.0.xyz').read_text().splitlines()[2:]),basis='def2-svp',verbose=0)
    central=ref['X'].T@ref['overlap']@ref['coeff'][:,138:146]
    aligned={};records=[]
    for step in ([.0625] if args.extra else [.25,.125]):
        for sign in [-1,1]:
            angle=sign*step
            tag=(f'offset_{angle:+.4f}' if args.extra else f'offset_{angle:+.3f}').replace('+','p').replace('-','m')
            molrd=Chem.Mol(original)
            rdMolTransforms.SetDihedralDeg(molrd.GetConformer(),*torsion,30+angle)
            path=OUT/(tag+'.xyz');Chem.MolToXYZFile(molrd,str(path))
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            cache=OUT/(tag+'.npz');meta=OUT/(tag+'.json')
            reuse=cache.exists() and meta.exists()
            if reuse:
                record=json.loads(meta.read_text())
                producer=OUT/'producer_refine_sun_derivative.py'
                valid_sources={source}
                if producer.exists(): valid_sources.add(hashlib.sha256(producer.read_bytes()).hexdigest())
                if record['xyz_sha256']!=digest or record['script_sha256'] not in valid_sources:
                    raise RuntimeError('stale refinement cache')
            mol=gto.M(atom='\n'.join(path.read_text().splitlines()[2:]),basis='def2-svp',verbose=0 if reuse else 4,
                      output=None if reuse else str(OUT/(tag+'.log')),max_memory=4000)
            if reuse:
                arrays=dict(np.load(cache))
            else:
                start=time.monotonic()
                mf=dft.RKS(mol).sfx2c1e().density_fit();mf.xc='PBE';mf.grids.level=2
                mf.conv_tol=1e-11;mf.conv_tol_grad=3e-7;mf.max_cycle=100
                mf.chkfile=str(OUT/(tag+'.chk'))
                c=ref['coeff'][:,:142];dm=2*c@c.T
                energy=mf.kernel(dm0=dm)
                if not mf.converged:
                    raise RuntimeError('SCF failed')
                s=mol.intor_symmetric('int1e_ovlp');x=invsqrt(s)
                helper=SpinOrbitalX2CHelper(mol);helper.xuncontract=False
                blocks=pauli_blocks(helper.get_hcore());blocks[0]=mf.get_fock(dm=mf.make_rdm1())
                arrays=dict(components=np.array([x.T@b@x for b in blocks]),overlap=s,X=x,
                            coeff=mf.mo_coeff,orbital_energies=mf.mo_energy)
                np.savez_compressed(cache,**arrays)
                record=dict(offset_deg=angle,energy_Eh=energy,elapsed_s=time.monotonic()-start,
                            xyz_sha256=digest,script_sha256=source,converged=bool(mf.converged))
                meta.write_text(json.dumps(record,indent=2)+'\n')
            overlap=ref['X'].T@gto.intor_cross('int1e_ovlp',refmol,mol)@arrays['X']
            w,_=polar(overlap)
            aligned[angle]=np.array([central.T@w@b@w.T@central for b in arrays['components']])
            records.append(record);print(json.dumps(record),flush=True)
        derivative=(aligned[step]-aligned[-step])/(2*np.deg2rad(step))*27.211386245981
        np.save(OUT/f'derivative_{step}.npy',derivative)
    coarse=np.load(OUT/('derivative_0.125.npy' if args.extra else 'derivative_0.25.npy'))
    fine=np.load(OUT/('derivative_0.0625.npy' if args.extra else 'derivative_0.125.npy'))
    result=dict(records=records,scalar_norm_eV_rad=float(np.linalg.norm(fine[0])),soc_norm_eV_rad=float(np.linalg.norm(fine[1:])),
                scalar_relative_step_change=float(np.linalg.norm(fine[0]-coarse[0])/np.linalg.norm(fine[0])),
                soc_relative_step_change=float(np.linalg.norm(fine[1:]-coarse[1:])/np.linalg.norm(fine[1:])),
                scope='Full-AO polar transport, fixed central eight orbitals. Finite-step convergence only, not physical bath or phonon-rate convergence.')
    (OUT/('extra_summary.json' if args.extra else 'summary.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
