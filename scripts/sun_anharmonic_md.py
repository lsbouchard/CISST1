"""Direct classical GFN2 dimer dynamics, without a harmonic coordinate expansion.

Preparation is thermostatted; production is NVE. This is an isolated short
oligomer, not a packing-resolved film or a quantum-nuclear bath.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from sun_oligomer_dynamics import remove_rigid_velocity

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'data/sun_material/oligomer_modes'
BOHR = .529177210544
EH_EV = 27.211386245981
ACCEL = 9.648533212331e-3  # angstrom/fs^2 per (eV/angstrom)/amu
KB = 8.617333262145e-5


def backbone_torsions(mol):
    indices = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        a, c = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
        if b.IsInRing() or b.GetBondTypeAsDouble()!=1 or not (a.GetIsAromatic() and c.GetIsAromatic()):
            continue
        left = sorted(n.GetIdx() for n in a.GetNeighbors() if n.GetIdx()!=j and n.GetAtomicNum()>1)
        right = sorted(n.GetIdx() for n in c.GetNeighbors() if n.GetIdx()!=i and n.GetAtomicNum()>1)
        if left and right:
            indices.append((left[0], i, j, right[0]))
    return indices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dt-fs', type=float, default=.5)
    p.add_argument('--production-fs', type=float, default=1000)
    p.add_argument('--preparation-fs', type=float, default=500)
    p.add_argument('--seed', type=int, default=20261012)
    args = p.parse_args()
    if min(args.dt_fs,args.production_fs,args.preparation_fs)<=0:
        raise ValueError('positive times required')
    out = ROOT/'data/sun_material/anharmonic'/f'dimer_{args.dt_fs:g}fs_seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    mol = Chem.SDMolSupplier(str(BASE/'gfn2/2_internal/optimized.sdf'),removeHs=False)[0]
    x = np.array(mol.GetConformer().GetPositions())
    masses = np.array([a.GetMass() for a in mol.GetAtoms()])
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    torsions = backbone_torsions(mol)
    dt = args.dt_fs; dof = x.size-6
    rng = np.random.default_rng(args.seed)
    v = rng.normal(size=x.shape)*np.sqrt(ACCEL*KB*300/masses[:,None])
    v = remove_rigid_velocity(x,v,masses)
    worker = Path(__file__).with_name('sun_anharmonic_worker.py')
    started = time.monotonic()
    process = subprocess.Popen([sys.executable,'-u',str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def force(q):
        process.stdin.write(json.dumps(dict(numbers=numbers,positions=(q/BOHR).tolist()))+'\n')
        process.stdin.flush()
        line = process.stdout.readline()
        if not line:
            raise RuntimeError('electronic force worker failed')
        r = json.loads(line)
        return r['energy']*EH_EV,-np.asarray(r['gradient'])*EH_EV/BOHR
    rows=[]; frames=[]; velocities=[]
    try:
        energy,f = force(x)
        prep = round(args.preparation_fs/dt); prod = round(args.production_fs/dt)
        decay=np.exp(-dt/100);noise=np.sqrt((1-decay**2)*ACCEL*KB*300/masses[:,None])
        with (out/'trajectory.csv').open('w',newline='') as stream:
            writer=None
            for step in range(prep+prod+1):
                if step>=prep and (step-prep)%max(1,round(5/dt))==0:
                    ke=.5*np.sum(masses[:,None]*v*v)/ACCEL
                    for i,q in enumerate(x):mol.GetConformer().SetAtomPosition(i,q)
                    row=dict(time_fs=(step-prep)*dt,energy_eV=energy+ke,potential_eV=energy,temperature_K=2*ke/(dof*KB))
                    for k,inds in enumerate(torsions):
                        row[f'torsion_{k}_rad']=rdMolTransforms.GetDihedralRad(mol.GetConformer(),*inds)
                    if writer is None:
                        writer=csv.DictWriter(stream,fieldnames=row);writer.writeheader()
                    writer.writerow(row);stream.flush();rows.append(row)
                    frames.append(x.copy());velocities.append(v.copy())
                if step==prep+prod:break
                v+=dt*.5*ACCEL*f/masses[:,None]
                x+=dt*.5*v
                if step<prep:
                    v=decay*v+noise*rng.normal(size=x.shape)
                    v=remove_rigid_velocity(x,v,masses)
                x+=dt*.5*v
                energy,f=force(x)
                v+=dt*.5*ACCEL*f/masses[:,None]
                if not np.isfinite(energy):raise RuntimeError('nonfinite force energy')
                if step%100==0:
                    print(f'step {step}/{prep+prod}; wall {time.monotonic()-started:.1f}s',flush=True)
        np.savez_compressed(out/'trajectory.npz',positions_angstrom=frames,velocities_angstrom_fs=velocities,masses_amu=masses,numbers=numbers)
        for label,index in [('initial',0),('middle',len(frames)//2),('final',len(frames)-1)]:
            for i,q in enumerate(frames[index]):mol.GetConformer().SetAtomPosition(i,q)
            Chem.MolToXYZFile(mol,str(out/(label+'.xyz')))
            with Chem.SDWriter(str(out/(label+'.sdf'))) as w:w.write(mol)
        report=dict(arguments=vars(args),atoms=len(x),torsion_atoms=torsions,
                    energy_span_eV=float(np.ptp([r['energy_eV'] for r in rows])),
                    energy_drift_eV=rows[-1]['energy_eV']-rows[0]['energy_eV'],
                    mean_temperature_K=float(np.mean([r['temperature_K'] for r in rows])),
                    elapsed_s=time.monotonic()-started,
                    method='GFN2-xTB, classical nuclei, isolated neutral dimer, preparation Langevin 100 fs; production NVE',
                    limitations='No film packing, nuclear quantum statistics, ensemble convergence or spin rate inferred from thermostat.',
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest())
        (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)
    finally:
        process.stdin.close();process.wait(timeout=60)


if __name__=='__main__':main()
